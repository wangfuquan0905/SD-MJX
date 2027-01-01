"""Dispatch SD-MJX steps without patching MuJoCo or MJX entry points."""

import operator
from dataclasses import dataclass
from threading import RLock
from typing import overload
from weakref import WeakKeyDictionary

import jax
import mujoco
import numpy as np
from mujoco import mjx

from . import api
from ._cfd import CFD

_STATE = mujoco.mjtState.mjSTATE_INTEGRATION
# These fields describe the SD-MJX solve that advanced the state. Native
# contacts and constraint rows have a potentially different layout.
_OUTPUTS = (
    "qacc",
    "act_dot",
    "sensordata",
    "actuator_force",
    "qfrc_actuator",
    "qfrc_bias",
    "qfrc_gravcomp",
    "qfrc_fluid",
    "qfrc_passive",
    "qfrc_smooth",
    "qacc_smooth",
    "qfrc_constraint",
)

# The pinned MuJoCo bindings enumerate the compiled arrays and option fields.
# Model.signature alone misses edits through NumPy views and option setters.
_option_values = operator.attrgetter(*mujoco.MjOption._float_fields, *mujoco.MjOption._int_fields)
_statistics = operator.attrgetter("extent", "meaninertia", "meanmass", "meansize")


def _views(model):
    for name in model._all_fields:
        value = getattr(model, name)
        if isinstance(value, np.ndarray) and value.nbytes:
            yield memoryview(value).cast("B")
    for name in model.opt._floatarray_fields:
        yield memoryview(getattr(model.opt, name)).cast("B")
    yield memoryview(model.stat.center).cast("B")


@dataclass(frozen=True)
class _Entry:
    key: tuple
    snapshot: tuple[bytearray, ...]
    views: tuple[memoryview, ...]
    model: mjx.Model
    template: mjx.Data


_cache: WeakKeyDictionary[mujoco.MjModel, _Entry] = WeakKeyDictionary()
_lock = RLock()


def _prepare(model: mujoco.MjModel) -> _Entry:
    key = (
        jax.default_device.value,
        model.signature,
        _option_values(model.opt),
        _statistics(model.stat),
    )
    with _lock:
        entry = _cache.get(model)
        # Compare the live buffers in place. Only a cache miss copies the
        # arrays. These views own native storage without retaining the model.
        if entry is None or entry.key != key or entry.snapshot != entry.views:
            converted, template = api.from_mujoco(model)
            views = tuple(_views(model))
            entry = _Entry(key, tuple(map(bytearray, views)), views, converted, template)
            _cache[model] = entry
        return entry


@jax.jit
def _advance(model, template, state, cfd, count):
    data = mjx.set_state(model, template, state, _STATE)
    if count is None:
        result = api.step(model, data, cfd=cfd)
    else:
        # Keep the trip count dynamic so different batch lengths share a compilation.
        result = jax.lax.fori_loop(0, count, lambda _, d: api.step(model, d, cfd=cfd), data)
    return mjx.get_state(model, result, _STATE), {k: getattr(result, k) for k in _OUTPUTS}


def _refresh(model, data, full):
    """Update native pose or full contact data without replaying the controller."""
    if not full:
        mujoco.mj_fwdKinematics(model, data)
    elif mujoco.get_mjcb_control() is None:
        mujoco.mj_forward(model, data)
    else:
        # mj_forward would invoke the process-wide controller a second time.
        # Run its native stages explicitly. Never unregister a user's callback.
        mujoco.mj_fwdPosition(model, data)
        mujoco.mj_sensorPos(model, data)
        energy = model.opt.enableflags & mujoco.mjtEnableBit.mjENBL_ENERGY
        if energy and not data.flg_energypos:
            mujoco.mj_energyPos(model, data)
        mujoco.mj_fwdVelocity(model, data)
        mujoco.mj_sensorVel(model, data)
        if energy and not data.flg_energyvel:
            mujoco.mj_energyVel(model, data)
        mujoco.mj_fwdActuation(model, data)
        mujoco.mj_fwdAcceleration(model, data)
        mujoco.mj_fwdConstraint(model, data)
        data.flg_rnepost = 0
        mujoco.mj_sensorAcc(model, data)


def _native_step(model, data, nstep, cfd, refresh):
    if data.model is not model:
        raise ValueError("Use the same MjModel that created this MjData.")
    nstep = operator.index(nstep)
    if nstep <= 0:
        return
    if not isinstance(refresh, bool):
        raise TypeError("refresh must be True or False.")
    if isinstance(jax.numpy.asarray(0), jax.core.Tracer):
        raise TypeError("Pass mjx.Model and mjx.Data to step inside a JAX transformation.")
    for name in ("passive", "contactfilter", "sensor", "act_dyn", "act_gain", "act_bias"):
        if getattr(mujoco, f"get_mjcb_{name}")() is not None:
            raise ValueError(f"Native mjcb_{name} callbacks cannot run inside an SD-MJX step.")

    # A controller needs a host state before every integration. mj_step1
    # prepares current contacts and sensors and invokes it without integrating.
    control = mujoco.get_mjcb_control() is not None and not (
        model.opt.disableflags & mujoco.mjtDisableBit.mjDSBL_ACTUATION
    )
    count = None if control or nstep == 1 else nstep
    transfers = nstep if control else 1
    state = np.empty(mujoco.mj_stateSize(model, _STATE), dtype=np.float64)
    for i in range(transfers):
        if control:
            mujoco.mj_step1(model, data)
        mujoco.mj_getState(model, data, state, _STATE)
        with jax.enable_x64(True):
            entry = _prepare(model)
            updated, outputs = jax.device_get(
                _advance(entry.model, entry.template, state, cfd, count)
            )
        mujoco.mj_setState(model, data, updated, _STATE)
        if i == transfers - 1:
            _refresh(model, data, refresh)
        for name, value in outputs.items():
            getattr(data, name)[:] = value


@overload
def step(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    nstep: int = 1,
    *,
    cfd: CFD | None = None,
    refresh: bool = True,
) -> None: ...


@overload
def step(model: mjx.Model, data: mjx.Data, *, cfd: CFD | None = None) -> mjx.Data: ...


def step(model, data, nstep=1, *, cfd=None, refresh=True):
    """Advance a simulation using the SD-MJX elliptic Newton solver.

    Native MuJoCo inputs update in place and return None. Use nstep for
    consecutive steps and refresh=False when only state, step outputs and
    current kinematics are needed. A registered control callback runs on the
    host before each enabled step.

    JAX MJX inputs return a new mjx.Data for one step. Use jax.lax.scan
    for differentiable rollouts.
    """
    if isinstance(model, mujoco.MjModel) and isinstance(data, mujoco.MjData):
        return _native_step(model, data, nstep, cfd, refresh)
    if isinstance(model, mjx.Model) and isinstance(data, mjx.Data):
        if nstep != 1 or refresh is not True:
            raise TypeError(
                "nstep and refresh are native MuJoCo options. Use jax.lax.scan for MJX."
            )
        return api.step(model, data, cfd=cfd)
    raise TypeError(
        "Expected a matching pair of mujoco.MjModel and mujoco.MjData or mjx.Model and mjx.Data."
    )
