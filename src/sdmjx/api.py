"""Public integration boundary for native MuJoCo and the JAX backend of MJX."""

import copy

import jax
import jax.numpy as jnp
import mujoco
import numpy as np
from mujoco import mjx

from . import _cfd, _solver
from ._constraints import normalize
from ._contact.collision import collision
from ._integration import restore_quaternion_jvp
from ._mjx import constraint, driver, scalar_layout, sensor, smooth


def _validate(model, data):
    if not isinstance(model, mjx.Model) or not isinstance(data, mjx.Data):
        raise TypeError(
            "Expected mjx.Model and mjx.Data. Convert native objects with sdmjx.from_mujoco()."
        )
    if not isinstance(model._impl, mjx.ModelJAX) or not isinstance(data._impl, mjx.DataJAX):
        raise TypeError("SD-MJX requires the MJX JAX backend. Use impl='jax'.")
    if model.opt.cone != mjx.ConeType.ELLIPTIC or model.opt.solver != mjx.SolverType.NEWTON:
        raise ValueError('Use <option cone="elliptic" solver="Newton"/> or sdmjx.from_mujoco().')


# Transport the integration state only. A native constraint cache can have
# a different row layout and must never be transplanted between solvers.
_STATE = (
    "time",
    "qpos",
    "qvel",
    "act",
    "history",
    "qacc_warmstart",
    "ctrl",
    "qfrc_applied",
    "xfrc_applied",
    "eq_active",
    "mocap_pos",
    "mocap_quat",
    "userdata",
    "plugin_state",
)


def from_mujoco(
    model: mujoco.MjModel, data: mujoco.MjData | None = None
) -> tuple[mjx.Model, mjx.Data]:
    """Convert a native model and optional state, leaving the originals untouched.

    Use an elliptic cone and Newton solver on the device copy. Preserve the
    timestep, integrator and numerical tolerances from the source model.
    """
    if not isinstance(model, mujoco.MjModel):
        raise TypeError("Expected a mujoco.MjModel. Use existing MJX objects directly with step().")
    source = copy.copy(model)
    source.opt.cone = mujoco.mjtCone.mjCONE_ELLIPTIC
    source.opt.solver = mujoco.mjtSolver.mjSOL_NEWTON
    device = mjx.put_model(source, impl="jax")
    dimensions = driver.make_condim(device)
    if np.any(dimensions == 1) and np.any(dimensions > 1):
        raise ValueError(
            "MJX 3.9 cannot mix condim=1 with frictional elliptic contacts. Use condim=3 for all contacts."
        )
    allocator = scalar_layout(device) if np.any(dimensions == 1) else device
    state = mjx.make_data(allocator)
    if data is not None:
        if not isinstance(data, mujoco.MjData):
            raise TypeError("Expected a mujoco.MjData for the native state.")
        updates = {}
        for name in _STATE:
            template = getattr(state, name)
            # CPU JAX can share a NumPy view with MjData. Take a snapshot
            # before native mj_step mutates the buffers in place.
            value = jnp.asarray(np.array(getattr(data, name), copy=True), dtype=template.dtype)
            if value.shape != template.shape:
                raise ValueError(f"Incompatible state shape for {name}. Use the same native model.")
            updates[name] = value
        state = state.replace(**updates)
    return device, state


def to_mujoco(model: mujoco.MjModel, data: mjx.Data) -> mujoco.MjData:
    """Copy one device state to a fresh MjData and refresh derived values with mj_forward."""
    if not isinstance(model, mujoco.MjModel) or not isinstance(data, mjx.Data):
        raise TypeError("Expected the original mujoco.MjModel and one mjx.Data.")
    native = mujoco.MjData(model)
    values = jax.device_get({name: getattr(data, name) for name in _STATE})
    for name, value in values.items():
        if np.shape(getattr(native, name)) != value.shape:
            raise ValueError(f"Incompatible state shape for {name}. Use one unbatched state.")
        if name == "time":
            native.time = float(value)
        else:
            getattr(native, name)[:] = value
    mujoco.mj_forward(model, native)
    return native


def forward(model: mjx.Model, data: mjx.Data, *, cfd: _cfd.CFD | None = None) -> mjx.Data:
    """Compute contact forces and acceleration without advancing time."""
    _validate(model, data)
    d = data
    for stage in (
        smooth.kinematics,
        smooth.com_pos,
        smooth.camlight,
        smooth.tendon,
        smooth.crb,
        smooth.tendon_armature,
        smooth.factor_m,
        collision,
        constraint.make_constraint,
        smooth.transmission,
        sensor.sensor_pos,
    ):
        d = stage(model, d)
    for stage in (mjx.fwd_velocity, sensor.sensor_vel, mjx.fwd_actuation, mjx.fwd_acceleration):
        d = stage(model, d)
    physical = _solver.solve(model, normalize(d))
    if cfd is not None and d._impl.efc_J.size and d._impl.ncon:
        surrogate, selected = _cfd.surrogate(model, d, cfd)
        alternate = _solver.solve(model, normalize(surrogate, selected))
        physical = jax.tree.map(_cfd.physical_value, physical, alternate)
    d = sensor.sensor_acc(model, physical)
    return jax.tree.map(lambda x, ref: x.astype(ref.dtype) if x.dtype != ref.dtype else x, d, data)


def step(model: mjx.Model, data: mjx.Data, *, cfd: _cfd.CFD | None = None) -> mjx.Data:
    """Advance one timestep. Use jax.jit outside a simulation loop."""
    d = forward(model, data, cfd=cfd)
    if model.opt.integrator == mjx.IntegratorType.EULER:
        result = mjx.euler(model, d)
    elif model.opt.integrator == mjx.IntegratorType.IMPLICITFAST:
        result = mjx.implicit(model, d)
    else:
        raise ValueError('SD-MJX step requires integrator="Euler" or "implicitfast".')
    result = restore_quaternion_jvp(model, d, result)
    return smooth.kinematics(model, result)
