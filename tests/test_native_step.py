"""Compare the in-place API with the frozen functional step."""

import copy
import gc
import weakref
from contextlib import contextmanager

import jax
import mujoco
import numpy as np
import pytest

import sdmjx
from sdmjx import _step, api

_reference = jax.jit(api.step)


def check_step(model, data, *, cfd=None):
    device, initial = api.from_mujoco(model, data)
    expected = _reference(device, initial, cfd=cfd)
    qpos, qvel = data.qpos, data.qvel
    with jax.enable_x64(False):
        assert sdmjx.step(model=model, data=data, cfd=cfd) is None
        assert not jax.config.jax_enable_x64
    np.testing.assert_array_equal(qpos, data.qpos)
    np.testing.assert_array_equal(qvel, data.qvel)
    for name in (*api._STATE, "qacc", "qfrc_constraint", "actuator_force", "sensordata", "xpos"):
        np.testing.assert_allclose(
            getattr(data, name), getattr(expected, name), rtol=1e-11, atol=1e-12, err_msg=name
        )


def test_contact_writeback_and_native_resume(native):
    data = mujoco.MjData(native)
    data.time, data.qvel[0] = 0.125, 0.2
    original = native.__getstate__()
    check_step(native, data)
    assert data.qfrc_constraint[2] > 0
    assert data.ncon > 0 and data.nefc == 4 * data.ncon  # native pyramidal rows
    assert native.__getstate__() == original
    np.testing.assert_allclose(data.geom_xpos[1], data.qpos[:3])
    force = np.zeros(6)
    mujoco.mj_contactForce(native, data, 0, force)
    assert np.isfinite(force).all()
    mujoco.mj_step(native, data)
    check_step(native, data, cfd=sdmjx.CFD(pairs=((0, 1),)))
    assert data.time == pytest.approx(0.125 + 3 * native.opt.timestep)


def test_live_controls_external_forces_sensors_and_resets():
    model = mujoco.MjModel.from_xml_string("""
    <mujoco>
      <option integrator="implicitfast" solver="CG"/>
      <size nuserdata="2"/>
      <worldbody>
        <body mocap="true"/>
        <body>
          <joint name="x" type="slide" axis="1 0 0"/>
          <geom size=".05" mass="1"/>
        </body>
      </worldbody>
      <equality><joint joint1="x" active="false"/></equality>
      <actuator><general joint="x" dyntype="filter" dynprm=".1"/></actuator>
      <sensor><jointpos joint="x"/><jointvel joint="x"/></sensor>
    </mujoco>""")
    data = mujoco.MjData(model)
    data.time, data.ctrl[0], data.act[0] = 0.25, 0.1, 0.2
    data.mocap_pos[0] = (0.1, 0.2, 0.3)
    data.mocap_quat[0] = (0, 0, 1, 0)
    data.userdata[:] = (3, 4)
    data.qfrc_applied[0], data.xfrc_applied[-1, 0] = 1.0, -0.25
    check_step(model, data)
    data.ctrl[0], data.qvel[0], data.eq_active[0] = -0.3, 0.7, True
    data.qfrc_applied[0], data.xfrc_applied[-1, 0] = -1.0, 0.75
    check_step(model, data)
    mujoco.mj_resetData(model, data)
    check_step(model, data)
    assert data.time == model.opt.timestep
    assert model.opt.solver == mujoco.mjtSolver.mjSOL_CG


def test_conversion_reused_across_states_and_invalidated_on_model_edits(native, monkeypatch):
    convert = api.from_mujoco
    calls = 0

    def count(model):
        nonlocal calls
        calls += 1
        return convert(model)

    monkeypatch.setattr(api, "from_mujoco", count)
    a, b = mujoco.MjData(native), mujoco.MjData(native)
    b.qpos[2] = 1.0
    sdmjx.step(native, a)
    sdmjx.step(native, b)
    a.qvel[0] = 0.1
    sdmjx.step(native, a)
    assert a.time == 2 * native.opt.timestep and b.time == native.opt.timestep
    assert a.qpos[2] < 0.1 and b.qpos[2] > 0.9
    assert calls == 1
    native.opt.timestep = 0.003
    sdmjx.step(native, b)
    assert b.time == pytest.approx(0.008)
    native.opt.gravity[:] = (1.5, 0, 0)
    sdmjx.step(native, b)
    assert b.qvel[0] == pytest.approx(1.5 * native.opt.timestep)
    native.geom_friction[0, 0] = 0.5
    sdmjx.step(native, a)
    assert calls == 4


def test_cache_releases_models_and_data(native):
    model = copy.copy(native)
    data = mujoco.MjData(model)
    model_ref, data_ref = weakref.ref(model), weakref.ref(data)
    sdmjx.step(model, data)
    del data, model
    gc.collect()
    assert data_ref() is None and model_ref() is None


def test_frictionless_native_contact():
    model = mujoco.MjModel.from_xml_string("""
    <mujoco>
      <default><geom condim="1"/></default>
      <worldbody>
        <geom type="plane" size="0 0 .1"/>
        <body pos="0 0 .049"><freejoint/><geom size=".05" mass="1"/></body>
      </worldbody>
    </mujoco>""")
    data = mujoco.MjData(model)
    check_step(model, data)
    assert data.qfrc_constraint[2] > 0


def test_reject_mixed_or_unrelated_inputs_before_writeback(native):
    host = mujoco.MjData(native)
    device, state = sdmjx.from_mujoco(native)
    for pair in ((native, state), (device, host), (host, native)):
        with pytest.raises(TypeError, match="matching pair"):
            sdmjx.step(*pair)
    with pytest.raises(ValueError, match="same MjModel"):
        sdmjx.step(copy.copy(native), host)
    with pytest.raises(TypeError, match="JAX transformation"):
        jax.jit(lambda: sdmjx.step(native, host))()
    native.opt.integrator = mujoco.mjtIntegrator.mjINT_RK4
    with pytest.raises(ValueError, match="Euler"):
        sdmjx.step(native, host)
    assert host.time == 0
    np.testing.assert_array_equal(host.qpos, native.qpos0)


@contextmanager
def registered_control(callback):
    previous = mujoco.get_mjcb_control()
    try:
        mujoco.set_mjcb_control(callback)
        yield
    finally:
        mujoco.set_mjcb_control(previous)


@pytest.fixture
def motor():
    return mujoco.MjModel.from_xml_string("""
    <mujoco>
      <option timestep=".005" integrator="implicitfast"/>
      <worldbody>
        <geom type="plane" size="0 0 .1"/>
        <body pos="0 0 .049">
          <joint name="z" type="slide" axis="0 0 1"/>
          <geom size=".05" mass="1"/>
        </body>
      </worldbody>
      <actuator><motor joint="z"/></actuator>
      <sensor><jointpos joint="z"/><jointvel joint="z"/></sensor>
    </mujoco>""")


def assert_same_step(a, b):
    for field in (*api._STATE, *_step._OUTPUTS, "xpos", "geom_xpos"):
        np.testing.assert_allclose(
            getattr(a, field), getattr(b, field), rtol=1e-10, atol=1e-11, err_msg=field
        )


def test_nstep_matches_repeated_steps_and_refreshes_once(native, monkeypatch):
    data, reference = mujoco.MjData(native), mujoco.MjData(native)
    data.qvel[0] = reference.qvel[0] = 0.2
    data.time = reference.time = 0.125
    data.qfrc_applied[0] = reference.qfrc_applied[0] = 0.1
    view = data.qpos
    for _ in range(12):
        sdmjx.step(native, reference)

    calls = []

    def track(module, name):
        original = getattr(module, name)

        def record(*args, **kwargs):
            calls.append(name)
            return original(*args, **kwargs)

        monkeypatch.setattr(module, name, record)

    for name in ("mj_getState", "mj_setState", "mj_forward", "mj_saveModel"):
        track(mujoco, name)
    track(_step, "_prepare")
    track(_step, "_advance")
    assert sdmjx.step(native, data, nstep=np.int64(12)) is None
    assert calls.count("_prepare") == calls.count("_advance") == 1
    assert calls.count("mj_getState") == calls.count("mj_setState") == 1
    assert calls.count("mj_forward") == 1
    assert "mj_saveModel" not in calls
    assert_same_step(data, reference)
    np.testing.assert_array_equal(view, data.qpos)
    np.testing.assert_allclose(data.efc_force, reference.efc_force, atol=1e-10)
    assert data.ncon == reference.ncon > 0
    calls.clear()
    sdmjx.step(native, data, 7, refresh=False)
    assert "mj_forward" not in calls
    assert "mj_saveModel" not in calls
    assert data.time == pytest.approx(0.125 + 19 * native.opt.timestep)
    np.testing.assert_allclose(data.geom_xpos[1], data.qpos[:3])


def test_batch_with_cfd_and_fast_writeback(motor):
    data = mujoco.MjData(motor)
    data.ctrl[0] = 2.0
    device, state = api.from_mujoco(motor, data)
    cfd = sdmjx.CFD(pairs=((0, 1),))
    for _ in range(5):
        state = _reference(device, state, cfd=cfd)
    sdmjx.step(motor, data, 5, cfd=cfd, refresh=False)
    assert_same_step(data, state)
    assert data.qfrc_constraint[0] > 0
    mujoco.mj_step(motor, data)
    assert data.time == pytest.approx(6 * motor.opt.timestep)


def test_nstep_counts_and_invalid_arguments(native):
    data = mujoco.MjData(native)
    for count in (0, -1):
        sdmjx.step(native, data, nstep=count)
        assert data.time == 0 and native not in _step._cache
    with pytest.raises(TypeError):
        sdmjx.step(native, data, nstep=2.5)
    with pytest.raises(TypeError, match="refresh"):
        sdmjx.step(native, data, refresh="false")
    assert data.time == 0
    device, state = api.from_mujoco(native)
    with pytest.raises(TypeError, match="MuJoCo"):
        sdmjx.step(device, state, nstep=3)
    with pytest.raises(TypeError, match="MuJoCo"):
        sdmjx.step(device, state, refresh=False)


def test_control_callback_observes_live_state_and_runs_once_per_step(motor):
    data, reference = mujoco.MjData(motor), mujoco.MjData(motor)
    data.qvel[0] = reference.qvel[0] = -0.02
    seen = []

    def apply(d):
        d.ctrl[0] = 2.0 - 3.0 * d.qvel[0]
        d.qfrc_applied[0] = 0.3 + d.time
        d.xfrc_applied[1, 2] = 0.1 - d.qpos[0]

    def controller(m, d):
        assert m is motor and d is data
        assert mujoco.get_mjcb_control() is controller
        assert not jax.config.jax_enable_x64
        np.testing.assert_allclose(d.sensordata, [d.qpos[0], d.qvel[0]])
        assert d.xpos[1, 2] == pytest.approx(0.049 + d.qpos[0])
        seen.append((d.time, d.ncon))
        apply(d)

    for _ in range(6):
        apply(reference)
        sdmjx.step(motor, reference)
    with jax.enable_x64(False), registered_control(controller):
        sdmjx.step(motor, data, 5)
        assert len(seen) == 5
        sdmjx.step(motor, data)
        assert mujoco.get_mjcb_control() is controller
    np.testing.assert_allclose([t for t, _ in seen], np.arange(6) * motor.opt.timestep)
    assert seen[0][1] > 0
    assert_same_step(data, reference)
    assert data.ncon == reference.ncon
    np.testing.assert_allclose(data.efc_force, reference.efc_force, atol=1e-10)
    np.testing.assert_allclose(data.efc_J, reference.efc_J, atol=1e-10)


def test_control_callback_failure_keeps_previous_steps_and_registration(motor):
    data = mujoco.MjData(motor)
    times = []

    def controller(m, d):
        times.append(d.time)
        if len(times) == 2:
            raise RuntimeError("controller stopped")

    with registered_control(controller):
        with pytest.raises(RuntimeError, match="controller stopped"):
            sdmjx.step(motor, data, 4, refresh=False)
        assert mujoco.get_mjcb_control() is controller
    assert times == [0, motor.opt.timestep]
    assert data.time == motor.opt.timestep


def test_disabled_actuation_skips_control(motor):
    data = mujoco.MjData(motor)
    motor.opt.disableflags |= mujoco.mjtDisableBit.mjDSBL_ACTUATION
    with registered_control(lambda m, d: pytest.fail("Controller called with actuation disabled")):
        sdmjx.step(motor, data, 3)
    assert data.time == pytest.approx(3 * motor.opt.timestep)


def test_other_callbacks_still_raise_before_control(native):
    data = mujoco.MjData(native)
    original = mujoco.get_mjcb_passive()
    try:
        mujoco.set_mjcb_passive(lambda m, d: None)
        with registered_control(lambda m, d: pytest.fail("Unexpected control callback")):
            with pytest.raises(ValueError, match="mjcb_passive"):
                sdmjx.step(native, data, nstep=2)
    finally:
        mujoco.set_mjcb_passive(original)
    assert data.time == 0
