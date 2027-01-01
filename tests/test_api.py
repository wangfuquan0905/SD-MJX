import jax
import jax.numpy as jnp
import mujoco
import numpy as np
import pytest
from mujoco import mjx

import sdmjx


def test_native_roundtrip_with_active_contacts(native):
    d = mujoco.MjData(native)
    d.time, d.qvel[1], d.qfrc_applied[0] = 0.1, 0.4, 1.25
    mujoco.mj_forward(native, d)
    assert d.ncon > 0
    model, data = sdmjx.from_mujoco(native, d)
    assert native.opt.cone == mujoco.mjtCone.mjCONE_PYRAMIDAL
    assert model.opt.cone == mjx.ConeType.ELLIPTIC
    restored = sdmjx.to_mujoco(native, data)
    for field in ("qpos", "qvel", "time", "qfrc_applied"):
        np.testing.assert_array_equal(getattr(restored, field), getattr(d, field))
    mujoco.mj_step(native, restored)
    assert restored.time > d.time


def test_upstream_mjx_can_run_before_and_after(native):
    native.opt.cone = mujoco.mjtCone.mjCONE_ELLIPTIC
    model = mjx.put_model(native)
    data = mjx.make_data(model)
    baseline = jax.jit(mjx.step)(model, data)
    updated = jax.jit(sdmjx.step)(model, data)
    second = jax.jit(lambda m, d: mjx.step(m, d))(model, data)
    np.testing.assert_allclose(second.qvel, baseline.qvel, atol=1e-12)
    assert isinstance(updated, mjx.Data)
    assert updated.time == data.time + native.opt.timestep
    assert updated.qfrc_constraint[2] > 0
    assert np.all(np.isfinite(updated.qvel))
    assert data.time == 0


def test_raw_pyramidal_mjx_has_actionable_error(native):
    model = mjx.put_model(native)
    with pytest.raises(ValueError, match="elliptic"):
        sdmjx.step(model, mjx.make_data(model))


def test_unconstrained_batch_matches_mjx():
    native = mujoco.MjModel.from_xml_string("""
    <mujoco><worldbody><body><freejoint/><geom size=".05" mass="1"/></body></worldbody></mujoco>
    """)
    model, data = sdmjx.from_mujoco(native)

    def advance(speed):
        d = data.replace(qvel=data.qvel.at[0].set(speed))
        return sdmjx.step(model, d).qpos, mjx.step(model, d).qpos

    actual, expected = jax.jit(jax.vmap(advance))(jnp.array([-0.2, 0.0, 0.3]))
    np.testing.assert_allclose(actual, expected, atol=1e-12)


def test_forward_has_no_time_integration(native):
    model, data = sdmjx.from_mujoco(native)
    out = jax.jit(sdmjx.forward)(model, data)
    assert out.time == data.time
    np.testing.assert_array_equal(out.qpos, data.qpos)
    assert out.qacc[2] > 0


@pytest.mark.parametrize("width", [0, -1, float("nan")])
def test_cfd_rejects_invalid_widths(width):
    with pytest.raises(ValueError, match="width"):
        sdmjx.CFD(reference_width=width)


@pytest.mark.parametrize("condim", [1, 3, 4, 6])
def test_contact_dimensions(condim):
    native = mujoco.MjModel.from_xml_string(f"""
    <mujoco>
      <default><geom condim="{condim}"/></default>
      <worldbody>
        <geom type="plane" size="0 0 .1"/>
        <body pos="0 0 .049">
          <freejoint/><geom type="sphere" size=".05" mass="1"/>
        </body>
      </worldbody>
    </mujoco>""")
    model, data = sdmjx.from_mujoco(native)
    out = jax.jit(sdmjx.step)(model, data)
    assert out.qfrc_constraint[2] > 0
    assert np.isfinite(out.qvel).all()


def test_joint_constraint_without_contacts():
    native = mujoco.MjModel.from_xml_string("""
    <mujoco><worldbody><body>
      <joint type="slide" frictionloss="0.03"/>
      <geom type="sphere" size=".05" mass="1"/>
    </body></worldbody></mujoco>""")
    model, data = sdmjx.from_mujoco(native)
    updated = jax.jit(sdmjx.step)(model, data)
    assert updated.qfrc_constraint[0] > 0
    assert np.isfinite(updated.qvel).all()


def test_primitive_with_actuator():
    native = mujoco.MjModel.from_xml_string("""
    <mujoco>
      <option integrator="implicitfast"/>
      <worldbody><body>
        <joint name="x" type="slide" axis="1 0 0"/>
        <geom type="sphere" size=".05" mass="1"/>
      </body></worldbody>
      <actuator><motor joint="x"/></actuator>
    </mujoco>""")
    model, data = sdmjx.from_mujoco(native)

    def velocity(ctrl):
        return sdmjx.step(model, data.replace(ctrl=ctrl)).qvel[0]

    sensitivity = jax.jit(jax.grad(velocity))(data.ctrl)
    np.testing.assert_allclose(sensitivity, [native.opt.timestep])


def test_native_integration_cannot_mutate_imported_state(native):
    host = mujoco.MjData(native)
    host.qvel[0] = 0.1
    q, v = host.qpos.copy(), host.qvel.copy()
    _, snapshot = sdmjx.from_mujoco(native, host)
    mujoco.mj_step(native, host)
    assert not np.array_equal(host.qpos, q)
    np.testing.assert_array_equal(snapshot.qpos, q)
    np.testing.assert_array_equal(snapshot.qvel, v)
    assert snapshot.time == 0.0
