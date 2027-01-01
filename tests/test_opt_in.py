"""Exercise SD-MJX as an optional operation on standard MuJoCo and MJX data."""

import subprocess
import sys

import jax
import jax.numpy as jnp
import mujoco
import numpy as np
import pytest
from mujoco import mjx

import sdmjx


def test_import_preserves_native_entry_points_and_jax_settings():
    # In the test process sdmjx has already been imported during collection.
    source = """
import importlib.util
import jax
import mujoco
from mujoco import mjx
from mujoco.mjx._src import collision_driver

native = (mujoco.mj_step, mujoco.mj_forward, mjx.step, mjx.forward, mjx.put_model, mjx.make_data)
registry = dict(collision_driver._COLLISION_FUNC)
precision = jax.config.jax_enable_x64

import sdmjx

assert native == (mujoco.mj_step, mujoco.mj_forward, mjx.step, mjx.forward, mjx.put_model, mjx.make_data)
assert registry == collision_driver._COLLISION_FUNC
assert precision == jax.config.jax_enable_x64
assert importlib.util.find_spec("sdmjx.mjx") is None
"""
    subprocess.run([sys.executable, "-IB", "-c", source], check=True)


@pytest.fixture
def elliptic(native):
    native.opt.cone = mujoco.mjtCone.mjCONE_ELLIPTIC
    native.opt.solver = mujoco.mjtSolver.mjSOL_NEWTON
    return native


def test_live_state_round_trip_through_upstream_mjx(elliptic):
    host = mujoco.MjData(elliptic)
    host.qvel[0], host.time = 0.15, 0.125
    mujoco.mj_forward(elliptic, host)
    qpos_view = host.qpos
    model = mjx.put_model(elliptic, impl="jax")
    data = mjx.put_data(elliptic, host, impl="jax")
    np.testing.assert_array_equal(data.xpos, host.xpos)
    result = jax.jit(sdmjx.step)(model, data)
    assert isinstance(result, mjx.Data)
    assert host.time == data.time == 0.125
    mjx.get_data_into(host, elliptic, result)
    np.testing.assert_array_equal(qpos_view, result.qpos)
    np.testing.assert_array_equal(host.qvel, result.qvel)
    np.testing.assert_allclose(host.time, 0.125 + elliptic.opt.timestep)
    mujoco.mj_step(elliptic, host)
    np.testing.assert_allclose(host.time, 0.125 + 2 * elliptic.opt.timestep)


def test_native_and_differentiable_steps_can_share_a_rollout(elliptic):
    model = mjx.put_model(elliptic, impl="jax")
    initial = mjx.make_data(model)

    @jax.jit
    def advance(d):
        state = mjx.step(model, d)
        state = sdmjx.step(model, state)
        return mjx.step(model, state)

    result = advance(initial)
    assert initial.time == 0
    np.testing.assert_allclose(result.time, 3 * elliptic.opt.timestep)
    assert np.isfinite(result.qvel).all()
    qpos = mjx.get_state(model, result, mujoco.mjtState.mjSTATE_QPOS)
    np.testing.assert_array_equal(qpos, result.qpos)


def test_native_mjx_batch_export(elliptic):
    model = mjx.put_model(elliptic, impl="jax")
    data = mjx.make_data(model)

    def advance(v):
        return sdmjx.step(model, data.replace(qvel=data.qvel.at[0].set(v)))

    batch = jax.jit(jax.vmap(advance))(jnp.array([-0.1, 0.2]))
    exported = mjx.get_data(elliptic, batch)
    assert len(exported) == 2
    for i, host in enumerate(exported):
        assert isinstance(host, mujoco.MjData)
        np.testing.assert_array_equal(host.qpos, batch.qpos[i])
        np.testing.assert_array_equal(host.qvel, batch.qvel[i])


def test_direct_mjx_setup_matches_frozen_snapshot_path(elliptic):
    model = mjx.put_model(elliptic, impl="jax")
    state = mjx.make_data(model)
    reference_model, reference_state = sdmjx.from_mujoco(elliptic)

    def force(m, d, z):
        start = d.replace(qpos=d.qpos.at[2].set(z))
        return sdmjx.forward(m, start, cfd=sdmjx.CFD(pairs=((0, 1),))).qfrc_constraint[2]

    evaluate = jax.jit(jax.value_and_grad(force, argnums=2))
    actual = evaluate(model, state, state.qpos[2])
    reference = evaluate(reference_model, reference_state, state.qpos[2])
    np.testing.assert_array_equal(actual, reference)
    assert np.all(np.isfinite(actual))
    assert actual[0] > 0 and actual[1] != 0
