from itertools import product

import jax
import jax.numpy as jnp
import mujoco
import numpy as np

import sdmjx
from sdmjx._contact.normal import solve_normal_result


def test_normal_ad_at_iteration_limit():
    a = jnp.array(list(product((-0.04, 0.04), repeat=3)))
    b = a + jnp.array([0.09, 0.0, 0.0])

    def solve(t):
        return solve_normal_result(a, b, jnp.array([0.01, 1.0, 0.01 + t]), 0.07)

    def normal(t):
        return solve(t)["normal"]

    h = 1e-6
    result = solve(0.0)
    assert result["iterations"] == 10 and result["reached_limit"]
    fd = (normal(h) - normal(-h)) / (2 * h)
    assert np.linalg.norm(fd) > 1e-6
    np.testing.assert_allclose(jax.jacrev(normal)(0.0), fd, rtol=1e-4, atol=1e-9)


def test_cfd_changes_only_the_selected_gradient(native):
    model, data = sdmjx.from_mujoco(native)

    def velocity(z, cfd):
        d = data.replace(qpos=data.qpos.at[2].set(z))
        return sdmjx.step(model, d, cfd=cfd).qvel[2]

    evaluate = jax.jit(jax.value_and_grad(velocity))
    physical, zero = evaluate(0.0504, None)
    guided, gradient = evaluate(0.0504, sdmjx.CFD(pairs=((1, 0),)))
    excluded, masked = evaluate(0.0504, sdmjx.CFD(pairs=()))
    assert physical == guided == excluded
    assert zero == masked == 0.0
    assert np.isfinite(gradient) and gradient < 0


def test_convex_step_gradient():
    # Tilted box on a box. This checks the normal, center, rays and elliptic adjoint together.
    native = mujoco.MjModel.from_xml_string("""
    <mujoco>
      <option timestep=".005" tolerance="1e-12"><flag warmstart="disable"/></option>
      <worldbody>
        <geom type="box" size=".1 .08 .05" pos=".01 0 -.05"/>
        <body pos="0 0 .049" euler="0.5 0.3 3">
          <freejoint/><geom type="box" size=".05 .04 .05" mass=".5" friction=".4"/>
        </body>
      </worldbody>
    </mujoco>""")
    model, state = sdmjx.from_mujoco(native)
    data = state.replace(qvel=state.qvel.at[:3].set(jnp.array([0.02, 0.013, -0.01])))

    def velocity(q):
        return sdmjx.step(model, data.replace(qpos=q)).qvel[2]

    evaluate = jax.jit(jax.value_and_grad(velocity))
    vz, grad = evaluate(data.qpos)
    # Fixed reference from the pre-extraction double precision implementation.
    np.testing.assert_allclose(vz, 0.005293406348742049, atol=1e-8)
    h = 1e-7
    plus = evaluate(data.qpos.at[2].add(h))[0]
    minus = evaluate(data.qpos.at[2].add(-h))[0]
    np.testing.assert_allclose(grad[2], (plus - minus) / (2 * h), rtol=2e-3)
    assert np.all(np.isfinite(grad))


def test_mesh_pair_vertex_gradient():
    native = mujoco.MjModel.from_xml_string("""
    <mujoco>
      <option timestep=".005" tolerance="1e-12"/>
      <asset><mesh name="block" vertex="
        -.05 -.04 -.05  .05 -.04 -.05  .05 .04 -.05  -.05 .04 -.05
        -.05 -.04  .05  .05 -.04  .05  .05 .04  .05  -.05 .04  .05"/>
      </asset>
      <worldbody>
        <geom type="mesh" mesh="block" pos="0 0 -.05"/>
        <body pos="0 0 .049">
          <freejoint/><geom type="mesh" mesh="block" mass=".5"/>
        </body>
      </worldbody>
    </mujoco>""")
    model, state = sdmjx.from_mujoco(native)
    hull = sdmjx.Mesh.from_model(model)

    def velocity(vertices):
        return sdmjx.step(hull.replace(model, vertices), state).qvel[2]

    evaluate = jax.jit(jax.value_and_grad(velocity))
    value, gradient = evaluate(hull.vertices)
    assert value > 0
    assert np.isfinite(gradient).all()
    h = 1e-6
    plus = evaluate((1 + h) * hull.vertices)[0]
    minus = evaluate((1 - h) * hull.vertices)[0]
    fd = (plus - minus) / (2 * h)
    assert abs(fd) > 1e-3
    np.testing.assert_allclose((gradient * hull.vertices).sum(), fd, rtol=0.005)
