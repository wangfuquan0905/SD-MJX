"""Differentiate a four-step contact rollout with respect to hull scale."""

import jax
import mujoco
import numpy as np
from mujoco import mjx

import sdmjx

XML = """
<mujoco>
  <option timestep="0.005" tolerance="1e-12" cone="elliptic" solver="Newton"/>
  <asset>
    <mesh name="block" vertex="
      -0.05 -0.04 -0.05    0.05 -0.04 -0.05    0.05 0.04 -0.05   -0.05 0.04 -0.05
      -0.05 -0.04  0.05    0.05 -0.04  0.05    0.05 0.04  0.05   -0.05 0.04  0.05"/>
  </asset>
  <worldbody>
    <geom type="plane" size="0 0 0.1"/>
    <body pos="0 0 0.049">
      <freejoint/>
      <geom type="mesh" mesh="block" mass="0.5"/>
    </body>
  </worldbody>
</mujoco>
"""


def main():
    jax.config.update("jax_enable_x64", True)
    native = mujoco.MjModel.from_xml_string(XML)
    model = mjx.put_model(native, impl="jax")
    state = mjx.make_data(model)
    hull = sdmjx.Mesh.from_model(model, native.mesh("block").id)

    def height(scale):
        scaled = hull.replace(model, scale * hull.vertices)

        def advance(data, _):
            return sdmjx.step(scaled, data), None

        final, _ = jax.lax.scan(advance, state, None, length=4)
        return final.qpos[2]

    evaluate = jax.jit(jax.value_and_grad(height))
    value, derivative = evaluate(1.0)
    h = 1e-5
    numerical = (evaluate(1 + h)[0] - evaluate(1 - h)[0]) / (2 * h)
    print(f"Final height             {value:.8f} m")
    print(f"Derivative w.r.t. scale  {derivative:.8f} m")
    print(f"Central difference       {numerical:.8f} m")
    np.testing.assert_allclose(derivative, numerical, rtol=0.005, atol=1e-7)


if __name__ == "__main__":
    main()
