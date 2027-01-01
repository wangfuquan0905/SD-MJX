"""Differentiate two control sequences through contact with scan and vmap."""

import jax
import jax.numpy as jnp
import mujoco
import numpy as np
from mujoco import mjx

import sdmjx

XML = """
<mujoco>
  <option timestep="0.005" cone="elliptic" solver="Newton"/>
  <worldbody>
    <geom type="plane" size="0 0 0.1"/>
    <body pos="0 0 0.049">
      <joint name="height" type="slide" axis="0 0 1"/>
      <geom type="sphere" size="0.05" mass="1"/>
    </body>
  </worldbody>
  <actuator><motor joint="height"/></actuator>
</mujoco>
"""


def main():
    jax.config.update("jax_enable_x64", True)
    native = mujoco.MjModel.from_xml_string(XML)
    model = mjx.put_model(native, impl="jax")
    initial = mjx.make_data(model)

    def advance(state, control):
        updated = sdmjx.step(model, state.replace(ctrl=control))
        return updated, None

    def final_velocity(controls):
        final, _ = jax.lax.scan(advance, initial, controls)
        return final.qvel[0]

    # Each row is a separate rollout from the same initial state.
    controls = jnp.stack([jnp.zeros((4, native.nu)), jnp.ones((4, native.nu))])
    evaluate = jax.jit(jax.vmap(jax.value_and_grad(final_velocity)))
    speeds, gradients = evaluate(controls)
    print("Final speeds (m/s)", np.asarray(speeds))
    print("Velocity derivatives by step (m/s per N)", np.asarray(gradients[:, :, 0]))
    if not (np.isfinite(speeds).all() and np.isfinite(gradients).all() and speeds[1] > speeds[0]):
        raise RuntimeError("Expected finite gradients and a larger velocity under upward force.")


if __name__ == "__main__":
    main()
