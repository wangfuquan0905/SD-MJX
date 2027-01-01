"""Compare MuJoCo, MJX and SD-MJX from one initial contact state."""

import jax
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
      <freejoint/>
      <geom type="box" size="0.05 0.05 0.05" mass="1"/>
    </body>
  </worldbody>
</mujoco>
"""


def main():
    jax.config.update("jax_enable_x64", True)
    native = mujoco.MjModel.from_xml_string(XML)
    host = mujoco.MjData(native)
    model = mjx.put_model(native, impl="jax")
    initial = mjx.make_data(model)
    initial = initial.replace(qvel=initial.qvel.at[0].set(0.1))
    host.qvel[0] = 0.1

    # Each call starts at t = 0. Both JAX functions accept the same MJX objects.
    mujoco.mj_step(native, host)
    baseline = jax.jit(mjx.step)(model, initial)
    result = jax.jit(sdmjx.step)(model, initial)

    print("Vertical velocity after one step")
    for name, state in (("MuJoCo", host), ("MJX", baseline), ("SD-MJX", result)):
        print(f"{name:8} {state.qvel[2]: .8f} m/s")
        np.testing.assert_allclose(state.time, native.opt.timestep)
    assert initial.time == 0.0


if __name__ == "__main__":
    main()
