"""Take one SD-MJX step from live MuJoCo data, then resume native simulation."""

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
      <geom type="sphere" size="0.05" mass="1"/>
    </body>
  </worldbody>
</mujoco>
"""


def main():
    jax.config.update("jax_enable_x64", True)
    native = mujoco.MjModel.from_xml_string(XML)
    host = mujoco.MjData(native)
    host.qvel[0] = 0.1
    mujoco.mj_forward(native, host)

    # Upload with MJX, choose the differentiable step, then reuse the live MjData.
    model = mjx.put_model(native, impl="jax")
    state = mjx.put_data(native, host, impl="jax")
    state = jax.jit(sdmjx.step)(model, state)
    mjx.get_data_into(host, native, state)
    np.testing.assert_array_equal(host.qpos, state.qpos)
    np.testing.assert_allclose(host.time, native.opt.timestep)
    print(f"After SD-MJX step   {host.time:.3f} s")

    mujoco.mj_step(native, host)
    np.testing.assert_allclose(host.time, 2 * native.opt.timestep)
    print(f"After MuJoCo step   {host.time:.3f} s")


if __name__ == "__main__":
    main()
