"""Run a CPU- or GPU-backed installation check with real contact and a gradient."""

import jax
import mujoco
import numpy as np

from .api import from_mujoco, step

SCENE = """
<mujoco>
  <option timestep="0.005" cone="elliptic" solver="Newton" tolerance="1e-12"/>
  <worldbody>
    <geom type="box" size="0.1 0.1 0.05" pos="0 0 -0.05"/>
    <body pos="0 0 0.049">
      <freejoint/>
      <geom type="box" size="0.05 0.04 0.05" mass="0.5"/>
    </body>
  </worldbody>
</mujoco>
"""


def main():
    jax.config.update("jax_enable_x64", True)
    print(f"SD-MJX | MuJoCo {mujoco.__version__} | JAX {jax.__version__}")
    print(f"Compiling a contact step on {jax.devices()[0].device_kind}...", flush=True)
    model, data = from_mujoco(mujoco.MjModel.from_xml_string(SCENE))

    def velocity(height):
        start = data.replace(qpos=data.qpos.at[2].set(height))
        return step(model, start).qvel[2]

    evaluate = jax.jit(jax.value_and_grad(velocity))
    z, h = data.qpos[2], 1e-6
    vz, gradient = evaluate(z)
    fd = (evaluate(z + h)[0] - evaluate(z - h)[0]) / (2 * h)
    print(f"Vertical velocity        {vz:.8f} m/s")
    print(f"Derivative w.r.t. height {gradient:.8f} 1/s")
    print(f"Central difference       {fd:.8f} 1/s")
    if not (np.isfinite(vz) and vz > 0 and gradient < 0 and np.isclose(gradient, fd, rtol=0.002)):
        raise SystemExit("Contact or gradient check failed. Try JAX_PLATFORMS=cpu python -m sdmjx.")
    print("PASS  Contact and reverse-mode differentiation")


if __name__ == "__main__":
    main()
