"""Use the original MuJoCo model, controls and data throughout a rollout."""

import mujoco

import sdmjx

XML = """
<mujoco>
  <option timestep="0.005"/>
  <worldbody>
    <geom type="plane" size="0 0 0.1"/>
    <body pos="0 0 0.06">
      <joint name="height" type="slide" axis="0 0 1"/>
      <geom type="sphere" size="0.05" mass="1"/>
    </body>
  </worldbody>
  <actuator><motor joint="height"/></actuator>
</mujoco>
"""


def main():
    model = mujoco.MjModel.from_xml_string(XML)
    data = mujoco.MjData(model)
    # Hold each input for 50 steps. Only the final pose needs native contacts.
    data.ctrl[0] = 2.0
    sdmjx.step(model, data, nstep=50, refresh=False)
    data.ctrl[0] = 0.0
    sdmjx.step(model, data, nstep=50)

    print(f"Time {data.time:.3f} s, height {data.xpos[1, 2]:.5f} m")
    assert abs(data.time - 100 * model.opt.timestep) < 1e-12
    assert data.qfrc_constraint[0] > 0
    assert data.ncon > 0

    # Continue with MuJoCo using the same data object.
    mujoco.mj_step(model, data)
    print(f"After a native step {data.time:.3f} s")


if __name__ == "__main__":
    main()
