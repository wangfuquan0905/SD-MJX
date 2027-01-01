"""Run a MuJoCo feedback controller once per SD-MJX timestep."""

import mujoco

import sdmjx

XML = """
<mujoco>
  <option timestep="0.005"/>
  <worldbody>
    <body>
      <joint name="slide" type="slide" axis="1 0 0"/>
      <geom size="0.05" mass="1"/>
    </body>
  </worldbody>
  <actuator><motor joint="slide"/></actuator>
  <sensor><jointpos joint="slide"/></sensor>
</mujoco>
"""


def main():
    model = mujoco.MjModel.from_xml_string(XML)
    data = mujoco.MjData(model)
    times = []

    def controller(model, data):
        times.append(data.time)
        error = 0.1 - data.sensordata[0]
        data.ctrl[0] = 100.0 * error - 20.0 * data.qvel[0]

    # MuJoCo registers callbacks process-wide. Restore the previous one on exit.
    previous = mujoco.get_mjcb_control()
    try:
        mujoco.set_mjcb_control(controller)
        sdmjx.step(model, data, nstep=100)
    finally:
        mujoco.set_mjcb_control(previous)

    assert len(times) == 100
    assert abs(times[-1] - 99 * model.opt.timestep) < 1e-12
    assert 0.09 < data.qpos[0] < 0.1
    print(f"{len(times)} control calls, time {data.time:.3f} s, position {data.qpos[0]:.5f} m")


if __name__ == "__main__":
    main()
