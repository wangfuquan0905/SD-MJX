import jax
import mujoco
import pytest

jax.config.update("jax_enable_x64", True)


@pytest.fixture
def native():
    return mujoco.MjModel.from_xml_string("""
    <mujoco>
      <option timestep="0.005" tolerance="1e-12"/>
      <worldbody>
        <geom type="plane" size="0 0 0.1"/>
        <body pos="0 0 0.049">
          <freejoint/>
          <geom type="box" size="0.05 0.04 0.05" mass="0.5"/>
        </body>
      </worldbody>
    </mujoco>""")
