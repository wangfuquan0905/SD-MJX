"""Check the native integration state and the standalone MJCF diagnostic."""

import subprocess
import sys
from pathlib import Path

import jax
import mujoco
import numpy as np
import pytest

import sdmjx

CHECK_MODEL = Path(__file__).resolve().parents[1] / "examples" / "check_model.py"
XML = """
<mujoco>
  <option timestep="0.003" integrator="implicitfast" solver="CG"/>
  <size nuserdata="2"/>
  <worldbody>
    <body mocap="true" name="target"/>
    <body>
      <joint name="x" type="slide" axis="1 0 0"/>
      <geom type="sphere" size=".05" mass="1"/>
    </body>
  </worldbody>
  <actuator><general joint="x" dyntype="filter" dynprm="0.1"/></actuator>
</mujoco>
"""


def test_native_snapshot_preserves_inputs_and_solver_options():
    native = mujoco.MjModel.from_xml_string(XML)
    data = mujoco.MjData(native)
    data.ctrl[0], data.act[0] = 0.5, 0.25
    data.userdata[:] = (2.0, 3.0)
    data.mocap_pos[0] = (0.1, 0.2, 0.3)
    data.mocap_quat[0] = (0, 0, 1, 0)
    data.xfrc_applied[-1, 0] = 1.25
    fields = ("ctrl", "act", "mocap_pos", "mocap_quat", "userdata", "xfrc_applied")
    expected = {name: getattr(data, name).copy() for name in fields}
    model, snapshot = sdmjx.from_mujoco(native, data)
    mujoco.mj_resetData(native, data)
    restored = sdmjx.to_mujoco(native, snapshot)
    for name in fields:
        np.testing.assert_array_equal(getattr(restored, name), expected[name])
    assert native.opt.solver == mujoco.mjtSolver.mjSOL_CG
    assert native.opt.cone == mujoco.mjtCone.mjCONE_PYRAMIDAL
    assert model.opt.integrator == native.opt.integrator
    assert model.opt.timestep == native.opt.timestep


def test_native_export_requires_one_state(native):
    _, data = sdmjx.from_mujoco(native)
    batched = jax.tree.map(lambda x: x[None], data)
    with pytest.raises(ValueError, match="unbatched"):
        sdmjx.to_mujoco(native, batched)


def test_mixed_contact_layout_has_actionable_error():
    model = mujoco.MjModel.from_xml_string("""
    <mujoco>
      <worldbody>
        <geom type="plane" size="0 0 .1" condim="1"/>
        <body><freejoint/><geom size=".05" condim="1"/></body>
        <body pos="1 0 0"><freejoint/><geom size=".05" condim="3"/></body>
      </worldbody>
    </mujoco>
    """)
    with pytest.raises(ValueError, match="cannot mix condim=1"):
        sdmjx.from_mujoco(model)


def run_check(path, *flags):
    return subprocess.run(
        [sys.executable, "-I", "-B", str(CHECK_MODEL), str(path), *flags],
        text=True,
        capture_output=True,
        check=False,
        cwd=path.parent.parent,
    )


@pytest.mark.parametrize("execute", [False, True])
def test_check_model_with_relative_include(tmp_path, execute):
    part = tmp_path / "part.xml"
    part.write_text(XML)
    path = tmp_path / "my model.xml"
    path.write_text('<mujoco><include file="part.xml"/></mujoco>')
    result = run_check(path, *(["--step"] if execute else []))
    assert result.returncode == 0, result.stderr
    assert "SD-MJX | MuJoCo " in result.stdout
    assert "device copy only" in result.stdout
    assert ("One finite step at t = 0.003 s" if execute else "step tracing") in result.stdout
    assert part.read_text() == XML


def test_check_model_explains_unsupported_integrator_and_missing_path(tmp_path):
    path = tmp_path / "scene.xml"
    missing = run_check(path)
    assert missing.returncode != 0 and "does not exist" in missing.stderr
    path.write_text(XML.replace("implicitfast", "RK4"))
    result = run_check(path)
    assert result.returncode != 0 and "Traceback" not in result.stderr
    assert "Euler" in result.stderr and "implicitfast" in result.stderr


def test_cli_uses_native_setup_for_compatible_xml(tmp_path):
    path = tmp_path / "native.xml"
    path.write_text(XML.replace('solver="CG"', 'solver="Newton" cone="elliptic"'))
    result = run_check(path)
    assert result.returncode == 0, result.stderr
    assert "mjx.put_model and mjx.make_data" in result.stdout
    assert "device copy only" not in result.stdout


def test_cli_explains_frictionless_setup(tmp_path):
    path = tmp_path / "frictionless.xml"
    path.write_text("""
    <mujoco>
      <option solver="Newton" cone="elliptic"/>
      <default><geom condim="1"/></default>
      <worldbody>
        <geom type="plane" size="0 0 .1"/>
        <body pos="0 0 .049"><freejoint/><geom size=".05"/></body>
      </worldbody>
    </mujoco>
    """)
    result = run_check(path)
    assert result.returncode == 0, result.stderr
    assert "sdmjx.from_mujoco" in result.stdout and "condim=1" in result.stdout


def test_installed_cli_explains_arguments():
    cli = [sys.executable, "-IB", "-m", "sdmjx_check"]
    info = subprocess.run([*cli, "--version"], check=True, capture_output=True, text=True)
    assert info.stdout.strip() == "SD-MJX"
    result = subprocess.run([*cli, "--step"], check=False, capture_output=True, text=True)
    assert result.returncode == 2 and "requires the path" in result.stderr
