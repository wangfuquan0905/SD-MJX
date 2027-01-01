# SD-MJX

[![Package and test](https://github.com/wangfuquan0905/SD-MJX/actions/workflows/ci.yml/badge.svg)](https://github.com/wangfuquan0905/SD-MJX/actions/workflows/ci.yml)

SD-MJX adds differentiable rigid-body contact to MuJoCo and MJX. Use
`sdmjx.step` with your existing model and data. In MuJoCo it updates
`MjData` in place. In MJX it returns a new state you can differentiate.
Importing SD-MJX leaves native simulation functions and JAX settings unchanged.

[Installation](docs/installation.md) · [Using MuJoCo and MJX](docs/migration.md) · [API](docs/api.md) · [Experiments](#experiments) · [Changelog](CHANGELOG.md)

[Download SD-MJX](https://github.com/wangfuquan0905/SD-MJX/releases/latest) · [Experimental data, figures and videos](https://github.com/wangfuquan0905/SD-MJX/releases/latest/download/SD-MJX-results.zip)

## Install and verify

From the repository root on Linux, use Python 3.11 or 3.12.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install .
sdmjx-check
```

The check compiles a 5 ms contact step and compares a reverse-mode gradient
with a central difference. Look for `PASS  Contact and reverse-mode differentiation`.
See [installation options](docs/installation.md) for a private checkout,
a release wheel or NVIDIA GPU support.

## MuJoCo

Add `import sdmjx` and change the call from `mujoco.mj_step(model, data)`
to `sdmjx.step(model, data)`. Keep your model loading, controls and viewer.

```python
import mujoco
import sdmjx

model = mujoco.MjModel.from_xml_path("scene.xml")
data = mujoco.MjData(model)
sdmjx.step(model, data, nstep=1000)
print(data.time, data.qpos)
```

Omit `nstep` for one step. The first call converts the model and compiles
the step. Without a control callback, consecutive steps run on the device
with one final writeback to the same `data` object. The return value is
`None`. A registered `mjcb_control` runs on the host before each step.

By default MuJoCo refreshes its contact buffers once at the final pose.
Use `refresh=False` to skip that solve when you only need the state, step
outputs or kinematics. Native contact rows can then be stale. See the
[native API](docs/api.md#native-mujoco) and [control example](examples/control_callback.py).

## MJX

For an existing MJX program with a compatible `model` and `state`, add
`import sdmjx`. Both calls below start from the same state.

```python
import mujoco
from mujoco import mjx
import sdmjx

baseline = mjx.step(model, state)
result = sdmjx.step(model, state)
```

Both results are standard `mjx.Data` objects. Keep using MJX for setup,
batch export and utilities. For a rollout, compile your chosen step once
with `jax.jit` and reuse it. Learn how to
[start from a live MuJoCo state](docs/migration.md#start-from-a-live-mujoco-state)
or [update existing imports](docs/migration.md#update-existing-imports).

## Try a gradient

This standalone example measures how release height affects vertical speed
after contact. The block starts with 1 mm of overlap.

```python
import jax
import mujoco
from mujoco import mjx
import sdmjx

jax.config.update("jax_enable_x64", True)
native = mujoco.MjModel.from_xml_string("""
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
""")
model = mjx.put_model(native, impl="jax")
state = mjx.make_data(model)


def vertical_speed(z):
    initial = state.replace(qpos=state.qpos.at[2].set(z))
    return sdmjx.step(model, initial).qvel[2]


evaluate = jax.jit(jax.value_and_grad(vertical_speed))
speed, derivative = evaluate(state.qpos[2])
print(float(speed), float(derivative))
```

Expect about `0.01187` m/s and `-13.174` 1/s. Raising the block slightly
reduces the contact response in this configuration.

## Use your scene

Keep the XML and its assets together. The check prints the recommended
setup for your model. Add `--step` to execute one step from reset.

```bash
sdmjx-check path/to/scene.xml
sdmjx-check path/to/scene.xml --step
```

| Starting point | Setup |
| --- | --- |
| Compatible MJX JAX model and state | Pass the existing objects directly to `sdmjx.step` or `sdmjx.forward`. |
| Existing MuJoCo loop | Call `sdmjx.step(native, host)` directly. The device copy uses elliptic friction and Newton. |
| MuJoCo state for gradients or long rollouts | Convert once with `model, state = sdmjx.from_mujoco(native, host)` and keep the loop in JAX. |
| Explicit transfers with matching elliptic Newton settings | Use `mjx.put_model`, `mjx.put_data` and `mjx.get_data_into`. |

## Examples

Each example includes its own scene and runs without a viewer.

| Command | Demonstration |
| --- | --- |
| [`python examples/native_step.py`](examples/native_step.py) | Hold each control for 50 steps and refresh contacts at the end. |
| [`python examples/control_callback.py`](examples/control_callback.py) | Run a feedback controller with MuJoCo's `mjcb_control` callback. |
| [`python examples/interop.py`](examples/interop.py) | Compare MuJoCo, MJX and SD-MJX from the same initial state. |
| [`python examples/native_state.py`](examples/native_state.py) | Take a differentiable step and resume in the original MuJoCo data object. |
| [`python examples/rollout.py`](examples/rollout.py) | Batch control sequences with `vmap` and differentiate through `lax.scan`. |
| [`python examples/shape_gradient.py`](examples/shape_gradient.py) | Edit a convex collision mesh and check a four-step shape gradient. |

## Experiments

The [experiment guide](docs/experiments.md) links the figures to their data,
explains the timing protocols and describes the research code used for fitting.

### Static scene optimization

![Four SPARCS scenes with the input photograph, initial reconstruction and optimized geometry in each column.](docs/figures/static.png)

We released each scene from rest in native MuJoCo for 60 seconds. Maximum
object displacement fell in all four scenes, from **48.30–208.80 mm** before
optimization to **2.29–33.95 mm** afterward. Compared with SPARCS, scene 003
had more drift and scene 004 had higher peak energy.

[Per-scene results and training times](docs/static-results.md) · [Static data](docs/data/static.csv)

### Fitting the motion of a cup

![Observed push, reference cup and simulated geometry before and after fitting. The orange object is the pusher.](docs/figures/cup.png)

With the robot motion fixed, we adjusted 287 mesh vertices to fit the cup's
planar position in four frames over 0.3 seconds. RMS error fell from
**4.234 to 0.524 mm** (87.6%) within that window.

[Fitting protocol](docs/experiments.md#cup-motion) · [Errors for all ten proposals](docs/data/cup.csv)

### Simulation benchmarks

![Forward step time on an RTX 5090 for native MJX and SD-MJX with contacts from distance enabled and disabled, varying object and face counts.](docs/figures/runtime.png)

| Experiment | Result |
| --- | --- |
| [Forward dynamics](docs/experiments.md#forward-dynamics) | Median relative RMS position difference of **0.802%** across 20 scenes. |
| [Gradient timing](docs/experiments.md#gradient-timing) | **47.20%** more time for a forward and backward pass than for a forward pass alone, with CFD off. |
| [Parameter identification](docs/experiments.md#parameter-identification) | **5.22 s** for friction and **5.29 s** for mass. Both relative errors were below 10⁻⁸. |

[Runtime data](docs/data/runtime.csv) · [All 20 scenes](docs/data/forward.csv) · [Figures, data and videos](https://github.com/wangfuquan0905/SD-MJX/releases/latest/download/SD-MJX-results.zip)

## Compatibility

- SD-MJX dynamics require the MJX JAX backend, elliptic friction and Newton.
  The step supports Euler and implicitfast. MuJoCo and `mujoco-mjx` are
  pinned to 3.9.0, with JAX 0.10.x.
- Frictional contacts support dimensions 3, 4 and 6. Native stepping and
  `sdmjx.from_mujoco` handle purely frictionless scenes. Mixed layouts are
  unsupported.
- Native stepping requires MJX-compatible models. Set `data.ctrl` directly or
  register `mjcb_control`. Custom passive force, contact filter, sensor and
  actuator callbacks remain unsupported. Use MJX for JAX transformations.
- Use reverse mode for dynamics gradients. Hull edits require fixed convex
  topology. Contacts from distance (CFD) affect the backward pass only.
  See [gradient limits](docs/api.md#geometry-and-gradients).
- Contact trajectories can differ across solvers. The
  [experiment guide](docs/experiments.md) explains which experiments also
  require the research driver, scene assets and observed trajectories.

## Development

```bash
python -m pip install -e ".[dev]"
python -m pytest -q
ruff check src tests examples
ruff format --check src tests examples
python -m build
```

[Apache License 2.0](LICENSE) · [Attribution](NOTICE)
