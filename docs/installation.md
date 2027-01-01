# Installation

[Home](../README.md) · [MJX migration](migration.md) · [API](api.md)

Start with a fresh Python 3.11 or 3.12 environment on Linux. Use one of
the options below. All install commands run in the active environment.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
```

For Conda, use `conda create -n sdmjx python=3.11 pip -y` followed by
`conda activate sdmjx` instead of creating a venv.

## Install from source

For a private repository, authenticate GitHub CLI with an account that has
read access. If you already have the checkout, start with the install command
inside its root.

```bash
gh repo clone wangfuquan0905/SD-MJX
cd SD-MJX
python -m pip install .
```

With SSH access, you can install directly from GitHub.

```bash
python -m pip install "git+ssh://git@github.com/wangfuquan0905/SD-MJX.git"
```

## Install from a download

The [SD-MJX archive](https://github.com/wangfuquan0905/SD-MJX/releases/latest/download/SD-MJX.zip)
contains the source, examples and a prebuilt wheel. In an empty directory,
use GitHub CLI with an account that has access to the repository.

```bash
gh release download --repo wangfuquan0905/SD-MJX --pattern SD-MJX.zip --pattern SHA256SUMS
sha256sum --check --ignore-missing SHA256SUMS
python -m pip install ./SD-MJX.zip
```

To use the prebuilt wheel, extract the archive and install the wheel directly.

```bash
python -m zipfile -e SD-MJX.zip .
python -m pip install ./SD-MJX/dist/*.whl
```

## NVIDIA GPU

For a source checkout on Linux, choose one extra to match your driver and
JAX environment. Use a separate environment for each CUDA version.

```bash
python -m pip install ".[cuda13]"
JAX_PLATFORMS=cuda sdmjx-check
```

The `cuda12` extra is also available. Local GPU validation used CUDA 13
and an RTX 5090. For a CPU-only check, run `JAX_PLATFORMS=cpu sdmjx-check`.

## Verify the installation

```bash
python -m pip check
sdmjx-check
```

Expect a vertical speed near 0.01187 m/s, a height derivative near
−13.174 1/s and a final PASS line. The same contact test is available with
`python -m sdmjx`. Use `python -m sdmjx_check --help` if the executable
directory is missing from your shell's PATH.

If you use MuJoCo directly, run `python examples/native_step.py` in the
source checkout. It should print a time of 0.500 s after 100 SD-MJX steps
and 0.505 s after one more step in MuJoCo. Run
`python examples/control_callback.py` to verify 100 control calls in 0.500 s
of simulated time. The standard installation
includes the required MJX and JAX dependencies.

## Check a local MJCF model

```bash
sdmjx-check path/to/scene.xml
sdmjx-check path/to/scene.xml --step
```

The first command loads the model, reports its setup path and traces one
step with `jax.eval_shape`. Compatible models use `mjx.put_model` and
`mjx.make_data`. When a solver setting needs conversion or the XML declares
frictionless contacts, the check explicitly reports use of `sdmjx.from_mujoco`.
Relative includes and assets resolve from the XML file.
The second command uses JIT and checks finite positions, velocities,
accelerations, activations and constraint forces, plus the elapsed time.
Both use 64-bit precision and leave the XML unchanged. Exit code 0 means
the requested check passed. Check longer trajectories and derivatives
separately for your model.

## Troubleshooting

| Symptom | Action |
| --- | --- |
| GitHub says the repository is unavailable | Run `gh auth status` and confirm that the active account can read the private repository. |
| The wrong package loads | Check `python -m pip show sd-mjx` and `python -c "import sdmjx; print(sdmjx.__file__)"` in the activated environment. |
| Import fails inside MJX | Run `python -m pip check`. MuJoCo and mujoco-mjx must both be 3.9.0 because this version uses internal MJX stages. |
| MJX prints `Failed to import warp` or `Failed to import mujoco_warp` | These optional backends are unnecessary for the JAX path. Check for the final PASS line. |
| A NumPy type conversion warning appears in MJX `scan.py` | We observed this on Python 3.12 with NumPy 2.6.0. The tests passed. Keep the warning visible when evaluating future dependency versions. |
| GPU initialization fails | Run the CPU check first, then verify the selected CUDA extra and the devices shown by `python -c "import jax; print(jax.devices())"`. |
| Model conversion succeeds, but the step fails | Check the integrator, constraint layout and MJX backend requirements in the [API reference](api.md). |

## Tested combinations

Each CPU row uses a separate Linux environment. The two MuJoCo packages are
3.9.0 throughout. CUDA 12, other operating systems and other MuJoCo versions
are outside this test matrix.

| Platform | Python | JAX and jaxlib | NumPy |
| --- | --- | --- | --- |
| CPU | 3.11 | 0.10.0 | 2.0.0 |
| CPU | 3.11 | 0.10.2 | 2.4.6 |
| CPU | 3.12 | 0.10.2 | 2.6.0 |
| RTX 5090 with CUDA 13 | 3.11 | 0.10.2 | 2.4.6 |
