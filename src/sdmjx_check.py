"""Check SD-MJX contact gradients or test your MuJoCo XML model."""

import argparse
import math
from importlib.metadata import version
from pathlib import Path


def check(path: Path, *, step: bool):
    if not path.is_file():
        raise FileNotFoundError(f"Model file does not exist: {path}")

    import jax
    import mujoco
    import numpy as np
    from mujoco import mjx

    import sdmjx

    host = mujoco.MjModel.from_xml_path(str(path))
    integrator = mujoco.mjtIntegrator(host.opt.integrator)
    print(
        f"{path.name} | nq={host.nq} nv={host.nv} nu={host.nu} | "
        f"{host.opt.timestep * 1000:g} ms | {integrator.name.removeprefix('mjINT_')}"
    )
    if integrator not in (
        mujoco.mjtIntegrator.mjINT_EULER,
        mujoco.mjtIntegrator.mjINT_IMPLICITFAST,
    ):
        raise ValueError(
            'SD-MJX step supports integrator="Euler" or "implicitfast". '
            "Choose one in a copy of your model if appropriate for your simulation."
        )
    change_options = (
        host.opt.cone != mujoco.mjtCone.mjCONE_ELLIPTIC
        or host.opt.solver != mujoco.mjtSolver.mjSOL_NEWTON
    )
    frictionless = np.any(host.geom_condim == 1) or np.any(host.pair_dim == 1)

    with jax.enable_x64(True):
        print(
            f"SD-MJX | MuJoCo {mujoco.__version__} | "
            f"JAX {jax.__version__} | {jax.devices()[0].device_kind} | float64",
            flush=True,
        )
        if change_options or frictionless:
            print("Setup  model, state = sdmjx.from_mujoco(native)")
            if change_options:
                print("NOTE  This selects elliptic friction and Newton on the device copy only.")
            if frictionless:
                print("NOTE  Found condim=1. Checking the MJX 3.9 contact layout.")
            model, initial = sdmjx.from_mujoco(host)
        else:
            print("Setup  mjx.put_model and mjx.make_data")
            model = mjx.put_model(host, impl="jax")
            initial = mjx.make_data(model)
        if not step:
            jax.eval_shape(sdmjx.step, model, initial)
            print("PASS  Conversion and step tracing. Use --step to execute one step.")
            return

        result = jax.jit(sdmjx.step)(model, initial)
        for field in ("qpos", "qvel", "qacc", "act", "qfrc_constraint"):
            if not np.isfinite(getattr(result, field)).all():
                raise ValueError(f"Non-finite {field} after one step. Check the initial state.")
        if not math.isclose(float(result.time - initial.time), host.opt.timestep):
            raise ValueError("The elapsed time differs from the model timestep.")
        print(f"PASS  One finite step at t = {float(result.time):g} s")


def main():
    parser = argparse.ArgumentParser(
        prog="sdmjx-check",
        description=__doc__,
        epilog="Set JAX_PLATFORMS=cpu to check a CPU installation.",
    )
    parser.add_argument("--version", action="version", version="SD-MJX", help=argparse.SUPPRESS)
    parser.add_argument(
        "model",
        type=Path,
        nargs="?",
        help="Path to an MJCF file. Omit it to test contact and a reverse-mode gradient.",
    )
    parser.add_argument(
        "--step", action="store_true", help="Compile and execute one step from reset"
    )
    args = parser.parse_args()
    if args.step and args.model is None:
        parser.error("--step requires the path to a MuJoCo XML model.")
    try:
        for package in ("mujoco", "mujoco-mjx"):
            if version(package) != "3.9.0":
                parser.exit(
                    1,
                    f"Found {package} {version(package)}. Install both MuJoCo packages at 3.9.0.\n",
                )
        if args.model is None:
            from sdmjx.__main__ import main as self_check

            self_check()
        else:
            check(args.model, step=args.step)
    except ImportError as exc:
        parser.exit(
            1,
            f"Dependency error: {exc}\nRun python -m pip check in the installation environment.\n",
        )
    except (OSError, ValueError, TypeError, RuntimeError) as exc:
        parser.exit(1, f"SD-MJX check failed: {exc}\n")


if __name__ == "__main__":
    main()
