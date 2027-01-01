# Changelog

## SD-MJX

- Use [`sdmjx.step`](docs/api.md) with native MuJoCo models and data for
  in-place simulation, or with MJX models and data for differentiable steps.
- Run multiple native steps with `nstep`, register a
  [control callback](examples/control_callback.py) and use `refresh=False`
  when only kinematics and step outputs are needed.
- Check installation and contact gradients with [`sdmjx-check`](docs/installation.md).
- Explore the [paper experiments](docs/experiments.md), including
  [static scene comparisons](docs/static-results.md), cup fitting,
  simulation timings and parameter identification. The release contains
  the figures, CSV tables and supplementary videos.
