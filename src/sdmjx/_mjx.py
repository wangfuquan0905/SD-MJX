"""Private MJX imports for the pinned MuJoCo release. Never modify upstream dispatch."""

from mujoco.mjx._src import collision_driver as driver
from mujoco.mjx._src import (
    constraint,
    math,
    mesh,
    sensor,
    smooth,
    solver,
    support,
)
from mujoco.mjx._src.collision_types import GeomInfo

__all__ = [
    "GeomInfo",
    "constraint",
    "driver",
    "math",
    "mesh",
    "sensor",
    "smooth",
    "solver",
    "support",
]


def scalar_layout(model):
    """Use MJX's non-cone code only when the system has no friction cones.

    MJX 3.9 rejects elliptic allocation for frictionless contact and creates
    invalid empty indices for joint-only constraints. Both layouts have
    identical rows in the absence of any frictional contacts.
    """
    from mujoco import mjx

    return model.tree_replace({"opt.cone": mjx.ConeType.PYRAMIDAL})
