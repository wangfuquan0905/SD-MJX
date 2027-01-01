"""Optional contacts-from-distance gradients for the physical elliptic step."""

import math
from dataclasses import dataclass

import jax
import jax.numpy as jnp
import mujoco
import numpy as np

from ._mjx import constraint, support


@jax.tree_util.register_static
@dataclass(frozen=True)
class CFD:
    """Static surrogate settings. Widths are in meters and pairs are geom IDs.

    The default continues the physical impedance at zero gap. With boundary
    matching disabled the positive side uses a separate 0.01 impedance tail.
    Both options preserve the physical state in the forward pass.
    """

    reference_width: float = 0.001
    impedance_width: float = 0.01
    boundary_match: bool = True
    pairs: tuple[tuple[int, int], ...] | None = None

    def __post_init__(self):
        for width in (self.reference_width, self.impedance_width):
            if not math.isfinite(width) or width <= 0:
                raise ValueError("CFD widths must be finite and positive, in meters.")
        if self.pairs is not None:
            object.__setattr__(self, "pairs", tuple(tuple(sorted(pair)) for pair in self.pairs))
            for pair in self.pairs:
                if (
                    len(pair) != 2
                    or not all(isinstance(x, (int, np.integer)) for x in pair)
                    or pair[0] < 0
                    or pair[0] == pair[1]
                ):
                    raise ValueError(
                        "Each CFD pair must contain two distinct, nonnegative geom IDs."
                    )


def _rows(model, data, item, dim, config):
    """Build ungated rows for one contact. Other constraints retain their native rows."""
    gap = item.dist - item.includemargin
    a, b = jnp.asarray(model.geom_bodyid)[item.geom]
    pa, ra = support.jac(model, data, item.pos, a)
    pb, rb = support.jac(model, data, item.pos, b)
    jac = (item.frame @ (pb - pa).T)[:dim]
    if dim > 3:
        jac = jnp.concatenate([jac, (item.frame @ (rb - ra).T)[: dim - 3]])

    weight = model.body_invweight0[a, 0] + model.body_invweight0[b, 0]
    tangent = weight / model.opt.impratio
    inv = jnp.concatenate(
        [
            jnp.stack([weight, tangent])[:dim],
            tangent * (item.friction[0] / item.friction[1 : dim - 1]) ** 2,
        ]
    )
    friction_ref = jnp.where(item.solreffriction.any(), item.solreffriction, item.solref)
    refs = jnp.tile(friction_ref, (dim, 1)).at[0].set(item.solref)
    stiffness, damping, impedance = jax.vmap(
        lambda ref: constraint._kbi(model, ref, item.solimp, gap)
    )(refs)
    width = config.reference_width
    reference = -width * jax.nn.softplus(-gap / width)
    x = jnp.maximum(gap, 0.0) / config.impedance_width
    if config.boundary_match:
        boundary = constraint._kbi(model, item.solref, item.solimp, jnp.zeros_like(gap))[2]
        tail = boundary / (1 + x**2)
    else:
        tail = 0.01 / (1 + x) ** 2
        reference = jnp.where(gap > 0, reference, gap)
    impedance = jnp.where(gap > 0, tail, impedance)
    safe = jnp.maximum(impedance, jnp.finfo(gap.dtype).tiny)
    diagonal = 1.0 / jnp.maximum(inv * (1 - impedance) / safe, mujoco.mjMINVAL)
    position = jnp.zeros_like(impedance).at[0].set(reference)
    aref = -damping * (jac @ data.qvel) - stiffness * impedance * position
    return jac, diagonal, aref


def surrogate(model, data, config):
    impl = data._impl
    c = impl.contact
    selected = jnp.ones_like(c.dist, dtype=bool)
    if config.pairs is not None:
        selected = jnp.zeros_like(selected)
        for a, b in config.pairs:
            if b >= model.ngeom:
                raise ValueError(f"CFD geom ID {b} is outside this model.")
            selected |= (c.geom == a).any(axis=1) & (c.geom == b).any(axis=1)
    jac, diagonal, aref = impl.efc_J, impl.efc_D, impl.efc_aref
    for dim in (1, 3, 4, 6):
        indices = np.flatnonzero((c.dim == dim) & (c.efc_address >= 0))
        if not indices.size:
            continue
        rows = c.efc_address[indices, None] + np.arange(dim)
        subset = jax.tree.map(lambda x, ids=indices: x[ids], c)
        j, d, r = jax.vmap(lambda item, dimension=dim: _rows(model, data, item, dimension, config))(
            subset
        )
        use = selected[indices, None]
        jac = jac.at[rows].set(jnp.where(use[..., None], j, jac[rows]))
        diagonal = diagonal.at[rows].set(jnp.where(use, d, diagonal[rows]))
        aref = aref.at[rows].set(jnp.where(use, r, aref[rows]))
    return data.tree_replace(
        {"_impl.efc_J": jac, "_impl.efc_D": diagonal, "_impl.efc_aref": aref}
    ), selected


@jax.custom_jvp
def physical_value(physical, surrogate):
    return physical


@physical_value.defjvp
def _surrogate_tangent(values, tangents):
    return values[0], tangents[1]
