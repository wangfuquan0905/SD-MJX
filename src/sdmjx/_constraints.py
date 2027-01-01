"""Normalize overlapping manifold points within each geom pair."""

import jax.numpy as jnp
import numpy as np


def normalize(data, include_separated=False):
    impl = data._impl
    c = impl.contact
    if not impl.efc_J.size or not c.dist.size:
        return data
    valid = jnp.isfinite(c.dist) & jnp.isfinite(c.pos).all(axis=-1)
    active = valid & ((c.dist < c.includemargin) | include_separated)
    same_pair = (c.geom[:, None] == c.geom[None, :]).all(axis=-1)
    squared = ((c.pos[:, None] - c.pos[None, :]) ** 2).sum(axis=-1)
    scale = 0.01**2 + jnp.finfo(squared.dtype).eps
    duplicates = jnp.exp(-squared / scale) * same_pair
    weights = active / ((duplicates * active[None, :]).sum(axis=1) + 0.001)
    diagonal = impl.efc_D
    for dim in (1, 3, 4, 6):
        keep = np.flatnonzero((c.dim == dim) & (c.efc_address >= 0))
        if keep.size:
            rows = c.efc_address[keep, None] + np.arange(dim)
            diagonal = diagonal.at[rows].set(diagonal[rows] * weights[keep, None])
    return data.tree_replace({"_impl.efc_D": diagonal})
