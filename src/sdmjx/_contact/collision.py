# Grouping and culling adapted from MuJoCo MJX, Copyright 2023 DeepMind Technologies Limited.
# Modified to construct four SD-MJX contact points for polyhedral pairs.
"""Local convex contact, with MJX materials, pair filtering and contact layout."""

from collections import defaultdict
from typing import NamedTuple

import jax
import jax.numpy as jnp
from mujoco.mjx import GeomType as G

from .._mjx import GeomInfo, driver, math, mesh
from .center import Field, solve_center
from .normal import solve_normal
from .rays import solve_rays


class Hull(NamedTuple):
    position: jax.Array
    rotation: jax.Array
    vertices: jax.Array
    field: Field


def _hulls(model, data, ids, kind, asset):
    info = GeomInfo(data.geom_xpos[ids], data.geom_xmat[ids], model.geom_size[ids])
    if kind == G.BOX:
        box = mesh.box(info)
        normals = jnp.broadcast_to(box.face_normal, (len(ids), *box.face_normal.shape))
        faces, vertices = box.face, box.vert
    else:
        hull = model._impl.mesh_convex[asset]
        normals, faces, vertices = (
            jnp.broadcast_to(x, (len(ids), *x.shape))
            for x in (hull.face_normal, hull.face, hull.vert)
        )
    offsets = jnp.sum(normals * faces.mean(axis=2), axis=-1)
    return Hull(info.pos, info.mat, vertices, Field(normals, offsets))


def _moments(vertices, active=None, *, vertex_count=None):
    """Return the hull centroid and RMS radius, excluding batch padding.

    For a rebuilt finite hull, vertex_count is the original, unpadded count.
    Interior vertices lie at the active centroid for this calculation. They
    contribute zero squared distance but still count in the average. Plane
    contacts use just the active vertices, so they omit vertex_count.
    """
    if active is None:
        mean = vertices.mean(axis=0)
        return mean, jnp.sqrt(jnp.mean(jnp.sum((vertices - mean) ** 2, axis=1)))

    weights = active.astype(vertices.dtype)
    count = weights.sum()
    mean = (vertices * weights[:, None]).sum(axis=0) / count
    squared = jnp.sum((vertices - mean) ** 2, axis=1)
    denominator = count if vertex_count is None else vertex_count
    return mean, jnp.sqrt((squared * weights).sum() / denominator)


def _contact_length(radius_a, radius_b):
    return jnp.maximum(0.5 * (radius_a + radius_b), 1e-4)


def _centroid(fallback, reference, dist, pos):
    """Give each distinct native contact position one vote, within one nanometer."""
    valid = (dist <= 0) & jnp.isfinite(dist) & jnp.all(jnp.isfinite(pos), axis=1)
    nearby = jnp.sum((pos[:, None] - pos[None, :]) ** 2, axis=-1) <= 1e-18

    def select(i, kept):
        return kept.at[i].set(valid[i] & ~jnp.any(kept & nearby[i]))

    keep = jax.lax.fori_loop(0, len(dist), select, jnp.zeros_like(valid))
    world = jnp.where(keep[:, None], pos, 0.0).sum(axis=0) / jnp.maximum(keep.sum(), 1)
    return jnp.where(keep.any(), (world - reference.position) @ reference.rotation, fallback)


def _finish(center, fields, normal, length, reference, sign=1):
    gaps, points = solve_rays(center, fields, normal, length)
    frame = math.make_frame(sign * (reference.rotation @ normal))
    return (
        gaps,
        reference.position + points @ reference.rotation.T,
        jnp.broadcast_to(frame, (4, 3, 3)),
    )


def _box_plane(position, rotation, hull):
    """Select four support witnesses within 1 mm of the lowest box vertex."""
    plane_normal = rotation[:, 2]
    vertices = hull.position + hull.vertices @ hull.rotation.T
    heights = vertices @ plane_normal
    minimum = jnp.min(heights)
    mask = heights <= minimum + jnp.asarray(1.0e-3, vertices.dtype)
    score = jnp.where(mask, 0.0, -1.0e12)
    index_a = jnp.argmax(score)
    point_a = vertices[index_a]
    index_b = jnp.argmax(jnp.sum((vertices - point_a) ** 2, axis=1) + score)
    point_b = vertices[index_b]
    axis_ab = jnp.cross(plane_normal, point_a - point_b)
    index_c = jnp.argmax(jnp.abs((point_a - vertices) @ axis_ab) + score)
    point_c = vertices[index_c]
    axis_ac = jnp.cross(plane_normal, point_a - point_c)
    axis_bc = jnp.cross(plane_normal, point_b - point_c)
    index_d = jnp.argmax(
        jnp.abs((point_b - vertices) @ axis_bc) + jnp.abs((point_a - vertices) @ axis_ac) + score
    )
    # Canonicalize a repeated triangular witness before duplicate weighting.
    repeated = (index_d == index_a) | (index_d == index_b) | (index_d == index_c)
    indices = jnp.stack([index_a, index_b, index_c, jnp.where(repeated, index_a, index_d)])
    surface = vertices[indices]
    gaps = (surface - position) @ plane_normal
    points = surface - 0.5 * gaps[:, None] * plane_normal
    return gaps, points, jnp.broadcast_to(math.make_frame(plane_normal), (4, 3, 3))


def _plane(position, rotation, hull, dist, pos, *, active=None):
    """Close the half-space with a virtual cube only for the center solve."""
    world = rotation[:, 2]
    n = world @ hull.rotation
    offset = world @ (position - hull.position)
    mean, radius = _moments(hull.vertices) if active is None else _moments(hull.vertices, active)
    length = jnp.maximum(radius, 1e-4)
    height = n @ mean - offset
    seed = _centroid(mean - 0.5 * height * n, hull, dist, pos)
    tangent = math.make_frame(world)[1] @ hull.rotation
    u = math.normalize(tangent - (tangent @ n) * n)
    v = jnp.cross(n, u)
    q = mean - height * n
    cube = Field(
        jnp.stack([n, -n, u, -u, v, -v]),
        jnp.stack(
            [
                offset,
                2 * length - offset,
                u @ q + length,
                -u @ q + length,
                v @ q + length,
                -v @ q + length,
            ]
        ),
    )
    center = solve_center(seed, (cube, hull.field), n, length)
    plane = Field(n[None], offset[None])
    return _finish(center, (plane, hull.field), n, length, hull)


def _convex(a, b, dist, pos, axis, *, box_pair):
    """Work in the larger hull's local frame, then restore the upstream sign."""
    swap = len(a.vertices) > len(b.vertices)
    if swap:
        a, b = b, a
    sign = -1 if swap else 1
    rotation = b.rotation.T @ a.rotation
    translation = b.rotation.T @ (a.position - b.position)
    vertices = a.vertices @ rotation.T + translation
    normals = a.field.normals @ rotation.T
    fields = (Field(normals, a.field.offsets + normals @ translation), b.field)
    ca, ra = _moments(vertices)
    cb, rb = _moments(b.vertices)
    length = _contact_length(ra, rb)
    valid = jnp.isfinite(dist) & jnp.isfinite(axis).all(axis=1) & ((axis**2).sum(axis=1) > 1e-20)
    deepest = jnp.argmin(jnp.where(valid, dist, jnp.inf))
    fallback = jnp.where(
        jnp.sum((cb - ca) ** 2) > 1e-20, cb - ca, jnp.array([0.0, 0.0, 1.0], ca.dtype)
    )
    direction = jnp.where(valid.any(), sign * axis[deepest] @ b.rotation, fallback)
    normal = solve_normal(vertices, b.vertices, math.normalize(direction), length)
    midpoint = 0.5 * (ca + cb)
    seed = midpoint if box_pair else _centroid(midpoint, b, dist, pos)
    center = solve_center(seed, fields, normal, length)
    return _finish(center, fields, normal, length, b, sign)


def _collide(model, data, key, pairs):
    native = driver._COLLISION_FUNC[key.types]
    first, second = key.types
    if first not in (G.PLANE, G.BOX, G.MESH) or second not in (G.BOX, G.MESH):
        return native(model, data, key, pairs)
    if native.ncon != 4:
        raise ValueError("Expected four native contacts per convex pair.")
    i, j = pairs.T
    b = _hulls(model, data, j, second, key.data_ids[1])
    if key.types == (G.PLANE, G.BOX):
        result = jax.vmap(_box_plane)(data.geom_xpos[i], data.geom_xmat[i], b)
        return _flatten(result)
    dist, pos, frame = jax.checkpoint(lambda m, d, g: native(m, d, key, g))(model, data, pairs)
    dist, pos = dist.reshape((-1, 4)), pos.reshape((-1, 4, 3))
    if first == G.PLANE:
        result = jax.vmap(_plane)(data.geom_xpos[i], data.geom_xmat[i], b, dist, pos)
    else:
        a = _hulls(model, data, i, first, key.data_ids[0])
        axis = frame[:, 0, :].reshape((-1, 4, 3))

        def solve(*args):
            return _convex(*args, box_pair=first == second == G.BOX)

        result = jax.vmap(solve)(a, b, dist, pos, axis)
    return _flatten(result)


def _flatten(result):
    return jax.tree.map(lambda x: x.reshape((-1, *x.shape[2:])), result)


def _take(tree, indices):
    return jax.tree.map(lambda x: x[indices], tree)


def _concat(items):
    return jax.tree.map(lambda *xs: jnp.concatenate(xs), *items)


def collision(model, data):
    """Use MJX pair and row ordering without editing the shared collision registry."""
    if not data._impl.ncon:
        return data
    pair_limit = driver._numeric(model, "max_geom_pairs")
    point_limit = driver._numeric(model, "max_contact_points")
    groups = defaultdict(list)
    for key, contact in driver._contact_groups(model, data).items():
        if 0 <= pair_limit < len(contact.geom) and not set(key.types) & driver._GEOM_NO_BROADPHASE:
            a, b = data.geom_xpos[contact.geom.T]
            ra, rb = model.geom_rbound[contact.geom.T]
            gaps = jnp.linalg.norm(b - a, axis=1) - (ra + rb)
            contact = _take(contact, jax.lax.top_k(-gaps, pair_limit)[1])
        if not len(contact.geom):
            continue
        dist, pos, frame = _collide(model, data, key, contact.geom)
        slots = driver._COLLISION_FUNC[key.types].ncon
        if slots > 1:
            contact = jax.tree.map(lambda x, n=slots: jnp.repeat(x, n, axis=0), contact)
        groups[key.condim].append(contact.replace(dist=dist, pos=pos, frame=frame))

    contacts = []
    for dim in sorted(groups):
        group = _concat(groups[dim])
        if 0 <= point_limit < len(group.dist):
            group = _take(group, jax.lax.top_k(-group.dist, point_limit)[1])
        contacts.append(group)
    return data.tree_replace({"_impl.contact": _concat(contacts)})
