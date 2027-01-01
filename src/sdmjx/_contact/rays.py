"""Four contact points along the principal directions of the local gap."""

import jax
import jax.numpy as jnp

from .._mjx import math

GAP_TEMP = 1e-5
SMOOTHING = 1e-3
OUTSIDE_WEIGHT = 1e4
GAP_WEIGHT = 2048.0


def distances(point, fields):
    def distance(field):
        heights = field.heights(point)
        if heights.shape[0] == 1:
            return heights[0]
        return GAP_TEMP * jax.nn.logsumexp(heights / GAP_TEMP)

    return jnp.stack([distance(f) for f in fields])


def _gap_hessian(point, fields):
    """Sum the log-sum-exp Hessians using the centered covariance of each field."""

    def hessian(field):
        normals = field.normals
        if normals.shape[0] == 1:
            return jnp.zeros((3, 3), dtype=point.dtype)
        weights = jax.nn.softmax(field.heights(point) / GAP_TEMP)
        # Center before forming products to retain curvature on nearly flat patches.
        centered = normals - weights @ normals
        return centered.T @ (weights[:, None] * centered) / GAP_TEMP

    return sum(hessian(field) for field in fields)


def _directions(center, fields, normal, length):
    basis = math.make_frame(normal)[1:].T
    hessian = _gap_hessian(center, fields)
    curvature = length * (basis.T @ hessian @ basis)
    curvature = 0.5 * (curvature + curvature.T)
    # Avoid evaluating an eigenvector derivative at a repeated eigenvalue.
    flat = jnp.max(jnp.abs(curvature)) <= 2.5e-11
    sentinel = jnp.diag(jnp.array([0.0, 1.0], dtype=center.dtype))
    values = jnp.linalg.eigvalsh(jax.lax.stop_gradient(jnp.where(flat, sentinel, curvature)))
    fallback = flat | (values[1] - values[0] <= 1e-10 + 1e-6 * jnp.max(jnp.abs(values)))
    _, axes = jnp.linalg.eigh(jnp.where(fallback, sentinel, curvature))
    axis = axes[:, 0]
    axis = jnp.where(axis[jnp.argmax(jnp.abs(axis))] < 0, -axis, axis)
    u = basis @ axis
    v = jnp.cross(normal, u)
    return jnp.stack([u, v, -u, -v])


def _minimize(derivative, zero):
    """Bisection on [0, 2]. Both the slope and the interval must be small."""
    cap = zero + 2.0
    lower = derivative(zero) >= 0
    upper = derivative(cap) <= 0

    def pending(state):
        lo, hi, _, slope, i, active = state
        return active & (i < 60) & ((hi - lo > 1e-9) | (jnp.abs(slope) > 1e-8))

    def update(state):
        lo, hi, _, _, i, _ = state
        mid = lo + 0.5 * (hi - lo)
        slope = derivative(mid)
        active = (mid > lo) & (mid < hi) & jnp.isfinite(slope)
        return (
            jnp.where(slope >= 0, lo, mid),
            jnp.where(slope >= 0, mid, hi),
            mid,
            slope,
            i + 1,
            active,
        )

    state = (zero, cap, jnp.where(lower, zero, cap), zero, 0, ~(lower | upper))
    return jax.lax.while_loop(pending, update, state)[2]


@jax.jit
def solve_rays(center, fields, normal, length):
    directions = _directions(center, fields, normal, length)
    reference = distances(center, fields)

    def one(direction):
        def energy(u):
            values = distances(center + length * u * direction, fields)
            positive = SMOOTHING * jax.nn.softplus(values / (length * SMOOTHING))
            loss = (values - reference).sum() / length
            depth = SMOOTHING * jax.nn.softplus(loss / SMOOTHING)
            return -u + 0.5 * (OUTSIDE_WEIGHT * (positive @ positive) + GAP_WEIGHT * depth**2)

        slope = jax.grad(energy)
        zero = jnp.zeros((), dtype=center.dtype)
        seed = jax.lax.stop_gradient(_minimize(slope, zero))

        def optimality(u):
            return jnp.where(slope(zero) >= 0, u, jnp.where(slope(zero + 2) <= 0, u - 2, slope(u)))

        u = jax.lax.custom_root(
            optimality, seed, lambda _, x: x, lambda linear, rhs: rhs / linear(jnp.ones_like(rhs))
        )
        point = center + length * u * direction
        return distances(point, fields).sum(), point

    return jax.vmap(one)(directions)
