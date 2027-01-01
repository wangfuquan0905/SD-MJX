"""MJX-seeded, at-most-ten-step unit-sphere soft separating-axis normal.

Minimize h_A(n) + h_B(-n), |n|=1, where h is the vertex log-sum-exp
support. Its negative is the smooth signed projection gap: minimization
maximizes separation for disjoint bodies and minimizes overlap otherwise.
The normal points from A to B. AD follows the actual Newton updates. Native seed/feature switches remain discrete.
Infinite planes retain their only finite-support direction in the adapter.
"""

import jax
import jax.numpy as jnp

NORMAL_MAX_ITERATIONS = 10
NORMAL_GRADIENT_TOLERANCE = 1e-6
NORMAL_SUPPORT_TEMPERATURE = 5e-4


def _unit(vector):
    return vector / jnp.sqrt(jnp.dot(vector, vector) + 1e-30)


def _support(vertices, direction, valid):
    tau = NORMAL_SUPPORT_TEMPERATURE
    scores = jnp.where(valid, vertices @ direction / tau, -jnp.inf)
    weights = jax.nn.softmax(scores)
    mean = weights @ vertices
    centered = vertices - mean
    hessian = centered.T @ (weights[:, None] * centered) / tau
    return tau * jax.nn.logsumexp(scores), mean, hessian


def objective(normal, vertices_a, vertices_b, valid_a=None, valid_b=None):
    if valid_a is None:
        valid_a = jnp.ones(len(vertices_a), dtype=bool)
    if valid_b is None:
        valid_b = jnp.ones(len(vertices_b), dtype=bool)
    return _support(vertices_a, normal, valid_a)[0] + _support(vertices_b, -normal, valid_b)[0]


@jax.jit
def solve_normal_result(vertices_a, vertices_b, initial, length, valid_a=None, valid_b=None):
    """At most ten tangent-Newton rounds, with branch-local finite-program AD.

    All coordinates and the MJX seed share one frame. Recentering removes
    common translations before support evaluation. Stop when the dimensionless
    tangent-gradient norm is <=1e-6, or when line search cannot improve energy.
    Stalling and hitting the budget are not convergence. A bounded masked loop
    preserves reverse AD; stopped lanes retain n and perform no further updates.
    No center c or field-gradient normal enters here.
    """
    if valid_a is None:
        valid_a = jnp.ones(len(vertices_a), dtype=bool)
    if valid_b is None:
        valid_b = jnp.ones(len(vertices_b), dtype=bool)
    valid_a, valid_b = valid_a > 0, valid_b > 0
    ca = jnp.sum(jnp.where(valid_a[:, None], vertices_a, 0.0), axis=0) / valid_a.sum()
    cb = jnp.sum(jnp.where(valid_b[:, None], vertices_b, 0.0), axis=0) / valid_b.sum()
    origin = 0.5 * (ca + cb)
    a, b = vertices_a - origin, vertices_b - origin
    eye = jnp.eye(3, dtype=a.dtype)
    length = jnp.maximum(length, 1e-4)
    scales = 0.5 ** jnp.arange(14, dtype=a.dtype)
    initial = _unit(initial)

    def terms(n):
        ha, pa, hessa = _support(a, n, valid_a)
        hb, pb, hessb = _support(b, -n, valid_b)
        gradient = pa - pb
        projector = eye - jnp.outer(n, n)
        residual = jnp.linalg.norm(projector @ gradient) / length
        return ha + hb, gradient, projector, hessa + hessb, residual

    def advance(carry):
        n, _, count, _ = carry
        value, gradient, projector, hessian, residual = terms(n)

        def update(_):
            candidate, improved = newton(n, value, gradient, projector, hessian)
            return candidate, ~improved, count + 1, ~improved

        return jax.lax.cond(
            residual <= NORMAL_GRADIENT_TOLERANCE,
            lambda _: (n, jnp.array(True), count, jnp.array(False)),
            update,
            None,
        )

    def newton(n, value, gradient, projector, hessian):
        radial = n @ gradient
        floor = 1e-4 * length
        # Positive tangent curvature, including the sphere's radial term.
        correction = 0.5 * (-radial + jnp.sqrt(radial * radial + floor * floor))
        matrix = (
            projector @ hessian @ projector
            + (floor + correction) * projector
            + length * jnp.outer(n, n)
        )
        step = jnp.linalg.solve(matrix, projector @ gradient)
        step *= 0.5 / jnp.sqrt(0.25 + step @ step)
        candidates = jax.vmap(_unit)(n - scales[:, None] * step)
        values = jax.vmap(lambda q: objective(q, a, b, valid_a, valid_b))(candidates)
        index = jnp.argmin(values)
        # Keep the exact old n when no trial strictly lowers the objective.
        improved = jnp.isfinite(values[index]) & (values[index] < value)
        return jnp.where(improved, candidates[index], n), improved

    def iteration(_, carry):
        return jax.lax.cond(carry[1], lambda x: x, advance, carry)

    n, _, count, stalled = jax.lax.fori_loop(
        0,
        NORMAL_MAX_ITERATIONS,
        iteration,
        (initial, jnp.array(False), jnp.array(0), jnp.array(False)),
    )
    residual = terms(n)[-1]
    converged = jnp.isfinite(residual) & (residual <= NORMAL_GRADIENT_TOLERANCE)
    return {
        "normal": n,
        "iterations": count,
        "residual": residual,
        "converged": converged,
        "stalled": stalled & ~converged,
        "reached_limit": (count == NORMAL_MAX_ITERATIONS) & ~converged & ~stalled,
    }


@jax.jit
def solve_normal(vertices_a, vertices_b, initial, length, valid_a=None, valid_b=None):
    return solve_normal_result(vertices_a, vertices_b, initial, length, valid_a, valid_b)["normal"]
