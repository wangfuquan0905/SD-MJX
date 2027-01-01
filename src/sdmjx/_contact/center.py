"""F+T contact center. All lengths are in meters."""

from typing import NamedTuple

import jax
import jax.numpy as jnp

from .jacobi import small_eigh_scalar

FIELD_TEMP = 5e-4
TANGENT_TEMP = 1e-2
JOINT_TEMP = 1e-3


class Field(NamedTuple):
    normals: jax.Array
    offsets: jax.Array

    def heights(self, point):
        return self.normals @ point - self.offsets


def _log_change(logits, delta):
    """Difference of log-sum-exp values without cancellation near convergence."""
    small = jnp.all(jnp.abs(delta) <= 0.5)
    local = jnp.log1p(jax.nn.softmax(logits) @ jnp.expm1(jnp.clip(delta, -0.5, 0.5)))
    direct = jax.nn.logsumexp(logits + delta) - jax.nn.logsumexp(logits)
    return jnp.where(small, local, direct)


def _terms(point, field, normal):
    heights = field.heights(point)
    # Faces parallel to the contact plane have exactly zero tangent weight.
    sine2 = jnp.sum(jnp.cross(field.normals, normal) ** 2, axis=1)
    log_weight = jnp.where(sine2 > 0, jnp.log(jnp.where(sine2 > 0, sine2, 1.0)), -jnp.inf)
    f = heights / FIELD_TEMP
    t = heights / TANGENT_TEMP + log_weight
    return (
        jnp.stack(
            (
                FIELD_TEMP * jax.nn.logsumexp(f),
                TANGENT_TEMP * (jax.nn.logsumexp(t) - jax.nn.logsumexp(log_weight)),
            )
        ),
        f,
        t,
    )


def energy(point, fields, normal):
    values = jnp.stack([_terms(point, field, normal)[0] for field in fields])
    return JOINT_TEMP * jax.nn.logsumexp(values / JOINT_TEMP, axis=0).sum()


def _change(point, displacement, fields, normal):
    values, changes = [], []
    for field in fields:
        value, f, t = _terms(point, field, normal)
        delta = field.normals @ displacement
        values.append(value)
        changes.append(
            jnp.stack(
                (
                    FIELD_TEMP * _log_change(f, delta / FIELD_TEMP),
                    TANGENT_TEMP * _log_change(t, delta / TANGENT_TEMP),
                )
            )
        )
    return (
        JOINT_TEMP
        * jax.vmap(_log_change)(
            jnp.stack(values).T / JOINT_TEMP, jnp.stack(changes).T / JOINT_TEMP
        ).sum()
    )


def _newton(seed, fields, normal, length):
    def objective(point):
        return energy(point, fields, normal)

    def pending(state):
        point, g, count, ok = state
        return ok & (count < 300) & jnp.all(jnp.isfinite(point)) & (jnp.linalg.norm(g) > 1e-6)

    def update(state):
        point, g, count, _ = state
        values, axes = small_eigh_scalar(jax.hessian(objective)(point))
        floor = jnp.maximum(1e-6 / length, 1e-12 * jnp.max(jnp.abs(values)))
        step = -axes @ ((axes.T @ g) / jnp.maximum(jnp.abs(values), floor))
        step *= jnp.minimum(
            1.0, 0.5 * length / jnp.maximum(jnp.linalg.norm(step), jnp.finfo(g.dtype).tiny)
        )

        def search(trial):
            i, _, accepted = trial
            return pending(state) & (i < 50) & ~accepted

        def backtrack(trial):
            i, _, _ = trial
            candidate = point + jnp.exp2(-i.astype(point.dtype)) * step
            delta = candidate - point
            decrease = g @ delta
            change = _change(point, delta, fields, normal)
            ok = (decrease < 0) & jnp.isfinite(change) & (change <= 1e-4 * decrease)
            return i + 1, jnp.where(ok, candidate, point), ok

        _, candidate, accepted = jax.lax.while_loop(
            search, backtrack, (jnp.array(0), point, jnp.array(False))
        )
        return candidate, jax.grad(objective)(candidate), count + 1, accepted

    return jax.lax.while_loop(pending, update, (seed, jax.grad(objective)(seed), 0, True))[0]


@jax.jit
def solve_center(seed, fields, normal, length):
    """Differentiate stationarity with the raw Hessian, independent of the starting point."""

    def residual(point):
        return jax.grad(energy)(point, fields, normal)

    def tangent_solve(linear, rhs):
        return jnp.linalg.solve(jax.jacfwd(linear)(jnp.zeros_like(rhs)), rhs)

    return jax.lax.custom_root(
        residual, seed, lambda _, x: _newton(x, fields, normal, length), tangent_solve
    )
