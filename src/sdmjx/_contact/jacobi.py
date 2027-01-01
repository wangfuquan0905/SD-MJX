"""Fixed-size Jacobi rotations for the center Newton step."""

from functools import partial

import jax
import jax.numpy as jnp

_PACKED = {(0, 0): 0, (0, 1): 1, (0, 2): 2, (1, 1): 3, (1, 2): 4, (2, 2): 5}


def _packed_index(p, r):
    return _PACKED[(min(p, r), max(p, r))]


def _rotate_scalars(a, q, p, r):
    """a: six upper-triangle scalars; q: nine row-major scalars.

    Python list assignments below only assemble symbolic scalar expressions at
    trace time. No array scatter, matrix multiplication, or reduction is used.
    """
    pp, rr, pr = _packed_index(p, p), _packed_index(r, r), _packed_index(p, r)
    off = a[pr]
    half_difference = 0.5 * (a[rr] - a[pp])
    divisor = half_difference + jnp.copysign(jnp.hypot(half_difference, off), half_difference)
    tangent = jnp.where(off == 0.0, 0.0, off / jnp.where(divisor == 0.0, 1.0, divisor))
    cosine = jax.lax.rsqrt(1.0 + tangent * tangent)
    sine = tangent * cosine
    remaining = 3 - p - r
    rp, rq = _packed_index(remaining, p), _packed_index(remaining, r)
    result = list(a)
    result[rp] = cosine * a[rp] - sine * a[rq]
    result[rq] = sine * a[rp] + cosine * a[rq]
    result[pp] = a[pp] - tangent * off
    result[rr] = a[rr] + tangent * off
    result[pr] = jnp.zeros_like(off)
    vectors = list(q)
    for row in range(3):
        ip, ir = 3 * row + p, 3 * row + r
        vectors[ip] = cosine * q[ip] - sine * q[ir]
        vectors[ir] = sine * q[ip] + cosine * q[ir]
    return tuple(result), tuple(vectors)


@partial(jax.jit, static_argnames=("sweeps",))
def small_eigh_scalar(matrix, *, sweeps=8):
    """Unsorted symmetric eigenpairs from 24 scalar-only Jacobi rotations."""
    a = (
        matrix[0, 0],
        0.5 * (matrix[0, 1] + matrix[1, 0]),
        0.5 * (matrix[0, 2] + matrix[2, 0]),
        matrix[1, 1],
        0.5 * (matrix[1, 2] + matrix[2, 1]),
        matrix[2, 2],
    )
    zero, one = jnp.zeros_like(matrix[0, 0]), jnp.ones_like(matrix[0, 0])
    q = (one, zero, zero, zero, one, zero, zero, zero, one)
    for _ in range(sweeps):
        a, q = _rotate_scalars(a, q, 0, 1)
        a, q = _rotate_scalars(a, q, 0, 2)
        a, q = _rotate_scalars(a, q, 1, 2)
    return jnp.stack((a[0], a[3], a[5])), jnp.stack(q).reshape((3, 3))
