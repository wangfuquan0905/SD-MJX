import jax
import jax.numpy as jnp
import numpy as np

from sdmjx._contact.center import Field
from sdmjx._contact.rays import GAP_TEMP, _directions, _gap_hessian, distances


def test_gap_hessian_and_pullback_match_distance_derivatives():
    point = GAP_TEMP * jnp.array([0.2, -0.4, 0.1])
    normals = jnp.eye(3)
    offsets = GAP_TEMP * jnp.array([0.1, 0.0, 0.5])
    fields = (Field(normals, offsets), Field(-normals, offsets[::-1]))

    def reference(x, pair):
        return jax.jacfwd(jax.grad(lambda p: distances(p, pair).sum()))(x)

    cotangent = jnp.array([[1.0, 0.3, 0.1], [0.3, -0.4, 0.2], [0.1, 0.2, 0.7]])
    expected, pullback = jax.vjp(reference, point, fields)
    actual, analytic = jax.vjp(jax.jit(_gap_hessian), point, fields)
    np.testing.assert_allclose(actual, expected, rtol=1e-12)
    for got, want in zip(
        jax.tree.leaves(analytic(cotangent)), jax.tree.leaves(pullback(cotangent)), strict=True
    ):
        np.testing.assert_allclose(got, want, rtol=1e-11, atol=1e-10)


def test_nearly_parallel_faces_retain_curvature_with_padding_and_a_plane():
    # The two unit normals have equal weights and differ by a small tangent vector.
    normal = jnp.array([0.6, 0.8, 0.0])
    tilt = 1e-7 * jnp.array([0.8, -0.6, 0.0])
    pair = jnp.stack([normal + tilt, normal - tilt])
    pair /= jnp.linalg.norm(pair, axis=1, keepdims=True)
    field = Field(jnp.pad(pair, ((0, 1), (0, 0))), jnp.array([0.0, 0.0, 1e4]))
    plane = Field(-normal[None, :], jnp.zeros(1))
    actual = jax.jit(_gap_hessian)(jnp.zeros(3), (field, plane))
    delta = pair[0] - pair[1]
    expected = jnp.outer(delta, delta) / (4 * GAP_TEMP)
    np.testing.assert_allclose(actual, expected, rtol=1e-12)


def test_principal_rays_follow_a_rotating_field_in_reverse_mode():
    normal = jnp.array([0.0, 0.0, 1.0])
    plane = Field(-normal[None, :], jnp.zeros(1))

    def rays(angle):
        # The gap has rank-one tangent curvature. Its principal axes rotate
        # with the faces while the contact normal and tangent frame stay fixed.
        axis = jnp.array([jnp.cos(angle), jnp.sin(angle), 0.0])
        field = Field(jnp.stack([axis, -axis]), jnp.zeros(2))
        return _directions(jnp.zeros(3), (field, plane), normal, 0.05)

    directions = rays(0.3)
    expected = jnp.cross(normal, directions)
    np.testing.assert_allclose(jnp.linalg.norm(expected, axis=1), 1.0)
    np.testing.assert_allclose(jax.jacrev(rays)(0.3), expected, atol=1e-12)
