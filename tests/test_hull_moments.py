import jax
import jax.numpy as jnp
import numpy as np

from sdmjx._contact.collision import _contact_length, _moments


def test_rebuilt_hull_matches_center_filling_and_its_gradient():
    # Four extreme vertices, an interior slot, and two batch padding slots.
    points = jnp.array(
        [
            [1.0, 2.0, 3.0],
            [1.0, 2.0, 6.0],
            [1.0, 2.2, 3.2],
            [2.0, 2.0, 3.0],
            [1.0, 4.0, 3.0],
            [9.0, 4.0, 8.0],
            [0.0, 0.0, 0.0],
        ]
    )
    active = jnp.array([True, True, False, True, True, False, False])

    def original(x):
        center = x[jnp.array([0, 1, 3, 4])].mean(axis=0)
        filled = x[:5].at[2].set(center)
        return _moments(filled)[1]

    def rebuilt(x):
        return _moments(x, active, vertex_count=5)[1]

    value, gradient = jax.jit(jax.value_and_grad(rebuilt))(points)
    expected, derivative = jax.value_and_grad(original)(points)
    np.testing.assert_allclose(value, expected, atol=1e-14)
    np.testing.assert_allclose(gradient, derivative, atol=1e-14)
    np.testing.assert_array_equal(gradient[~active], 0.0)


def test_plane_and_fixed_hulls_keep_their_original_radii():
    points = jnp.array([[0.0, 0.0, 0.0], [0.0, 0.0, 2.0], [0.0, 0.0, 0.4]])
    active = jnp.array([True, True, False])
    center, plane = _moments(points, active)
    np.testing.assert_allclose(center, [0.0, 0.0, 1.0])
    np.testing.assert_allclose(plane, _moments(points[:2])[1])
    np.testing.assert_allclose(
        _moments(points, jnp.ones(3, bool), vertex_count=3)[1], _moments(points)[1]
    )
    np.testing.assert_allclose(_contact_length(0.0, 0.0), 1e-4)


def test_batched_contact_length_uses_each_shapes_unpadded_count():
    # Both shapes share a padded batch width. Only the second lost a vertex.
    x = jnp.array([[-1.0, 0, 0], [1.0, 0, 0], [0.3, 0, 0], [0.0, 0, 0]])
    active = jnp.array([True, True, False, False])

    @jax.vmap
    def radius(count):
        return _moments(x, active, vertex_count=count)[1]

    a, b = radius(jnp.array([2, 3]))
    np.testing.assert_allclose([a, b], [1.0, np.sqrt(2.0 / 3.0)])
    np.testing.assert_allclose(_contact_length(a, b), 0.5 * (1.0 + np.sqrt(2.0 / 3.0)))
