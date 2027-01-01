"""Fixed-topology edits of MJX convex collision meshes."""

from dataclasses import dataclass

import jax
import jax.numpy as jnp
import numpy as np
from mujoco import mjx


@dataclass(frozen=True, eq=False)
class Mesh:
    """One collision hull and its static connectivity. Construct outside JIT.

    The vertices are in the compiled geom frame. Geoms sharing the same
    asset share the edit. The visual mesh, mass and inertia stay fixed.
    """

    index: int
    vertices: jax.Array
    _faces: np.ndarray
    _adjacent: np.ndarray

    @classmethod
    def from_model(cls, model: mjx.Model, index: int = 0) -> "Mesh":
        """Recover vertex indices from MJX's materialized polygon buffers."""
        if not 0 <= index < model.nmesh:
            raise ValueError(f"Mesh index {index} is out of range for {model.nmesh} meshes.")
        hull = model._impl.mesh_convex[index]
        if hull is None:
            raise ValueError("This mesh has no collision hull. Check the geom collision masks.")
        vertices, faces, edges = map(np.asarray, (hull.vert, hull.face, hull.edge))
        lookup = {tuple(point): i for i, point in enumerate(vertices)}
        indices = np.array([[lookup[tuple(p)] for p in face] for face in faces], dtype=np.int32)
        adjacency = {}
        for i, polygon in enumerate(indices):
            for a, b in zip(polygon, np.roll(polygon, 1), strict=True):
                if a != b:
                    adjacency.setdefault(tuple(sorted((a, b))), []).append(i)
        adjacent = [adjacency[tuple(sorted(edge))] for edge in edges]
        if any(len(pair) != 2 for pair in adjacent):
            raise ValueError("Mesh edits require a closed convex hull with two faces per edge.")
        return cls(index, hull.vert, indices, np.asarray(adjacent, dtype=np.int32).reshape(-1, 2))

    def replace(self, model: mjx.Model, vertices: jax.Array) -> mjx.Model:
        """Update a collision hull while keeping connectivity and normal tangents fixed.

        Maintain convexity, outward winding and planar faces. Recompile the
        native model before editing a different topology or changing the hull.
        """
        vertices = jnp.asarray(vertices, dtype=self.vertices.dtype)
        if vertices.shape != self.vertices.shape:
            raise ValueError(f"Expected local vertices of shape {self.vertices.shape}.")
        meshes = list(model._impl.mesh_convex)
        hull = meshes[self.index]
        faces = vertices[self._faces]
        relative = faces - faces[:, :1]
        area = jnp.cross(relative, jnp.roll(relative, -1, axis=1)).sum(axis=1)
        normals = jax.lax.stop_gradient(area / jnp.linalg.norm(area, axis=1, keepdims=True))
        meshes[self.index] = hull.replace(
            vert=vertices, face=faces, face_normal=normals, edge_face_normal=normals[self._adjacent]
        )
        return model.tree_replace({"_impl.mesh_convex": type(model._impl.mesh_convex)(meshes)})
