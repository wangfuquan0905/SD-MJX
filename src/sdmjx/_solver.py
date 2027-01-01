"""Native Newton solve with an implicit adjoint for the elliptic force law."""

from typing import NamedTuple

import jax
import jax.numpy as jnp
import mujoco
import numpy as np

from ._mjx import math, scalar_layout, smooth, solver, support


class System(NamedTuple):
    jacobian: jax.Array
    reference: jax.Array
    diagonal: jax.Array
    mass: jax.Array
    smooth_force: jax.Array
    friction: jax.Array
    loss: jax.Array
    impratio: jax.Array


def _cone(residual, diagonal, friction, impratio):
    """MJX elliptic cone force on one contact, including its zero-tangent limit."""
    mu = friction[0] / jnp.sqrt(impratio)
    normal = residual[0] * mu
    tangent = residual[1:] * friction
    norm = math.norm(tangent)
    bottom = ((norm <= 0) & (normal < 0)) | ((norm > 0) & (mu * normal + norm <= 0))
    middle = (norm > 0) & (normal < mu * norm) & (mu * normal + norm > 0)
    scale = diagonal[0] / jnp.maximum(mu * mu * (1 + mu * mu), mujoco.mjMINVAL)
    force = -scale * (normal - mu * norm) * mu * middle
    shear = -force / jnp.where(middle, norm, 1.0) * tangent * friction
    return -diagonal * residual * bottom + jnp.concatenate((force[None], shear))


def _regularization(mass):
    return jnp.maximum(1e-8, 1e-6 * jnp.trace(mass) / mass.shape[0])


def _attach_adjoint(system, solution, contact, bilateral):
    """Differentiate the force balance M a = smooth + J.T f in velocity space."""
    blocks = []
    for dim in (3, 4, 6):
        indices = np.flatnonzero((contact.dim == dim) & (contact.efc_address >= 0))
        if indices.size:
            rows = contact.efc_address[indices, None] + np.arange(dim)
            blocks.append((indices, rows, dim))

    def row_force(residual, diagonal, friction, loss, impratio):
        active = (residual < 0).at[:bilateral].set(True)
        force = -diagonal * residual * active
        force = jnp.where(loss > 0, jnp.clip(force, -loss, loss), force)
        for indices, rows, dim in blocks:
            values = jax.vmap(_cone, in_axes=(0, 0, 0, None))(
                residual[rows], diagonal[rows], friction[indices, : dim - 1], impratio
            )
            force = force.at[rows].set(values)
        return force

    @jax.custom_vjp
    def forces(params, solved):
        return solved[:2]

    def forward(params, solved):
        return solved[:2], (params, solved[1], solved[2])

    def backward(saved, cotangents):
        params, force, acceleration = saved
        jac, ref, diag, mass, _, friction, loss, ratio = params
        g_generalized, g_force = cotangents
        residual = jac @ acceleration - ref
        _, pullback = jax.vjp(row_force, residual, diag, friction, loss, ratio)
        cotangent = g_force + jac @ g_generalized
        rhs = jac.T @ pullback(cotangent)[0]

        # Form a velocity-sized Hessian. No dense contact-by-contact Jacobian.
        def generalized(delta):
            return jac.T @ row_force(residual + jac @ delta, diag, friction, loss, ratio)

        matrix = mass - jax.jacfwd(generalized)(jnp.zeros_like(acceleration))
        matrix = 0.5 * (matrix + matrix.T) + _regularization(mass) * jnp.eye(
            mass.shape[0], dtype=mass.dtype
        )
        factor = jax.scipy.linalg.cho_factor(matrix, lower=True)
        adjoint = jax.scipy.linalg.cho_solve(factor, rhs)
        g_res, g_diag, g_friction, g_loss, g_ratio = pullback(cotangent + jac @ adjoint)
        g_jac = jnp.outer(force, g_generalized + adjoint) + jnp.outer(g_res, acceleration)
        g_mass = -jnp.outer(adjoint, acceleration)
        g_mass += jnp.trace(g_mass) * jax.grad(_regularization)(mass)
        return System(g_jac, -g_res, g_diag, g_mass, adjoint, g_friction, g_loss, g_ratio), None

    forces.defvjp(forward, backward)
    return forces(system, solution)


def solve(model, data):
    impl = data._impl
    if not impl.efc_J.size:
        return data.replace(qacc=data.qacc_smooth, qfrc_constraint=jnp.zeros_like(data.qvel))

    def active(_):
        # Newton and its line search run only in the primal.
        m, d = jax.tree.map(jax.lax.stop_gradient, (model, data))
        if not np.any(impl.contact.dim > 1):
            m = scalar_layout(m)
        result = solver.solve(m, d)
        system = System(
            impl.efc_J,
            impl.efc_aref,
            impl.efc_D,
            support.full_m(model, data),
            data.qfrc_smooth,
            impl.contact.friction,
            impl.efc_frictionloss,
            jnp.asarray(model.opt.impratio),
        )
        solution = result.qfrc_constraint, result._impl.efc_force, result.qacc
        return _attach_adjoint(system, solution, impl.contact, impl.ne + impl.nf)

    def free(_):
        return jnp.zeros_like(data.qvel), jnp.zeros_like(impl.efc_force)

    force, rows = jax.lax.cond(jnp.any(impl.efc_J != 0), active, free, None)
    acceleration = smooth.solve_m(model, data, data.qfrc_smooth + force)
    return data.tree_replace(
        {"qfrc_constraint": force, "qacc": acceleration, "_impl.efc_force": rows}
    )
