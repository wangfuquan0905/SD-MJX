"""Preserve MJX quaternion values with a regular derivative at zero angular velocity."""

import jax
import jax.numpy as jnp
from mujoco.mjx import JointType

from ._mjx import math as mjx_math


def _quat_mul(a, b):
    aw, ax, ay, az = a
    bw, bx, by, bz = b
    return jnp.asarray(
        [
            aw * bw - ax * bx - ay * by - az * bz,
            aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw,
        ],
        dtype=a.dtype,
    )


def _quat_normalize(q):
    return q / (jnp.linalg.norm(q) + jnp.asarray(1.0e-30, dtype=q.dtype))


def _axis_angle_quat_smooth(delta):
    """Smooth axis-angle quaternion with a well-defined zero-angle tangent."""
    theta2 = jnp.dot(delta, delta)
    safe_theta = jnp.sqrt(jnp.maximum(theta2, jnp.asarray(1.0e-24, dtype=delta.dtype)))
    half = 0.5 * safe_theta
    small = theta2 < jnp.asarray(1.0e-12, dtype=delta.dtype)
    cos_series = 1.0 - theta2 / 8.0 + (theta2 * theta2) / 384.0
    sinc_series = 0.5 - theta2 / 48.0 + (theta2 * theta2) / 3840.0
    sin_half_over_theta = jnp.where(
        small,
        jnp.asarray(sinc_series, dtype=delta.dtype),
        jnp.sin(half) / safe_theta,
    )
    return _quat_normalize(
        jnp.concatenate(
            [
                jnp.where(small, cos_series, jnp.cos(half))[None],
                sin_half_over_theta * delta,
            ]
        )
    )


def _quat_integrate_smooth(q, v, dt):
    dt = jnp.asarray(dt, dtype=q.dtype)
    dq = _axis_angle_quat_smooth(jnp.asarray(v, dtype=q.dtype) * dt)
    return _quat_normalize(_quat_mul(q, dq))


@jax.custom_jvp
def _quat_integrate_custom_jvp(q, v, dt):

    return mjx_math.quat_integrate(q, v, dt)


@_quat_integrate_custom_jvp.defjvp
def _quat_integrate_custom_jvp_rule(primals, tangents):
    q, v, dt = primals
    q_dot, v_dot, dt_dot = tangents
    primal = _quat_integrate_custom_jvp(q, v, dt)
    _, tangent = jax.jvp(
        _quat_integrate_smooth,
        (q, v, dt),
        (q_dot, v_dot, dt_dot),
    )
    return primal, tangent


def _replace_quaternion_positions(model, qpos_before, qpos_after, qvel, dt):
    """Install the forward-preserving quaternion JVP for free and ball joints."""

    qpos = qpos_after
    dt = jnp.asarray(dt, dtype=qpos_before.dtype)
    for j in range(int(model.njnt)):
        joint_type = int(model.jnt_type[j])
        qi = int(model.jnt_qposadr[j])
        vi = int(model.jnt_dofadr[j])
        if joint_type == int(JointType.FREE):
            qslice = slice(qi + 3, qi + 7)
            vslice = slice(vi + 3, vi + 6)
        elif joint_type == int(JointType.BALL):
            qslice = slice(qi, qi + 4)
            vslice = slice(vi, vi + 3)
        else:
            continue
        quat = _quat_integrate_custom_jvp(
            qpos_before[qslice],
            qvel[vslice],
            dt,
        )
        qpos = qpos.at[qslice].set(quat)
    return qpos


def restore_quaternion_jvp(model, before_integration, after_integration):
    """Correct final integration tangents without changing MJX's primal."""
    qpos = _replace_quaternion_positions(
        model,
        before_integration.qpos,
        after_integration.qpos,
        after_integration.qvel,
        model.opt.timestep,
    )
    return after_integration.replace(qpos=qpos)
