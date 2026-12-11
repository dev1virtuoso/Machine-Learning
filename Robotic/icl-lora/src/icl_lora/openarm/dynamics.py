"""Rigid-body dynamics for the OpenArm arm, in plain NumPy.

The recursive Newton-Euler algorithm here is the *host-side* dynamics model used
for gravity compensation, feed-forward control, and feed-forward torque limits.
It is validated against MuJoCo's ``mj_rne`` in ``tests/test_openarm_dynamics.py``
to machine precision, which is what makes it safe to use off the simulator: the
same numbers are used to compensate the real arm.

Conventions match :mod:`icl_lora.openarm.spec`:

* world frame is Z-up,
* the base body is static,
* ``tau = M(q) qdd + C(q, qd) qd + g(q)`` is the rigid-body inverse dynamics,
* armature, joint damping, and Coulomb friction are *model* terms reported
  separately, because the vendor firmware already closes a loop around some of
  them and double-compensating is a common and expensive mistake.
"""

from __future__ import annotations

import numpy as np

from .kinematics import body_transforms, cross3
from .spec import GRAVITY, ArmSpec


def _world_inertia(spec: ArmSpec, transforms: list[np.ndarray], index: int) -> np.ndarray:
    body = spec.bodies[index]
    rotation = transforms[index][:3, :3]
    return rotation @ body.inertial.inertia_matrix @ rotation.T


def inverse_dynamics(
    spec: ArmSpec,
    q: np.ndarray,
    qd: np.ndarray | None = None,
    qdd: np.ndarray | None = None,
    *,
    gravity: float = GRAVITY,
) -> np.ndarray:
    """Rigid-body inverse dynamics ``tau`` (7,), armature/damping excluded.

    Args:
        q: joint angles ``(7,)``.
        qd: joint velocities ``(7,)``; defaults to zeros.
        qdd: joint accelerations ``(7,)``; defaults to zeros.
        gravity: gravitational acceleration magnitude (m/s^2).

    Returns:
        Joint torques ``(7,)`` that realise ``qdd`` given ``(q, qd)``.
    """
    q = np.asarray(q, dtype=float).reshape(-1)
    n = spec.n_joints
    if q.size != n:
        raise ValueError(f"expected {n} joint angles, got {q.size}")
    qd = np.zeros(n) if qd is None else np.asarray(qd, dtype=float).reshape(-1)
    qdd = np.zeros(n) if qdd is None else np.asarray(qdd, dtype=float).reshape(-1)
    if qd.size != n or qdd.size != n:
        raise ValueError("qd and qdd must have the same length as q")

    transforms = body_transforms(spec, q)
    nb = len(spec.bodies)

    omega = np.zeros((nb, 3))
    alpha = np.zeros((nb, 3))
    acc = np.zeros((nb, 3))
    origin = np.zeros((nb, 3))
    for i in range(nb):
        origin[i] = transforms[i][:3, 3]

    for i, body in enumerate(spec.bodies):
        parent = body.parent
        if parent is None:
            omega_p = np.zeros(3)
            alpha_p = np.zeros(3)
            acc_p = np.array([0.0, 0.0, gravity])
            r = origin[i]
        else:
            omega_p = omega[parent]
            alpha_p = alpha[parent]
            acc_p = acc[parent]
            r = origin[i] - origin[parent]

        if body.joint is not None and body.is_actuated:
            k = body.joint.index - 1
            axis_world = transforms[i][:3, :3] @ np.asarray(body.joint.axis, dtype=float)
            omega[i] = omega_p + axis_world * qd[k]
            alpha[i] = alpha_p + axis_world * qdd[k] + cross3(omega_p, axis_world * qd[k])
        else:
            omega[i] = omega_p
            alpha[i] = alpha_p

        acc[i] = (
            acc_p
            + cross3(alpha_p, r)
            + cross3(omega_p, cross3(omega_p, r))
        )

    force = np.zeros((nb, 3))
    moment = np.zeros((nb, 3))
    com_world = np.zeros((nb, 3))
    for i, body in enumerate(spec.bodies):
        rotation = transforms[i][:3, :3]
        com = origin[i] + rotation @ body.inertial.com_array
        com_world[i] = com
        d = com - origin[i]
        a_com = acc[i] + cross3(alpha[i], d) + cross3(omega[i], cross3(omega[i], d))
        force[i] = body.inertial.mass * a_com
        inertia_world = _world_inertia(spec, transforms, i)
        # Moment about the centre of mass, then shifted to the body origin.
        moment[i] = inertia_world @ alpha[i] + cross3(omega[i], inertia_world @ omega[i])
        moment[i] += cross3(com - origin[i], force[i])

    # Backward pass, accumulating forces from distal bodies.
    tau = np.zeros(n)
    accumulated_force = force.copy()
    accumulated_moment = moment.copy()
    for i in range(nb - 1, -1, -1):
        body = spec.bodies[i]
        if body.parent is not None:
            accumulated_force[body.parent] += accumulated_force[i]
            accumulated_moment[body.parent] += accumulated_moment[i] + cross3(
                origin[i] - origin[body.parent], accumulated_force[i]
            )
    for i, body in enumerate(spec.bodies):
        if body.joint is None or not body.is_actuated:
            continue
        k = body.joint.index - 1
        axis_world = transforms[i][:3, :3] @ np.asarray(body.joint.axis, dtype=float)
        tau[k] = float(axis_world @ accumulated_moment[i])
    return tau


def gravity_torque(spec: ArmSpec, q: np.ndarray, *, gravity: float = GRAVITY) -> np.ndarray:
    """Joint torques that exactly hold the arm against gravity (``q̂ = q̇ = 0``)."""
    q = np.asarray(q, dtype=float).reshape(-1)
    return inverse_dynamics(spec, q, np.zeros_like(q), np.zeros_like(q), gravity=gravity)


def bias_force(spec: ArmSpec, q: np.ndarray, qd: np.ndarray, *, gravity: float = GRAVITY) -> np.ndarray:
    """Coriolis/centrifugal plus gravity torque ``C(q,qd) qd + g(q)``."""
    return inverse_dynamics(spec, q, qd, np.zeros(spec.n_joints), gravity=gravity)


def mass_matrix(spec: ArmSpec, q: np.ndarray, *, gravity: float = GRAVITY) -> np.ndarray:
    """Joint-space mass matrix ``M(q)`` (7x7)."""
    n = spec.n_joints
    q = np.asarray(q, dtype=float).reshape(-1)
    base = gravity_torque(spec, q, gravity=gravity)
    m = np.zeros((n, n))
    for j in range(n):
        e = np.zeros(n)
        e[j] = 1.0
        m[:, j] = inverse_dynamics(spec, q, np.zeros(n), e, gravity=gravity) - base
    return 0.5 * (m + m.T)


def effective_inertia(spec: ArmSpec, q: np.ndarray) -> np.ndarray:
    """Diagonal of the mass matrix, a cheap proxy for per-joint inertia."""
    return np.diag(mass_matrix(spec, q))


def friction_torque(spec: ArmSpec, qd: np.ndarray, *, viscous: bool = True, coulomb: bool = True) -> np.ndarray:
    """Joint friction the plant applies *against* motion.

    ``viscous`` is ``damping * qd`` and ``coulomb`` is
    ``frictionloss * sign(qd)``.  Rotor *armature* is an added inertia
    (``armature * qdd``), not a torque, so it is handled by the caller.
    """
    qd = np.asarray(qd, dtype=float).reshape(-1)
    tau = np.zeros_like(qd)
    if viscous:
        tau += spec.damping * qd
    if coulomb:
        tau += spec.frictionloss * np.sign(qd)
    return tau


def total_energy(
    spec: ArmSpec, q: np.ndarray, qd: np.ndarray, *, gravity: float = GRAVITY
) -> tuple[float, float]:
    """Kinetic and potential energy of the arm.

    ``T = 0.5 qd^T M(q) qd`` and ``V = sum_i m_i g h_com``.  Used by the test
    suite to check that the dynamics are physically consistent (for example
    that the mass matrix is symmetric positive definite).
    """
    q = np.asarray(q, dtype=float).reshape(-1)
    qd = np.asarray(qd, dtype=float).reshape(-1)
    mass = mass_matrix(spec, q, gravity=gravity)
    kinetic = 0.5 * float(qd @ mass @ qd)
    transforms = body_transforms(spec, q)
    potential = 0.0
    for body, transform in zip(spec.bodies, transforms):
        com = transform[:3, 3] + transform[:3, :3] @ body.inertial.com_array
        potential += body.inertial.mass * gravity * float(com[2])
    return kinetic, potential
