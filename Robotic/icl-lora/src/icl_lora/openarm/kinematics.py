"""Forward kinematics, geometric Jacobian, and numerical IK for the OpenArm arm.

Everything here is plain NumPy so the same code runs in training, in the
MuJoCo simulator, and in the deployment runtime (which must not depend on
PyTorch).  The implementation follows the exact MJCF frame convention described
in :mod:`icl_lora.openarm.spec`.
"""

from __future__ import annotations

import numpy as np

from .spec import ArmSpec, Vec3, axis_angle_matrix, quat_to_matrix


def cross3(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Fast 3-D cross product for single vectors and ``(N, 3)`` stacks.

    ``np.cross`` spends most of its time in axis bookkeeping; this helper is
    the difference between a 0.6 s and a 0.1 s control episode.
    """
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    ax, ay, az = a[..., 0], a[..., 1], a[..., 2]
    bx, by, bz = b[..., 0], b[..., 1], b[..., 2]
    out = np.empty(np.broadcast_shapes(a.shape, b.shape))
    out[..., 0] = ay * bz - az * by
    out[..., 1] = az * bx - ax * bz
    out[..., 2] = ax * by - ay * bx
    return out


def _homogeneous(rotation: np.ndarray, translation: np.ndarray) -> np.ndarray:
    out = np.eye(4)
    out[:3, :3] = rotation
    out[:3, 3] = translation
    return out


def body_transforms(spec: ArmSpec, q: np.ndarray) -> list[np.ndarray]:
    """World transforms of every body, in ``spec.bodies`` order.

    ``q`` is the vector of actuated joint angles in ``spec.joint_names`` order.
    """
    q = np.asarray(q, dtype=float).reshape(-1)
    if q.size != spec.n_joints:
        raise ValueError(f"expected {spec.n_joints} joint angles, got {q.size}")
    transforms: list[np.ndarray] = []
    for i, body in enumerate(spec.bodies):
        if body.parent is None:
            parent = _homogeneous(np.eye(3), np.array(spec.mount, dtype=float))
        else:
            parent = transforms[body.parent]
        rot = quat_to_matrix(body.quat)
        local = _homogeneous(rot, np.array(body.pos, dtype=float))
        transform = parent @ local
        if body.joint is not None and body.is_actuated:
            angle = q[body.joint.index - 1]
            transform = transform @ _homogeneous(
                axis_angle_matrix(body.joint.axis, angle), np.zeros(3)
            )
        transforms.append(transform)
    return transforms


def forward_kinematics(spec: ArmSpec, q: np.ndarray) -> np.ndarray:
    """World pose of the end-effector frame as a 4x4 homogeneous matrix."""
    transforms = body_transforms(spec, q)
    ee = transforms[spec.ee_body_index].copy()
    offset = _homogeneous(np.eye(3), np.array(spec.ee_offset, dtype=float))
    return ee @ offset


def ee_position(spec: ArmSpec, q: np.ndarray) -> np.ndarray:
    """World position of the end-effector control point."""
    return forward_kinematics(spec, q)[:3, 3]


def ee_rotation(spec: ArmSpec, q: np.ndarray) -> np.ndarray:
    """World rotation of the end-effector frame."""
    return forward_kinematics(spec, q)[:3, :3]


def _joint_world_axes(spec: ArmSpec, transforms: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    axes = np.zeros((spec.n_joints, 3))
    origins = np.zeros((spec.n_joints, 3))
    for i, body in enumerate(spec.bodies):
        if body.joint is None or not body.is_actuated:
            continue
        k = body.joint.index - 1
        axes[k] = transforms[i][:3, :3] @ np.array(body.joint.axis, dtype=float)
        origins[k] = transforms[i][:3, 3]
    return axes, origins


def jacobian(spec: ArmSpec, q: np.ndarray) -> np.ndarray:
    """Geometric Jacobian ``(6, 7)`` in the world frame: ``[v; omega]``."""
    transforms = body_transforms(spec, q)
    p_ee = forward_kinematics(spec, q)[:3, 3]
    axes, origins = _joint_world_axes(spec, transforms)
    jac = np.zeros((6, spec.n_joints))
    jac[:3, :] = cross3(axes, p_ee[None, :] - origins).T
    jac[3:, :] = axes.T
    return jac


def position_jacobian(spec: ArmSpec, q: np.ndarray) -> np.ndarray:
    """Linear part of the geometric Jacobian, ``(3, 7)``."""
    return jacobian(spec, q)[:3, :]


def damped_pseudoinverse(jac: np.ndarray, damping: float = 0.05) -> np.ndarray:
    """Damped least-squares pseudoinverse of a ``(m, n)`` Jacobian."""
    j = np.asarray(jac, dtype=float)
    m = j.shape[0]
    jjt = j @ j.T + (damping**2) * np.eye(m)
    return j.T @ np.linalg.solve(jjt, np.eye(m))


def _ik_single(
    spec: ArmSpec,
    target: np.ndarray,
    q_start: np.ndarray,
    *,
    max_iters: int,
    damping: float,
    step_size: float,
    position_tolerance: float,
    joint_margin: float,
) -> tuple[np.ndarray, bool, float]:
    lo = spec.lower_limits + joint_margin
    hi = spec.upper_limits - joint_margin
    q = np.clip(np.asarray(q_start, dtype=float), lo, hi)
    error = float(np.linalg.norm(target - ee_position(spec, q)))
    for _ in range(max_iters):
        if error < position_tolerance:
            return q, True, error
        error_vec = target - ee_position(spec, q)
        error = float(np.linalg.norm(error_vec))
        jac = position_jacobian(spec, q)
        dq = damped_pseudoinverse(jac, damping) @ error_vec
        norm = float(np.linalg.norm(dq))
        max_step = 0.25
        if norm > max_step:
            dq *= max_step / norm
        q = np.clip(q + step_size * dq, lo, hi)
    return q, bool(error < max(position_tolerance * 10.0, 1e-3)), error


def inverse_kinematics(
    spec: ArmSpec,
    target_position: Vec3 | np.ndarray,
    *,
    seed: np.ndarray | None = None,
    max_iters: int = 600,
    damping: float = 0.05,
    step_size: float = 0.5,
    position_tolerance: float = 1e-4,
    joint_margin: float = 0.02,
    restarts: int = 6,
) -> tuple[np.ndarray, bool, float]:
    """Damped least-squares IK for the end-effector position.

    The arm is redundant (7 joints for a 3-D position task), so a single
    gradient descent can stall in a local minimum or against a joint limit.
    A deterministic multi-start strategy is used instead: the first attempt
    starts from ``seed`` (or the home pose), the remaining ones from seeded
    random configurations.  The best solution is returned.

    Returns:
        ``(q, converged, position_error)``.  ``q`` is always inside the joint
        limits minus ``joint_margin``, so it is safe to use as a reference.
    """
    target = np.asarray(target_position, dtype=float).reshape(3)
    lo = spec.lower_limits + joint_margin + 0.01
    hi = spec.upper_limits - joint_margin - 0.01
    if restarts < 1:
        raise ValueError("restarts must be at least 1")
    rng = np.random.default_rng(0x5EED)
    seeds = [np.array(spec.home_q if seed is None else seed, dtype=float)]
    for _ in range(restarts - 1):
        seeds.append(rng.uniform(lo, hi))
    best = (None, False, np.inf)
    for index, start in enumerate(seeds):
        q, converged, error = _ik_single(
            spec,
            target,
            start,
            max_iters=max_iters if index == 0 else max_iters // 2,
            damping=damping,
            step_size=step_size,
            position_tolerance=position_tolerance,
            joint_margin=joint_margin,
        )
        if error < best[2]:
            best = (q, converged, error)
        if converged and error < position_tolerance * 2:
            break
    q, converged, error = best
    assert q is not None
    return q, bool(converged), float(error)


def sample_reachable_position(
    spec: ArmSpec,
    rng: np.random.Generator,
    *,
    min_height: float = 0.12,
    max_height: float = 0.95,
    joint_margin: float = 0.15,
) -> tuple[np.ndarray, np.ndarray]:
    """Sample a joint configuration and a reachable end-effector position.

    The configuration keeps a margin from the joint limits (to avoid stiff
    contact with the mechanical stops) and the end-effector is required to be
    above ``min_height`` so that trajectories stay in the air.
    """
    for _ in range(2000):
        q = rng.uniform(spec.lower_limits + joint_margin, spec.upper_limits - joint_margin)
        p = ee_position(spec, q)
        if min_height <= p[2] <= max_height:
            return q, p
    raise RuntimeError("failed to sample a reachable configuration; check the limits")


def interpolate_min_jerk(q0: np.ndarray, q1: np.ndarray, n_steps: int) -> np.ndarray:
    """Minimum-jerk interpolation between two joint configurations.

    Returns an ``(n_steps, n_joints)`` array with ``q[0] == q0`` and
    ``q[-1] == q1``.  Minimum-jerk profiles have zero velocity and acceleration
    at both ends, which keeps the reference benign for a PD tracker.
    """
    q0 = np.asarray(q0, dtype=float)
    q1 = np.asarray(q1, dtype=float)
    if q0.shape != q1.shape:
        raise ValueError("start and goal configurations must have the same shape")
    s = np.linspace(0.0, 1.0, int(n_steps))
    blend = 10.0 * s**3 - 15.0 * s**4 + 6.0 * s**5
    return q0[None, :] + blend[:, None] * (q1 - q0)[None, :]


def to_se3(pose: np.ndarray) -> np.ndarray:
    if pose.shape != (4, 4):
        raise ValueError("expected a 4x4 homogeneous transform")
    return pose
