"""Serial revolute-chain kinematics in pure NumPy.

The simulator deliberately avoids MuJoCo / PyBullet so that the repository is
reproducible on a laptop CPU with nothing but NumPy and PyTorch.  Every arm is a
serial chain of revolute joints described by screw data in the *parent* frame:

* ``axes[i]``    -- unit rotation axis of joint ``i`` in frame ``i-1``
* ``origins[i]`` -- translation from frame ``i-1`` to joint ``i``
* ``tool``       -- translation from the last joint frame to the tool point

Forward kinematics is the product

.. math:: T_{ee}(q) = \\prod_i \\mathrm{Trans}(o_i)\\,\\mathrm{Rot}(a_i, q_i)\\cdot \\mathrm{Trans}(t)

and the geometric Jacobian is assembled from the world-frame joint axes and
joint origins, so it is exact and can be finite-difference checked (see
``tests/test_kinematics.py``).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

__all__ = [
    "SerialArm",
    "damped_pinv",
    "rot_axis_angle",
    "rot_error",
    "rotation_log",
    "so3_exp",
]


def skew(v: np.ndarray) -> np.ndarray:
    """Skew-symmetric matrix such that ``skew(v) @ w == np.cross(v, w)``."""
    v = np.asarray(v, dtype=np.float64).reshape(3)
    return np.array(
        [[0.0, -v[2], v[1]], [v[2], 0.0, -v[0]], [-v[1], v[0], 0.0]],
        dtype=np.float64,
    )


def so3_exp(omega: np.ndarray) -> np.ndarray:
    """Rodrigues' formula: rotation matrix for an axis-angle vector."""
    omega = np.asarray(omega, dtype=np.float64).reshape(3)
    theta = float(np.linalg.norm(omega))
    if theta < 1e-12:
        return np.eye(3) + skew(omega)
    k = omega / theta
    K = skew(k)
    return np.eye(3) + np.sin(theta) * K + (1.0 - np.cos(theta)) * (K @ K)


def rotation_log(R: np.ndarray) -> np.ndarray:
    """Inverse of :func:`so3_exp`; returns the axis-angle vector of ``R``."""
    R = np.asarray(R, dtype=np.float64)
    cos_theta = (np.trace(R) - 1.0) / 2.0
    cos_theta = float(np.clip(cos_theta, -1.0, 1.0))
    theta = float(np.arccos(cos_theta))
    if theta < 1e-8:
        return np.array(
            [R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]],
            dtype=np.float64,
        ) * 0.5
    if np.pi - theta < 1e-4:  # near pi: axis from the symmetric part R = 2 k k^T - I
        A = (R + np.eye(3)) / 2.0
        i = int(np.argmax(np.diag(A)))
        axis = np.zeros(3, dtype=np.float64)
        axis[i] = np.sqrt(max(float(A[i, i]), 0.0))
        if axis[i] < 1e-8:
            axis[i] = 1.0
        for j in range(3):
            if j != i:
                axis[j] = float(A[i, j]) / axis[i]
        axis = axis / max(np.linalg.norm(axis), 1e-12)
        return axis * theta
    axis = np.array(
        [R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]],
        dtype=np.float64,
    ) / (2.0 * np.sin(theta))
    return axis * theta


def rot_error(R_target: np.ndarray, R_current: np.ndarray) -> np.ndarray:
    """Axis-angle vector of the world-frame rotation ``R_target @ R_current.T``."""
    return rotation_log(np.asarray(R_target) @ np.asarray(R_current).T)


def rot_axis_angle(axis: np.ndarray, angle: float) -> np.ndarray:
    """Homogeneous rotation about ``axis`` by ``angle`` radians."""
    T = np.eye(4)
    T[:3, :3] = so3_exp(np.asarray(axis, dtype=np.float64) * float(angle))
    return T


def translate(v: np.ndarray) -> np.ndarray:
    """Homogeneous translation."""
    T = np.eye(4)
    T[:3, 3] = np.asarray(v, dtype=np.float64).reshape(3)
    return T


def damped_pinv(J: np.ndarray, damping: float = 0.05) -> np.ndarray:
    """Damped (Levenberg-Marquardt) pseudo-inverse of a 6xN Jacobian.

    ``J^T (J J^T + lambda^2 I)^-1`` -- numerically stable at kinematic
    singularities, which matters because the 6-DoF arm is frequently close to
    one in the sampled workspace.
    """
    J = np.asarray(J, dtype=np.float64)
    lam2 = float(damping) ** 2
    return J.T @ np.linalg.inv(J @ J.T + lam2 * np.eye(J.shape[0]))


@dataclass(frozen=True)
class SerialArm:
    """A serial chain of revolute joints with an open kinematic chain."""

    name: str
    axes: np.ndarray       # (n, 3)
    origins: np.ndarray    # (n, 3)
    home: np.ndarray       # (n,)
    lower: np.ndarray      # (n,)
    upper: np.ndarray      # (n,)
    tool: np.ndarray       # (3,)
    base: np.ndarray       # (3,) world position of the base frame
    damping: float = 0.05

    def __post_init__(self) -> None:
        n = len(self.home)
        assert self.axes.shape == (n, 3), self.axes.shape
        assert self.origins.shape == (n, 3), self.origins.shape
        assert self.lower.shape == (n,) and self.upper.shape == (n,)

    # ------------------------------------------------------------------ basics
    @property
    def n_joints(self) -> int:
        return int(len(self.home))

    @property
    def action_dim(self) -> int:
        """Joint-space action dimension: one delta per joint."""
        return self.n_joints

    def clip(self, q: np.ndarray) -> np.ndarray:
        return np.clip(np.asarray(q, dtype=np.float64), self.lower, self.upper)

    def in_limits(self, q: np.ndarray) -> bool:
        q = np.asarray(q, dtype=np.float64)
        return bool(np.all(q >= self.lower - 1e-9) and np.all(q <= self.upper + 1e-9))

    # -------------------------------------------------------------- kinematics
    def frames(self, q: np.ndarray) -> tuple[np.ndarray, list[np.ndarray], list[np.ndarray]]:
        """Return ``(T_ee, joint_origins_world, joint_axes_world)``.

        ``joint_origins_world[i]`` is the world position of joint ``i``'s
        rotation centre *after* applying the preceding joints (the joint itself
        does not move its own origin).  ``joint_axes_world[i]`` is the world
        direction of joint ``i``'s axis.
        """
        q = np.asarray(q, dtype=np.float64).reshape(self.n_joints)
        T = np.eye(4)
        T[:3, 3] = self.base
        origins: list[np.ndarray] = []
        axes: list[np.ndarray] = []
        for i in range(self.n_joints):
            T = T @ translate(self.origins[i])
            origins.append(T[:3, 3].copy())
            axes.append((T[:3, :3] @ self.axes[i]).copy())
            T = T @ rot_axis_angle(self.axes[i], q[i])
        T_ee = T @ translate(self.tool)
        return T_ee, origins, axes

    def fk(self, q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Forward kinematics -> ``(end-effector position, rotation matrix)``."""
        T_ee, _, _ = self.frames(q)
        return T_ee[:3, 3].copy(), T_ee[:3, :3].copy()

    def ee_pose(self, q: np.ndarray) -> np.ndarray:
        """Concatenated 7-D pose ``[x, y, z, qw, qx, qy, qz]`` (for logging)."""
        p, R = self.fk(q)
        w, x, y, z = _matrix_to_quat(R)
        return np.concatenate([p, [w, x, y, z]])

    def joint_positions(self, q: np.ndarray) -> np.ndarray:
        """World positions of the joint centres plus the tool point (n+1, 3)."""
        T_ee, origins, _ = self.frames(q)
        return np.vstack([np.asarray(origins), T_ee[:3, 3]])

    def jacobian(self, q: np.ndarray) -> np.ndarray:
        """Geometric Jacobian (6, n), rows ``[linear; angular]``."""
        T_ee, origins, axes = self.frames(q)
        p_ee = T_ee[:3, 3]
        J = np.zeros((6, self.n_joints), dtype=np.float64)
        for i in range(self.n_joints):
            J[:3, i] = np.cross(axes[i], p_ee - origins[i])
            J[3:, i] = axes[i]
        return J

    def twist_to_joint_velocity(self, q: np.ndarray, twist: np.ndarray) -> np.ndarray:
        """Apply the damped inverse Jacobian to a 6-D twist."""
        return damped_pinv(self.jacobian(q), self.damping) @ np.asarray(twist, dtype=np.float64)

    def reachable(self, q: np.ndarray, tol: float = 1e-6) -> bool:
        """True when ``q`` is inside limits (trivial but used by tests)."""
        return self.in_limits(np.asarray(q) + 0.0) and np.all(np.isfinite(q))


def _matrix_to_quat(R: np.ndarray) -> tuple[float, float, float, float]:
    """Convert a rotation matrix to a (w, x, y, z) quaternion."""
    tr = float(np.trace(R))
    if tr > 0:
        s = np.sqrt(tr + 1.0) * 2
        w = 0.25 * s
        x = (R[2, 1] - R[1, 2]) / s
        y = (R[0, 2] - R[2, 0]) / s
        z = (R[1, 0] - R[0, 1]) / s
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = np.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2
        w = (R[2, 1] - R[1, 2]) / s
        x = 0.25 * s
        y = (R[0, 1] + R[1, 0]) / s
        z = (R[0, 2] + R[2, 0]) / s
    elif R[1, 1] > R[2, 2]:
        s = np.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2]) * 2
        w = (R[0, 2] - R[2, 0]) / s
        x = (R[0, 1] + R[1, 0]) / s
        y = 0.25 * s
        z = (R[1, 2] + R[2, 1]) / s
    else:
        s = np.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1]) * 2
        w = (R[1, 0] - R[0, 1]) / s
        x = (R[0, 2] + R[2, 0]) / s
        y = (R[1, 2] + R[2, 1]) / s
        z = 0.25 * s
    q = np.array([w, x, y, z], dtype=np.float64)
    return tuple((q / np.linalg.norm(q)).tolist())  # type: ignore[return-value]
