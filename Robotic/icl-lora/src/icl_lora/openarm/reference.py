"""Reference trajectories for trajectory-tracking experiments.

A reference is a smooth minimum-jerk motion between two joint configurations,
sampled on the control grid.  Minimum-jerk profiles have zero velocity and
acceleration at both ends, so tracking error is not dominated by reference
discontinuities -- which is exactly what we want when the object under study is
the adapted policy, not the reference generator.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .kinematics import (
    damped_pseudoinverse,
    ee_position,
    interpolate_min_jerk,
    jacobian,
    position_jacobian,
)
from .spec import ArmSpec


@dataclass(frozen=True)
class Reference:
    """A sampled joint-space reference and its end-effector image."""

    q: np.ndarray  # (T, n_joints)
    qd: np.ndarray  # (T, n_joints)
    p: np.ndarray  # (T, 3) end-effector position
    dt: float
    pd: np.ndarray | None = None  # (T, 3) end-effector velocity

    def __post_init__(self) -> None:
        if self.q.ndim != 2 or self.q.shape != self.qd.shape:
            raise ValueError("q and qd must be (T, n_joints)")
        if self.p.shape != (self.q.shape[0], 3):
            raise ValueError("p must be (T, 3)")
        if self.pd is None:
            object.__setattr__(self, "pd", np.gradient(self.p, self.dt, axis=0))
        elif self.pd.shape != self.p.shape:
            raise ValueError("pd must be (T, 3)")

    def __len__(self) -> int:
        return int(self.q.shape[0])

    @property
    def n_joints(self) -> int:
        return int(self.q.shape[1])

    def resampled(self, dt: float) -> "Reference":
        """Linearly resample the reference to a new control period.

        Velocities are recomputed from the resampled positions so that the
        feed-forward term is consistent with the new sampling grid.
        """
        dt = float(dt)
        if abs(dt - self.dt) < 1e-12:
            return self
        if dt <= 0:
            raise ValueError("dt must be positive")
        duration = (len(self) - 1) * self.dt
        n_steps = max(2, int(round(duration / dt)) + 1)
        old_t = np.arange(len(self)) * self.dt
        new_t = np.linspace(0.0, duration, n_steps)
        q = np.stack([np.interp(new_t, old_t, self.q[:, j]) for j in range(self.n_joints)], axis=1)
        p = np.stack([np.interp(new_t, old_t, self.p[:, j]) for j in range(3)], axis=1)
        return Reference(q=q, qd=np.gradient(q, dt, axis=0), p=p, dt=dt, pd=np.gradient(p, dt, axis=0))


def min_jerk_reference(
    spec: ArmSpec,
    q_start: np.ndarray,
    q_goal: np.ndarray,
    *,
    duration: float = 2.5,
    control_dt: float = 0.01,
) -> Reference:
    """Sample a minimum-jerk motion from ``q_start`` to ``q_goal``.

    Args:
        spec: arm specification (used for forward kinematics).
        q_start: start configuration (rad).
        q_goal: goal configuration (rad).
        duration: motion duration in seconds.
        control_dt: sampling period of the reference.
    """
    q_start = np.asarray(q_start, dtype=float).reshape(-1)
    q_goal = np.asarray(q_goal, dtype=float).reshape(-1)
    if q_start.shape != (spec.n_joints,) or q_goal.shape != (spec.n_joints,):
        raise ValueError("start and goal must have the arm's joint count")
    n_steps = max(2, int(round(duration / control_dt)) + 1)
    q = interpolate_min_jerk(q_start, q_goal, n_steps)
    qd = np.gradient(q, control_dt, axis=0)
    p = np.stack([ee_position(spec, row) for row in q])
    pd = np.gradient(p, control_dt, axis=0)
    return Reference(q=q, qd=qd, p=p, dt=float(control_dt), pd=pd)


def sample_min_jerk_reference(
    spec: ArmSpec,
    rng: np.random.Generator,
    *,
    duration: float = 2.5,
    control_dt: float = 0.01,
    min_travel: float = 0.5,
    max_travel: float = 1.3,
    joint_margin: float = 0.12,
    min_height: float = 0.10,
    max_attempts: int = 500,
) -> Reference:
    """Sample a random reachable minimum-jerk motion.

    Start and goal are sampled uniformly inside the joint limits, and the goal
    is required to be a meaningful distance away so that tracking differences
    are visible.  Every sampled configuration keeps ``joint_margin`` away from
    the limits.
    """
    lo = spec.lower_limits + joint_margin
    hi = spec.upper_limits - joint_margin
    for _ in range(max_attempts):
        q_start = rng.uniform(lo, hi)
        direction = rng.normal(size=spec.n_joints)
        direction /= max(1e-9, float(np.linalg.norm(direction)))
        travel = rng.uniform(min_travel, max_travel)
        q_goal = np.clip(q_start + travel * direction, lo, hi)
        if float(np.linalg.norm(q_goal - q_start)) < 0.6 * min_travel:
            continue
        reference = min_jerk_reference(
            spec, q_start, q_goal, duration=duration, control_dt=control_dt
        )
        if np.all(reference.p[:, 2] >= min_height):
            return reference
    raise RuntimeError("could not sample a reference trajectory inside the workspace")


def resolved_rate_pseudoinverse(spec: ArmSpec, q: np.ndarray, damping: float = 0.08) -> np.ndarray:
    """Damped pseudoinverse of the position Jacobian at configuration ``q``."""
    return damped_pseudoinverse(position_jacobian(spec, q), damping=damping)


def twist_to_joint_velocity(
    spec: ArmSpec, q: np.ndarray, twist: np.ndarray, damping: float = 0.08
) -> np.ndarray:
    """Map a 3-D Cartesian velocity to joint velocities with resolved-rate control."""
    jac = position_jacobian(spec, q)
    return damped_pseudoinverse(jac, damping=damping) @ np.asarray(twist, dtype=float)


def full_jacobian(spec: ArmSpec, q: np.ndarray) -> np.ndarray:
    return jacobian(spec, q)
