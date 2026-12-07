"""A task-space expert and a damped-least-squares inverse-kinematics solver.

The expert plays two roles:

1. it generates the demonstration dataset (canonical task-space command ``z``
   plus the joint-space action ``a`` that realises it), and
2. it provides an *oracle* policy for evaluating the best achievable success
   rate of each morphology.

The canonical action is a 6-D end-effector twist

.. math:: z = [K_p (p^\\star - p);\\; K_R \\log(R^\\star R^\\top)]

and the joint-space action is :math:`a = J^\\dagger(q)\\,z`, i.e. the
state-dependent linear operator ``J^+`` is exactly the embodiment gap that the
low-rank projection ``P`` is asked to absorb.  This is the experimental
instantiation of the paper's central object.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .embodiments import DOWN_ROTATION
from .kinematics import SerialArm, damped_pinv, rot_error

__all__ = ["ExpertConfig", "TaskSpaceExpert", "solve_ik"]


@dataclass(frozen=True)
class ExpertConfig:
    """Gains and limits of the task-space expert."""

    kp: float = 0.8          # position gain (1/s)
    kw: float = 0.7          # orientation gain (1/s)
    dq_max: float = 0.16     # rate limit per control step (rad)
    grip_dist: float = 0.055  # close the gripper inside this radius (m)
    damping: float = 0.05


def _pose_error(
    arm: SerialArm, q: np.ndarray, target_pos: np.ndarray, target_rot: np.ndarray
) -> tuple[float, float, float]:
    p, R = arm.fk(q)
    ep = float(np.linalg.norm(target_pos - p))
    er = float(np.linalg.norm(rot_error(target_rot, R)))
    return ep, er, ep + 0.15 * er


def solve_ik(
    arm: SerialArm,
    target_pos: np.ndarray,
    target_rot: np.ndarray = DOWN_ROTATION,
    q0: np.ndarray | None = None,
    iters: int = 300,
    tol_pos: float = 2e-3,
    tol_rot: float = 0.02,
    step_clip: float = 0.25,
    damping: float = 0.02,
) -> tuple[np.ndarray, float, float]:
    """Damped least-squares IK with backtracking.

    A plain fixed-step DLS solver oscillates on this arm near extended
    configurations; the line search makes the utility reliable enough to be used
    for goal-pool construction and tests.  Returns ``(q, pos_err, rot_err)`` and
    never raises on unreachable targets.
    """
    q = arm.home.copy() if q0 is None else np.asarray(q0, dtype=np.float64).copy()
    q = arm.clip(q)
    target_pos = np.asarray(target_pos, dtype=np.float64)
    ep, er, cost = _pose_error(arm, q, target_pos, target_rot)
    for _ in range(iters):
        if ep < tol_pos and er < tol_rot:
            break
        p, R = arm.fk(q)
        e = np.concatenate([1.0 * (target_pos - p), 0.8 * rot_error(target_rot, R)])
        dq = damped_pinv(arm.jacobian(q), damping=damping) @ e
        m = float(np.max(np.abs(dq)))
        if m > step_clip:
            dq = dq * (step_clip / m)
        improved = False
        for alpha in (1.0, 0.5, 0.25, 0.1, 0.03):
            qn = arm.clip(q + alpha * dq)
            ep_n, er_n, cost_n = _pose_error(arm, qn, target_pos, target_rot)
            if cost_n < cost - 1e-9:
                q, ep, er, cost = qn, ep_n, er_n, cost_n
                improved = True
                break
        if not improved:
            break
    return q, ep, er


class TaskSpaceExpert:
    """Proportional task-space controller used for demonstrations and oracles."""

    def __init__(self, arm: SerialArm, cfg: ExpertConfig | None = None) -> None:
        self.arm = arm
        self.cfg = cfg or ExpertConfig()

    def command(
        self,
        q: np.ndarray,
        target_pos: np.ndarray,
        target_rot: np.ndarray = DOWN_ROTATION,
    ) -> tuple[np.ndarray, float, np.ndarray]:
        """Return ``(dq, gripper, canonical_z)`` for the current state."""
        cfg = self.cfg
        p, R = self.arm.fk(q)
        err = np.asarray(target_pos, dtype=np.float64) - p
        z = np.concatenate(
            [cfg.kp * err, cfg.kw * rot_error(np.asarray(target_rot), R)]
        ).astype(np.float64)
        dq = self.arm.twist_to_joint_velocity(q, z)
        dq = np.clip(dq, -cfg.dq_max, cfg.dq_max)
        gripper = 1.0 if float(np.linalg.norm(err)) < cfg.grip_dist else 0.0
        return dq, gripper, z

    def rollout(
        self,
        q0: np.ndarray,
        target_pos: np.ndarray,
        horizon: int,
        target_rot: np.ndarray = DOWN_ROTATION,
    ) -> dict[str, np.ndarray]:
        """Roll the expert out; returns stacked trajectories for dataset building."""
        q = np.asarray(q0, dtype=np.float64).copy()
        qs, dqs, zs, grips, ees = [], [], [], [], []
        for _ in range(horizon):
            dq, grip, z = self.command(q, target_pos, target_rot)
            qs.append(q.copy())
            dqs.append(dq)
            zs.append(z)
            grips.append(grip)
            ees.append(self.arm.fk(q)[0])
            q = self.arm.clip(q + dq)
        qs.append(q.copy())
        ees.append(self.arm.fk(q)[0])
        return {
            "q": np.asarray(qs),
            "dq": np.asarray(dqs),
            "z": np.asarray(zs),
            "gripper": np.asarray(grips, dtype=np.float64),
            "ee": np.asarray(ees),
        }
