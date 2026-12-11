"""Analytic projection baselines.

The zero-learning baseline of the paper is the rank-``r_p`` truncation of the
home-pose inverse Jacobian,

.. math:: P = \\operatorname{TSVD}_{r_p}\\big(J^\\dagger(q_{home})\\big),

which maps the canonical 6-D end-effector twist into joint space.  On the
abstract arms this is a rank-6 analytic map; on OpenArm it is computed from the
MUJOCO Jacobian at the arm's home pose (real link lengths, real joint axes).
"""

from __future__ import annotations

import numpy as np

from .sim.kinematics import damped_pinv

__all__ = ["home_jacobian_pinv", "truncated_projection", "rank_of"]


def home_jacobian_pinv(arm) -> np.ndarray:
    """Damped pseudo-inverse of the home-pose geometric Jacobian (6, n)."""
    return damped_pinv(arm.jacobian(arm.home), getattr(arm, "damping", 0.05))


def truncated_projection(J_pinv: np.ndarray, rank: int) -> np.ndarray:
    """Best rank-``rank`` approximation of ``J_pinv`` (SVD truncation)."""
    J_pinv = np.asarray(J_pinv, dtype=np.float64)
    rank = int(rank)
    if rank <= 0:
        return np.zeros_like(J_pinv)
    U, S, Vt = np.linalg.svd(J_pinv, full_matrices=False)
    r = min(rank, len(S))
    return (U[:, :r] * S[:r]) @ Vt[:r, :]


def rank_of(matrix: np.ndarray, tol: float = 1e-9) -> int:
    s = np.linalg.svd(np.asarray(matrix, dtype=np.float64), compute_uv=False)
    if s.size == 0:
        return 0
    return int(np.sum(s > tol * max(s[0], 1e-12)))
