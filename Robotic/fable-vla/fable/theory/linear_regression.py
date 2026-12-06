"""Theory: catastrophic forgetting of a linear readout under continual LoRA updates.

The whole system rests on one algebraic fact.  Consider one frozen-feature linear
layer of a VLA policy, ``f(x) = W x`` with ``x in R^d`` and ``W in R^{m x d}``, and a
task distribution ``D_t`` with square loss

    L_t(W) = E_{x ~ D_t} || W x - y_t(x) ||^2 .

Let ``Sigma_t = E[x x^T]`` and let ``W_ref`` be the weights at the end of task ``t``
(the *skill* we must protect).  Write ``D = W - W_ref`` and

    G_t = W_ref Sigma_t - E[y x^T]        (residual correlation, ``m x d``).
    G_t = Sigma_t (W_ref - W_t*)^T  when ``W_t*`` solves the normal equations.

**Theorem 1 (exact forgetting identity).**

    L_t(W) - L_t(W_ref) = tr(D Sigma_t D^T) + 2 tr(D G_t^T).

Proof.  Expand the square:
``L(W) - L(W_ref) = 2 E< W_ref x - y, D x > + E||D x||^2``.  The first term is
``2 tr(D (Sigma_t W_ref^T - E[x y^T])) = 2 tr(D G_t^T)``; the second is
``tr(D Sigma_t D^T)``.  No approximation, no stationarity assumption.  ``G_t`` is a
``m x d`` summary and ``Sigma_t`` a ``d x d`` summary: both are computed *once* at
the end of task ``t`` and cost ``O(d^2 + md)`` regardless of the number of samples.
No raw data is retained.

**Corollary 1 (stationary case, the classical bound).**  If ``W_ref`` satisfies the
normal equations (``G_t = 0``) then ``L_t(W) - L_t(W_ref) = || D Sigma_t^{1/2} ||_F^2``
exactly: catastrophic forgetting *is* the ``Sigma_t``-weighted squared distance
between the current adapter and the task-``t`` adapter.

**Theorem 2 (rank / subspace decomposition).**  Let ``Sigma_t = U Lambda U^T`` with
eigenvalues descending, ``U_k`` the top-``k`` eigenvectors and
``m_k = tr(Sigma_t) - sum_{i<=k} lambda_i``.  Then

    || D Sigma^{1/2} ||_F^2
        <= sigma_max(D)^2 * sum_{i<=k} lambda_i cos^2 theta_i(D, u_i) + m_k sigma_max(D)^2,

where ``theta_i`` are the principal angles between the row space of ``D`` and ``u_i``.
Since the row space of ``D`` has dimension ``rank(D) = r``, ``sum_{i<=k} cos^2 theta_i
<= min(k, r)``, hence

    F_t  <=  sigma_max(D)^2 * sum_{i <= min(k, r)} lambda_i  +  m_k sigma_max(D)^2 .      (1)

Equation (1) is the formal "forgetting grows with rank": the right-hand side is
monotone non-decreasing in ``r = rank(D)`` and saturates at ``r = k``, where ``k`` is
the effective rank of the *old task's* input distribution.  Rank alone, however, is
not the whole story -- the bound also carries the alignment factors
``cos^2 theta_i``, which is why FABLE tracks principal angles as a first-class
signal instead of trusting the rank.

**Theorem 3 (finite-time accumulation, the ``T^2`` shape).**  A LoRA stream applies
increments ``Delta_1, ..., Delta_T`` so that ``D = sum_j Delta_j``.  Then

    || D Sigma^{1/2} ||_F  <= sum_j || Delta_j Sigma^{1/2} ||_F
                           <= sqrt( T * sum_j || Delta_j Sigma^{1/2} ||_F^2 ),

i.e. ``F_t <= T * sum_j || Delta_j Sigma^{1/2} ||_F^2``.  This is the same
finite-time ``T^2``-flavoured accumulation as in the linear-regression continual
learning analysis of Evron et al., instantiated at the granularity of individual
optimiser steps.  FABLE's ledger evaluates the *exact* left-hand side
(Theorem 1) while the scheduler reasons with the per-step terms of the right-hand
side, which are the quantities that can be estimated before an update is committed.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Sequence

import numpy as np

from .subspace import CovarianceSketch, principal_angles

__all__ = [
    "TaskLossMoments",
    "exact_forgetting",
    "quadratic_forgetting",
    "cross_term",
    "sketch_forgetting_bound",
    "sketch_upper_bound",
    "rank_bound",
    "rank_bound_geometry",
    "truncate_rank",
    "accumulation_bound",
    "random_rank_expected_interference",
    "stationarity_defect",
    "lo_rank_factor",
]


# --------------------------------------------------------------------------------------
# Task loss moments
# --------------------------------------------------------------------------------------
@dataclass
class TaskLossMoments:
    """Everything needed to evaluate ``L_t`` at *any* future weight, data-free."""

    sigma: CovarianceSketch
    residual_corr: np.ndarray    # E[h (W_ref h - y)]: the residual correlation
    n: int = 0
    mean_loss: float = 0.0       # mean training loss at the time of recording

    def sigma_dense(self, include_residual: bool = False) -> np.ndarray:
        """Dense retained covariance ``U diag(lam) U^T`` (optionally + isotropic tail).

        Only needed by the anchor gradient, which lives on the CPU for matrices of
        size ``d^2``; the gate itself never materialises it.
        """
        S = (self.sigma.U * self.sigma.lam[None, :]) @ self.sigma.U.T
        if include_residual and self.sigma.residual_mass > 0:
            d = self.sigma.dim
            S = S + (self.sigma.residual_mass / max(d, 1)) * np.eye(d)
        return S

    def to_dict(self) -> Dict[str, object]:
        return {
            "sigma": self.sigma.to_dict(),
            "residual_corr": self.residual_corr.tolist(),
            "n": int(self.n),
            "mean_loss": float(self.mean_loss),
        }

    @classmethod
    def from_dict(cls, raw: Dict[str, object]) -> "TaskLossMoments":
        return cls(
            sigma=CovarianceSketch.from_dict(raw["sigma"]),
            residual_corr=np.asarray(raw["residual_corr"], dtype=np.float64),
            n=int(raw.get("n", 0)),
            mean_loss=float(raw.get("mean_loss", 0.0)),
        )


# --------------------------------------------------------------------------------------
# Theorem 1: exact identity
# --------------------------------------------------------------------------------------
def cross_term(D: np.ndarray, G: np.ndarray) -> float:
    """``2 tr(D G^T)`` -- the first-order term that a stationarity assumption drops."""
    return float(2.0 * np.sum(np.asarray(D, dtype=np.float64) * np.asarray(G, dtype=np.float64)))


def quadratic_forgetting(D: np.ndarray, sigma: CovarianceSketch | np.ndarray) -> float:
    """``tr(D Sigma D^T)`` exactly, from a sketch or a dense covariance."""
    D = np.asarray(D, dtype=np.float64)
    if isinstance(sigma, CovarianceSketch):
        return sigma.quadratic(D)
    sigma = np.asarray(sigma, dtype=np.float64)
    return float(np.trace(D @ sigma @ D.T))


def exact_forgetting(
    W: np.ndarray,
    W_ref: np.ndarray,
    sigma: CovarianceSketch | np.ndarray,
    G: Optional[np.ndarray] = None,
) -> float:
    """Theorem 1: ``L_t(W) - L_t(W_ref)`` -- the exact forgetting of the linear layer."""
    D = np.asarray(W, dtype=np.float64) - np.asarray(W_ref, dtype=np.float64)
    value = quadratic_forgetting(D, sigma)
    if G is not None:
        value += cross_term(D, G)
    return float(value)


def sketch_forgetting_bound(
    W: np.ndarray,
    W_ref: np.ndarray,
    sigma: CovarianceSketch,
    G: Optional[np.ndarray] = None,
    use_residual: bool = True,
) -> float:
    """Data-free *upper bound* on the forgetting, valid for any ``W_ref``.

    Uses the retained subspace exactly, bounds the discarded mass through the
    spectral norm, and adds the residual-correlation term with its absolute value
    (so the result stays an upper bound even when the cross term is negative).
    """
    D = np.asarray(W, dtype=np.float64) - np.asarray(W_ref, dtype=np.float64)
    value = sigma.quadratic(D)
    if use_residual:
        value += sigma.residual_bound(D)
    if G is not None:
        value += abs(cross_term(D, G))
    return float(value)


def sketch_upper_bound(D: np.ndarray, sigma: CovarianceSketch, G: Optional[np.ndarray] = None) -> float:
    """Same as :func:`sketch_forgetting_bound` but for a pre-computed difference ``D``."""
    value = sigma.quadratic(np.asarray(D, dtype=np.float64))
    value += sigma.residual_bound(np.asarray(D, dtype=np.float64))
    if G is not None:
        value += abs(cross_term(D, G))
    return float(value)


# --------------------------------------------------------------------------------------
# Theorem 2: rank / principal-angle bound
# --------------------------------------------------------------------------------------
def truncate_rank(D: np.ndarray, rank: int) -> np.ndarray:
    """Best rank-``rank`` approximation of ``D`` (Eckart-Young)."""
    D = np.asarray(D, dtype=np.float64)
    if rank <= 0:
        return np.zeros_like(D)
    if rank >= min(D.shape):
        return D
    U, S, Vt = np.linalg.svd(D, full_matrices=False)
    return (U[:, :rank] * S[:rank]) @ Vt[:rank]


def rank_bound(D: np.ndarray, sigma: CovarianceSketch, rank: Optional[int] = None) -> float:
    """Equation (1) evaluated for the rank-``rank`` truncation of ``D``.

    ``rank`` defaults to ``rank(D)``, in which case the returned value upper-bounds
    the interference of ``D`` itself.  When ``rank < rank(D)`` the returned value
    upper-bounds the interference of the best rank-``rank`` approximation, which is
    the quantity that matters when the scheduler restricts the update rank.
    """
    D = np.asarray(D, dtype=np.float64)
    if D.size == 0:
        return 0.0
    r_true = int(np.sum(np.linalg.svd(D, compute_uv=False) > 1e-12))
    r = r_true if rank is None else int(min(rank, r_true))
    D_r = truncate_rank(D, r)
    sigma_max_sq = float(np.linalg.norm(D_r, ord=2) ** 2)
    k = min(int(r), sigma.rank)
    mass = float(sigma.lam[:k].sum()) if k > 0 else 0.0
    return sigma_max_sq * (mass + sigma.residual_mass)


def rank_bound_geometry(D: np.ndarray, sigma: CovarianceSketch, rank: Optional[int] = None) -> float:
    """Geometry-aware version of Equation (1), much tighter than :func:`rank_bound`.

    Instead of charging the worst case ``sum_{i<=r} lambda_i`` it charges the *actual*
    alignment ``sum_i lambda_i cos^2 theta_i`` between the update's row space and the old
    task's principal directions:

        F <= sigma_max(D_r)^2 * sum_{i<=k} lambda_i ||P_{V_r} u_i||^2 + m_k sigma_max(D_r)^2 .
    """
    D = np.asarray(D, dtype=np.float64)
    if D.size == 0:
        return 0.0
    r_true = int(np.sum(np.linalg.svd(D, compute_uv=False) > 1e-12))
    r = r_true if rank is None else int(min(rank, r_true))
    if r <= 0:
        return 0.0
    U, S, Vt = np.linalg.svd(D, full_matrices=False)
    D_r = (U[:, :r] * S[:r]) @ Vt[:r]
    sigma_max_sq = float(S[0] ** 2) if r >= 1 else 0.0
    V = Vt[:r].T  # (d, r) orthonormal row space of D_r
    B = sigma.U.T @ V  # (k, r) coordinates of U's columns in V
    cos2 = np.sum(B * B, axis=1)
    aligned_mass = float(np.sum(sigma.lam * cos2))
    return sigma_max_sq * (aligned_mass + sigma.residual_mass)


def lo_rank_factor(sigma: CovarianceSketch, r: int) -> float:
    """The rank-dependent multiplier of Equation (1), normalised by ``tr(Sigma)``."""
    r = max(int(r), 0)
    k = min(r, sigma.rank)
    mass = float(sigma.lam[:k].sum()) if k > 0 else 0.0
    total = max(sigma.rank_mass + sigma.residual_mass, 1e-30)
    return mass / total


def accumulation_bound(per_step_terms: Sequence[float]) -> float:
    """Theorem 3: ``F <= T * sum_j ||Delta_j Sigma^{1/2}||_F^2``."""
    terms = np.asarray(list(per_step_terms), dtype=np.float64)
    if terms.size == 0:
        return 0.0
    return float(terms.size * terms.sum())


def random_rank_expected_interference(
    sigma: CovarianceSketch, rank: int, sigma_max_sq: float
) -> float:
    """Expected interference for a Haar-random rank-``r`` update row space.

    For a fixed unit direction ``u`` and a uniformly random ``r``-dim subspace,
    ``E||P_V u||^2 = r/d``.  Consequently ``E[F] = (r/d) * sigma_max^2 * tr(Sigma_k)``,
    the linear-in-``r`` regime of Theorem 2 before saturation at ``r = k``.
    """
    d = max(sigma.dim, 1)
    return float(min(rank / d, 1.0) * sigma_max_sq * sigma.rank_mass)


def stationarity_defect(W_ref: np.ndarray, sigma: CovarianceSketch | np.ndarray,
                        G: Optional[np.ndarray] = None) -> float:
    """Relative size of the residual-correlation term that Theorem 1 must retain.

    Returns ``||G||_F / (||W_ref Sigma^{1/2}||_F + eps)`` when ``G`` is given and the
    layer input scale is available; a value near zero means the classical
    stationarity assumption is safe for this task/layer.
    """
    if G is None:
        return 0.0
    W_ref = np.asarray(W_ref, dtype=np.float64)
    G = np.asarray(G, dtype=np.float64)
    if isinstance(sigma, CovarianceSketch):
        denom = float(np.sqrt(np.sum((sigma.project(W_ref) ** 2) * sigma.lam[None, :])))
    else:
        denom = float(np.sqrt(np.trace(W_ref @ np.asarray(sigma) @ W_ref.T)))
    return float(np.linalg.norm(G) / (denom + 1e-12))


def angle_profile(D: np.ndarray, sigma: CovarianceSketch) -> Dict[str, float]:
    """Report the quantities of Theorem 2 for a given update ``D``."""
    D = np.asarray(D, dtype=np.float64)
    if D.size == 0 or sigma.rank == 0:
        return {"max_cos2": 0.0, "mean_angle_deg": 90.0, "topk_mass_frac": 0.0}
    U, s, Vt = np.linalg.svd(D, full_matrices=False)
    r = int(np.sum(s > max(s[0], 1e-12) * 1e-6))
    V = Vt[:r].T
    angles = principal_angles(sigma.U, V)
    cos2 = np.cos(angles) ** 2
    return {
        "max_cos2": float(cos2.max()) if cos2.size else 0.0,
        "mean_angle_deg": float(np.degrees(angles).mean()) if angles.size else 90.0,
        "topk_mass_frac": lo_rank_factor(sigma, r),
    }
