"""Subspace geometry primitives used by the FABLE scheduler.

Two objects live here:

* :class:`CovarianceSketch` -- a *lossy, data-free* summary of the input
  covariance of one task at one layer.  It stores at most ``k`` eigenpairs plus
  the residual trace, hence never raw data.
* Principal-angle utilities -- the quantities that the recent literature shows
  are better forgetting predictors than the LoRA rank alone.

All linear algebra is performed in ``float64`` on the CPU: the sketches are tiny
(``d x k``) and the gate must be numerically stable, not fast, because the
result is a *certificate* over a full task stream.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import numpy as np

__all__ = [
    "CovarianceSketch",
    "StreamingMoments",
    "fit_covariance_sketch",
    "principal_angles",
    "mean_cos2",
    "subspace_drift",
    "effective_rank",
    "update_geometry",
]


# --------------------------------------------------------------------------------------
# Covariance sketch
# --------------------------------------------------------------------------------------
@dataclass
class CovarianceSketch:
    """Rank-``k`` spectral summary of ``Sigma = E[x x^T]`` (uncentred)."""

    U: np.ndarray          # (d, k) orthonormal top eigenvectors
    lam: np.ndarray        # (k,)   corresponding eigenvalues, descending
    trace: float           # total trace of Sigma
    n: int = 0             # samples used to build the sketch
    centered: bool = False

    def __post_init__(self) -> None:
        self.U = np.asarray(self.U, dtype=np.float64)
        self.lam = np.asarray(self.lam, dtype=np.float64).reshape(-1)
        if self.U.ndim != 2:
            raise ValueError("U must be 2-D")
        if self.U.shape[1] != self.lam.shape[0]:
            raise ValueError(f"U {self.U.shape} and lam {self.lam.shape} disagree")

    # -- basic properties ---------------------------------------------------------------
    @property
    def dim(self) -> int:
        return int(self.U.shape[0])

    @property
    def rank(self) -> int:
        return int(self.U.shape[1])

    @property
    def rank_mass(self) -> float:
        return float(self.lam.sum())

    @property
    def residual_mass(self) -> float:
        """Trace mass outside the retained subspace: an exact bound on what we drop."""
        return float(max(self.trace - self.rank_mass, 0.0))

    @property
    def is_exact(self) -> bool:
        return self.residual_mass <= 1e-12 * max(self.trace, 1.0)

    # -- projections ---------------------------------------------------------------------
    def project(self, D: np.ndarray) -> np.ndarray:
        """``D @ U`` -- coordinates of the rows of ``D`` in the retained subspace."""
        return np.asarray(D, dtype=np.float64) @ self.U

    def quadratic(self, D: np.ndarray) -> float:
        """Exact value of ``tr(D Sigma_k D^T)`` for the *retained* part of Sigma.

        ``Sigma_k = U diag(lam) U^T``, so this equals ``|| D Sigma_k^{1/2} ||_F^2``.
        """
        Z = self.project(D)
        return float(np.sum(Z * Z * self.lam[None, :]))

    def residual_bound(self, D: np.ndarray) -> float:
        """Upper bound on ``tr(D (Sigma - Sigma_k) D^T)`` via the spectral norm."""
        if self.residual_mass <= 0.0:
            return 0.0
        sigma_max = float(np.linalg.norm(np.asarray(D, dtype=np.float64), ord=2))
        return self.residual_mass * sigma_max**2

    def quad_with_bound(self, D: np.ndarray) -> float:
        """``D Sigma D^T`` (trace) upper-bounded without storing full Sigma."""
        return self.quadratic(D) + self.residual_bound(D)

    def scaled(self, factor: float) -> "CovarianceSketch":
        """Return a copy with the spectrum multiplied by ``factor``."""
        return CovarianceSketch(
            U=self.U.copy(),
            lam=self.lam * float(factor),
            trace=self.trace * float(factor),
            n=self.n,
            centered=self.centered,
        )

    # -- serialisation -------------------------------------------------------------------
    def to_dict(self) -> Dict[str, object]:
        return {
            "U": self.U.tolist(),
            "lam": self.lam.tolist(),
            "trace": float(self.trace),
            "n": int(self.n),
            "centered": bool(self.centered),
        }

    @classmethod
    def from_dict(cls, raw: Dict[str, object]) -> "CovarianceSketch":
        return cls(
            U=np.asarray(raw["U"], dtype=np.float64),
            lam=np.asarray(raw["lam"], dtype=np.float64),
            trace=float(raw["trace"]),
            n=int(raw.get("n", 0)),
            centered=bool(raw.get("centered", False)),
        )


def fit_covariance_sketch(
    X: np.ndarray,
    rank: int = 0,
    center: bool = False,
    eps: float = 1e-12,
) -> CovarianceSketch:
    """Build a :class:`CovarianceSketch` from features ``X`` of shape ``(n, d)``.

    ``rank <= 0`` keeps the full spectrum (exact covariance, used by default for the
    small action head).  ``rank = k`` keeps the top-``k`` eigenpairs; the residual
    trace is reported so downstream bounds stay valid.
    """
    X = np.asarray(X, dtype=np.float64)
    if X.ndim != 2:
        raise ValueError(f"X must be (n, d), got {X.shape}")
    n, d = X.shape
    if center:
        X = X - X.mean(axis=0, keepdims=True)
    # ``Sigma = X^T X / n`` -- use the Gram matrix of the smaller side.
    gram = (X.T @ X) / max(n, 1)
    gram = 0.5 * (gram + gram.T)  # symmetrise against round-off
    trace = float(np.trace(gram))
    k = d if rank <= 0 else int(min(rank, d))
    if k >= d:
        lam, U = np.linalg.eigh(gram)
        order = np.argsort(lam)[::-1]
        lam, U = lam[order], U[:, order]
    else:
        lam, U = _top_eigenpairs(gram, k)
    lam = np.clip(lam, 0.0, None)
    if lam.size and lam[0] > 0:
        U = U / np.maximum(np.linalg.norm(U, axis=0, keepdims=True), eps)
    return CovarianceSketch(U=U, lam=lam, trace=max(trace, float(lam.sum())), n=n, centered=center)


def _top_eigenpairs(gram: np.ndarray, k: int) -> Tuple[np.ndarray, np.ndarray]:
    """Top-``k`` eigenpairs of a symmetric PSD matrix (dense, ``d`` is small here)."""
    lam, U = np.linalg.eigh(gram)
    order = np.argsort(lam)[::-1][:k]
    return lam[order], U[:, order]


# --------------------------------------------------------------------------------------
# Streaming moments (no raw data kept)
# --------------------------------------------------------------------------------------
class StreamingMoments:
    """Running ``E[x]``-free accumulators for ``Sigma`` and the cross moment ``E[y x^T]``.

    Used to build a task summary at the end of a task without ever storing samples:
    memory is ``O(d^2 + m d)`` regardless of how many batches are seen.
    """

    def __init__(self, d: int, m: int) -> None:
        self.d = int(d)
        self.m = int(m)
        self.n = 0
        self.sum_xx = np.zeros((self.d, self.d), dtype=np.float64)
        self.sum_yx = np.zeros((self.m, self.d), dtype=np.float64)
        self.sum_yy = np.zeros((self.m, self.m), dtype=np.float64)

    def update(self, h: np.ndarray, y: np.ndarray) -> "StreamingMoments":
        """Accumulate a batch of inputs ``h`` ``(n, d)`` and targets ``y`` ``(n, m)``."""
        h = np.asarray(h, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64)
        if h.ndim != 2 or y.ndim != 2 or h.shape[0] != y.shape[0]:
            raise ValueError(f"bad batch shapes h={h.shape} y={y.shape}")
        n = h.shape[0]
        self.n += n
        self.sum_xx += h.T @ h
        self.sum_yx += y.T @ h
        self.sum_yy += y.T @ y
        return self

    def merge(self, other: "StreamingMoments") -> "StreamingMoments":
        if other.d != self.d or other.m != self.m:
            raise ValueError("cannot merge moments of different shapes")
        self.n += other.n
        self.sum_xx += other.sum_xx
        self.sum_yx += other.sum_yx
        self.sum_yy += other.sum_yy
        return self

    @property
    def sigma(self) -> np.ndarray:
        return self.sum_xx / max(self.n, 1)

    @property
    def cross(self) -> np.ndarray:
        """``E[y x^T]`` of shape ``(m, d)``."""
        return self.sum_yx / max(self.n, 1)

    def sketch(self, rank: int = 0) -> CovarianceSketch:
        sigma = self.sigma
        trace = float(np.trace(sigma))
        d = sigma.shape[0]
        k = d if rank <= 0 else min(int(rank), d)
        lam, U = np.linalg.eigh(0.5 * (sigma + sigma.T))
        order = np.argsort(lam)[::-1][:k]
        lam = np.clip(lam[order], 0.0, None)
        U = U[:, order]
        # Re-orthonormalise: eigh already returns orthonormal columns.
        return CovarianceSketch(U=U, lam=lam, trace=max(trace, float(lam.sum())), n=self.n)

    def to_dict(self) -> Dict[str, object]:
        return {"n": self.n, "sum_xx": self.sum_xx.tolist(), "sum_yx": self.sum_yx.tolist()}


# --------------------------------------------------------------------------------------
# Principal angles
# --------------------------------------------------------------------------------------
def principal_angles(U: np.ndarray, V: np.ndarray) -> np.ndarray:
    """Principal angles (radians) between two orthonormal bases, ascending."""
    U = np.asarray(U, dtype=np.float64)
    V = np.asarray(V, dtype=np.float64)
    if U.size == 0 or V.size == 0:
        return np.zeros(0)
    s = np.linalg.svd(U.T @ V, compute_uv=False)
    s = np.clip(s, -1.0, 1.0)
    return np.sort(np.arccos(s))


def mean_cos2(U: np.ndarray, V: np.ndarray, lam: Optional[np.ndarray] = None) -> float:
    """Energy-weighted mean of ``cos^2`` of the principal angles.

    With ``lam`` supplied, directions are weighted by the eigenvalue mass of the
    *old* task, which is what enters the forgetting bound.
    """
    U = np.asarray(U, dtype=np.float64)
    V = np.asarray(V, dtype=np.float64)
    if U.size == 0 or V.size == 0:
        return 0.0
    cos = np.clip(np.linalg.svd(U.T @ V, compute_uv=False), 0.0, 1.0)
    c2 = cos**2
    if lam is not None:
        lam = np.asarray(lam, dtype=np.float64).reshape(-1) ** 0.5
        num = float(np.sum((lam**2) * c2[: lam.size]))
        den = float(np.sum(lam**2)) or 1.0
        return num / den
    return float(c2.mean())


def subspace_drift(U_new: np.ndarray, U_old: np.ndarray) -> float:
    """Symmetric subspace distance in ``[0, 1]``: ``1 - mean cos^2``."""
    return float(1.0 - mean_cos2(U_new, U_old))


def effective_rank(D: np.ndarray) -> float:
    """Participation ratio ``(sum s^2)^2 / sum s^4`` of the singular values of ``D``."""
    s = np.linalg.svd(np.asarray(D, dtype=np.float64), compute_uv=False)
    s2 = s**2
    denom = float(np.sum(s2**2))
    if denom <= 0:
        return 0.0
    return float(np.sum(s2) ** 2 / denom)


def update_geometry(D: np.ndarray, sketch: CovarianceSketch) -> Dict[str, float]:
    """Geometric diagnostics of an update ``D`` relative to an old task's sketch.

    Returns
    -------
    dict with
        ``energy_in_old_subspace`` -- fraction of ``||D||_F^2`` landing on ``U_k``
        ``max_cos2``              -- strongest alignment between a row direction of
                                     ``D`` and the old principal subspace
        ``angle_deg``             -- mean principal angle between the row space of
                                     ``D`` and ``U_k`` (degrees)
        ``eff_rank``              -- participation ratio of the update
    """
    D = np.asarray(D, dtype=np.float64)
    fro = float(np.linalg.norm(D, "fro") ** 2)
    out = {
        "energy_in_old_subspace": 0.0,
        "max_cos2": 0.0,
        "angle_deg": 90.0,
        "eff_rank": effective_rank(D),
        "fro_norm": fro**0.5,
    }
    if fro <= 0 or D.size == 0:
        return out
    U, s, Vt = np.linalg.svd(D, full_matrices=False)
    row_space = Vt[: max(1, int(np.sum(s > s[0] * 1e-6)))].T  # (d, r_eff)
    cos = np.clip(np.linalg.svd(row_space.T @ sketch.U, compute_uv=False), 0.0, 1.0)
    out["energy_in_old_subspace"] = float(np.sum((s[: row_space.shape[1]] ** 2) * (cos**2)[: row_space.shape[1]]) / fro) if row_space.shape[1] else 0.0
    out["max_cos2"] = float(cos.max()) if cos.size else 0.0
    out["angle_deg"] = float(np.degrees(np.arccos(cos)).mean()) if cos.size else 90.0
    return out
