"""Closed-form quantities behind ``docs/THEORY.md``.

Notation (all matrices are real, ``||.||_F`` is the Frobenius norm):

* ``phi in R^d``          -- frozen VLA feature of a state
* ``Wc in R^{m x d}``     -- frozen canonical head, ``z = Wc phi`` (``m = 6``)
* ``M in R^{n x d}``      -- the ideal linear map from features to the target
                             embodiment's joint action (least-squares estimate)
* ``P in R^{n x m}``      -- learnable action projection, ``rank(P) <= r_p``
* ``BA in R^{n x d}``     -- head-level LoRA residual, ``rank(BA) <= r_l``

The hypothesis class is ``H = { P Wc + BA }``.  Two facts drive everything:

1. ``rank(P Wc + BA) <= r_p + r_l``, so Eckart-Young gives the *lower bound*
   ``err(r_p, r_l) >= sum_{i > r_p+r_l} sigma_i(M)^2``.
2. ``P Wc`` can only produce rows inside ``row(Wc)``.  The component
   ``M (I - Q)`` (``Q`` the orthogonal projector onto ``row(Wc)``) is invisible
   to the projection and must be carried by LoRA: this is the *irreducible
   LoRA floor*.

The estimator below only uses quantities that are measurable in the experiment
(features of the frozen trunk on the target demonstrations and the frozen
canonical head), so the bounds can be compared against measured error rather
than being purely asymptotic statements.
"""

from __future__ import annotations

import numpy as np

__all__ = [
    "ridge_fit",
    "whiten",
    "row_projector",
    "canonical_operator",
    "projection_fit",
    "approx_error",
    "rank_lower_bound",
    "irreducible_part",
    "lora_floor",
    "spectrum_report",
    "rademacher_term",
    "predicted_risk",
    "estimate_ideal_map",
]


def ridge_fit(X: np.ndarray, Y: np.ndarray, lam: float = 1e-3) -> np.ndarray:
    """Ridge regression ``Y ~ X M^T``; returns ``M`` with shape ``(out, in)``.

    ``X`` should already contain the bias column when a bias is wanted.
    """
    X = np.asarray(X, dtype=np.float64)
    Y = np.asarray(Y, dtype=np.float64)
    d = X.shape[1]
    A = X.T @ X + lam * np.eye(d)
    return np.linalg.solve(A, X.T @ Y).T


def row_projector(Wc: np.ndarray) -> np.ndarray:
    """Orthogonal projector onto ``row(Wc)`` (``Wc`` must have full row rank)."""
    Wc = np.asarray(Wc, dtype=np.float64)
    G = Wc @ Wc.T
    return Wc.T @ np.linalg.inv(G) @ Wc


def canonical_operator(M: np.ndarray, Wc: np.ndarray) -> np.ndarray:
    """``N = M Wc^T (Wc Wc^T)^{-1}``: ``M`` expressed in canonical coordinates.

    ``N`` is the least-squares map from ``z`` to the target action, i.e. the
    state-averaged embodiment operator in the canonical basis.  Its spectrum is
    what a rank-``r_p`` projection can absorb.
    """
    M = np.asarray(M, dtype=np.float64)
    Wc = np.asarray(Wc, dtype=np.float64)
    return M @ Wc.T @ np.linalg.inv(Wc @ Wc.T)


def projection_fit(M: np.ndarray, Wc: np.ndarray, rp: int) -> np.ndarray:
    """Best rank-``rp`` ``P`` (truncated SVD of ``N``), shape ``(n, m)``."""
    N = canonical_operator(M, Wc)
    if rp <= 0:
        return np.zeros_like(N)
    U, S, Vt = np.linalg.svd(N, full_matrices=False)
    r = min(int(rp), len(S))
    return (U[:, :r] * S[:r]) @ Vt[:r, :]


def approx_error(M: np.ndarray, Wc: np.ndarray, rp: int, rl: int) -> float:
    """Best approximation error ``min ||M - P Wc - BA||_F^2`` for the class.

    For fixed ``P`` the optimal rank-``rl`` ``BA`` is the truncated SVD of the
    residual, so the value is ``sum_{i>rl} sigma_i(M - P Wc)^2``.
    """
    R = np.asarray(M, dtype=np.float64) - projection_fit(M, Wc, rp) @ np.asarray(Wc, dtype=np.float64)
    s = np.linalg.svd(R, compute_uv=False)
    return float(np.sum(s[rl:] ** 2))


def rank_lower_bound(M: np.ndarray, rp: int, rl: int) -> float:
    """Theorem 1: no member of the class can beat the tail of ``M`` itself."""
    s = np.linalg.svd(np.asarray(M, dtype=np.float64), compute_uv=False)
    return float(np.sum(s[int(rp) + int(rl):] ** 2))


def irreducible_part(M: np.ndarray, Wc: np.ndarray) -> float:
    """``||M (I - Q)||_F^2``: the part no projection can ever represent."""
    Q = row_projector(Wc)
    R = np.asarray(M, dtype=np.float64) @ (np.eye(Q.shape[0]) - Q)
    return float(np.sum(R * R))


def lora_floor(M: np.ndarray, Wc: np.ndarray, rl: int) -> float:
    """Residual after an *unconstrained* projection: only ``M (I-Q)`` is left.

    This is the floor of the ``(r_p, r_l)`` frontier as ``r_p -> inf``.
    """
    Q = row_projector(Wc)
    M = np.asarray(M, dtype=np.float64)
    R = M @ (np.eye(Q.shape[0]) - Q)
    s = np.linalg.svd(R, compute_uv=False)
    return float(np.sum(s[int(rl):] ** 2))


def spectrum_report(M: np.ndarray, Wc: np.ndarray) -> dict:
    """All spectra and derived constants used by the figures and the report."""
    M = np.asarray(M, dtype=np.float64)
    Wc = np.asarray(Wc, dtype=np.float64)
    Q = row_projector(Wc)
    perp = M @ (np.eye(Q.shape[0]) - Q)
    N = canonical_operator(M, Wc)
    sM = np.linalg.svd(M, compute_uv=False)
    sN = np.linalg.svd(N, compute_uv=False)
    sP = np.linalg.svd(perp, compute_uv=False)
    return {
        "sigma_M": sM.tolist(),
        "sigma_N": sN.tolist(),
        "sigma_perp": sP.tolist(),
        "energy_M": float(np.sum(sM**2)),
        "energy_perp": float(np.sum(sP**2)),
        "energy_perp_frac": float(np.sum(sP**2) / max(np.sum(sM**2), 1e-12)),
        "rank_M_99": int(np.searchsorted(np.cumsum(sM**2) / max(np.sum(sM**2), 1e-12), 0.99) + 1),
        "rank_N_99": int(np.searchsorted(np.cumsum(sN**2) / max(np.sum(sN**2), 1e-12), 0.99) + 1),
        "rank_perp_99": int(np.searchsorted(np.cumsum(sP**2) / max(np.sum(sP**2), 1e-12), 0.99) + 1)
        if sP.size
        else 0,
        "dim_feature": int(M.shape[1]),
        "dim_canonical": int(Wc.shape[0]),
        "dim_action": int(M.shape[0]),
    }


def rademacher_term(
    n_samples: int,
    b_phi: float,
    norm_P: float,
    norm_Wc: float,
    norm_BA: float,
    loss_bound: float,
    delta: float = 0.05,
) -> float:
    """Generalisation term of Theorem 3.

    For the Frobenius-ball linear class, ``R_n <= b_phi (||P|| ||Wc|| +
    ||BA||) / sqrt(n)``; the bound follows from a standard Rademacher argument:

    ``R(h) <= R_hat(h) + 4 L R_n + L sqrt(log(1/delta) / (2n))``.
    """
    Rn = b_phi * (norm_P * norm_Wc + norm_BA) / np.sqrt(max(n_samples, 1))
    return float(4.0 * loss_bound * Rn + loss_bound * np.sqrt(np.log(1.0 / delta) / (2.0 * max(n_samples, 1))))


def predicted_risk(
    M: np.ndarray,
    Wc: np.ndarray,
    rp: int,
    rl: int,
    n_samples: int,
    b_phi: float = 1.0,
    norm_P: float | None = None,
    norm_BA: float | None = None,
    loss_bound: float = 1.0,
    delta: float = 0.05,
) -> dict:
    """Approximation + estimation decomposition for one ``(r_p, r_l)`` cell."""
    N = canonical_operator(M, Wc)
    sN = np.linalg.svd(N, compute_uv=False)
    if norm_P is None:
        norm_P = float(np.sqrt(np.sum(sN[: min(rp, len(sN))] ** 2)))
    if norm_BA is None:
        R = np.asarray(M, dtype=np.float64) - projection_fit(M, Wc, rp) @ np.asarray(Wc)
        sR = np.linalg.svd(R, compute_uv=False)
        norm_BA = float(np.sqrt(np.sum(sR[: min(rl, len(sR))] ** 2)))
    err = approx_error(M, Wc, rp, rl)
    gen = rademacher_term(
        n_samples, b_phi, norm_P, float(np.linalg.norm(Wc, 2)), norm_BA, loss_bound, delta
    )
    return {"approx": err, "generalization": gen, "total": err + gen}


def estimate_ideal_map(
    phi: np.ndarray, actions: np.ndarray, lam: float = 1e-2
) -> np.ndarray:
    """Least-squares estimate of ``M`` from frozen features to actions.

    A bias column is appended so that the affine canonical head
    ``z = Wc phi + b`` is handled exactly by the same linear algebra.
    """
    phi = np.asarray(phi, dtype=np.float64)
    actions = np.asarray(actions, dtype=np.float64)
    X = np.concatenate([phi, np.ones((phi.shape[0], 1))], axis=1)
    return ridge_fit(X, actions, lam=lam)


def whiten(M: np.ndarray, Wc: np.ndarray, Sigma: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Map the *parameter-space* error to the *data-weighted* error.

    For features with second moment ``Sigma``, the expected squared action error
    of a linear map ``E`` is ``tr(E Sigma E^T) = ||E L||_F^2`` with ``L`` the
    Cholesky factor of ``Sigma``.  Passing ``M L`` and ``Wc L`` to
    :func:`approx_error` therefore yields exactly the data-weighted error, and
    ``sqrt(err / n_dims)`` is comparable to a per-dimension RMSE.
    """
    Sigma = np.asarray(Sigma, dtype=np.float64)
    Sigma = 0.5 * (Sigma + Sigma.T)
    # The design matrix is rank deficient by construction (the augmented bias
    # column is constant, and CI runs may have fewer samples than features), so
    # use a clipped eigendecomposition rather than a Cholesky factor.
    w, V = np.linalg.eigh(Sigma)
    floor = max(float(w.max()), 1.0) * 1e-10
    w = np.clip(w, floor, None)
    L = V @ np.diag(np.sqrt(w))
    return np.asarray(M) @ L, np.asarray(Wc) @ L
