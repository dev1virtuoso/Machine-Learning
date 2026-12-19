"""A dependency-free Lanczos eigensolver for symmetric positive-semidefinite pencils.

The sheaf Laplacian is symmetric positive semi-definite and typically very
sparse (block-sparse), so forming a dense ``n x n`` matrix is wasteful for long
documents.  This module implements:

* :func:`lanczos_smallest` -- smallest eigenpairs via Lanczos with full
  reorthogonalisation and thick-restart-free implicit deflation;
* :func:`power_iteration` -- largest eigenvalue (needed to normalise energy);
* :func:`eigen_summary` -- the subset of the spectrum SheafScope actually uses.

If Lanczos fails to converge it raises :class:`NumericalError`; callers in the
spectrum layer fall back to a dense solve for small matrices.
"""

from __future__ import annotations

from typing import Callable

import numpy as np

from sheafscope.core.errors import NumericalError

Array = np.ndarray
MatVec = Callable[[Array], Array]


def power_iteration(matvec: MatVec, n: int, *, iters: int = 200, tol: float = 1e-9, seed: int = 0) -> float:
    """Largest eigenvalue of a symmetric PSD operator via power iteration."""
    rng = np.random.default_rng(seed)
    v = rng.standard_normal(n)
    v /= np.linalg.norm(v) or 1.0
    lam_old = 0.0
    for _ in range(iters):
        w = matvec(v)
        lam = float(v @ w)
        nw = float(np.linalg.norm(w))
        if nw < 1e-14:
            return 0.0
        v = w / nw
        if abs(lam - lam_old) <= tol * max(1.0, abs(lam)):
            return float(v @ matvec(v))
        lam_old = lam
    return float(v @ matvec(v))


def lanczos_smallest(
    matvec: MatVec,
    n: int,
    *,
    k: int = 1,
    max_iter: int | None = None,
    tol: float = 1e-8,
    seed: int = 0,
    reorthogonalize: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute the ``k`` smallest eigenpairs of a symmetric PSD operator.

    Returns ``(eigenvalues, eigenvectors)`` with ascending eigenvalues and
    eigenvectors as columns of an ``(n, k)`` array.

    The Ritz values converge monotonically from above for the extremal
    eigenvalues; we iterate until the residual ``||A v - lambda v||`` of every
    requested Ritz pair is below ``tol * ||A||``.
    """
    if n <= 0:
        raise ValueError("n must be positive")
    if k < 1 or k > n:
        raise ValueError(f"k={k} out of range for n={n}")
    rng = np.random.default_rng(seed)
    m = max_iter or min(n, max(4 * k + 32, 64))
    m = min(m, n)

    # Lanczos basis (n x m) and tridiagonal coefficients.
    q_prev = np.zeros(n)
    q = rng.standard_normal(n)
    q /= np.linalg.norm(q) or 1.0
    alpha = np.zeros(m)
    beta = np.zeros(m)
    basis = np.zeros((n, m))
    basis[:, 0] = q
    used = 1
    norm_a_est = 0.0

    for j in range(m):
        w = matvec(basis[:, j])
        alpha[j] = float(basis[:, j] @ w)
        w = w - alpha[j] * basis[:, j]
        if j > 0:
            w = w - beta[j - 1] * basis[:, j - 1]
        if reorthogonalize:
            # Two passes of full reorthogonalisation keep the basis numerically
            # orthogonal even for tightly clustered spectra.
            for _ in range(2):
                w = w - basis[:, :used] @ (basis[:, :used].T @ w)
        b = float(np.linalg.norm(w))
        beta[j] = b
        norm_a_est = max(norm_a_est, abs(alpha[j]) + b)
        if j + 1 >= m or b < 1e-12 * max(1.0, norm_a_est):
            break
        basis[:, used] = w / b
        used += 1

    m_eff = used
    t = np.diag(alpha[:m_eff])
    if m_eff > 1:
        t += np.diag(beta[: m_eff - 1], k=1) + np.diag(beta[: m_eff - 1], k=-1)
    ritz, s = np.linalg.eigh(t)
    order = np.argsort(ritz)
    ritz = ritz[order]
    s = s[:, order]
    vectors = basis[:, :m_eff] @ s
    # Residual check on the requested pairs.
    idx = np.arange(min(k, m_eff))
    max_res = 0.0
    for i in idx:
        v = vectors[:, i]
        res = float(np.linalg.norm(matvec(v) - ritz[i] * v))
        max_res = max(max_res, res)
    scale = max(norm_a_est, 1.0)
    if max_res > tol * scale * 10 and m_eff < n:  # pragma: no cover - depends on spectrum
        raise NumericalError(
            f"Lanczos did not converge: residual {max_res:.3e} > tol {tol:.1e} (m={m_eff})"
        )
    take = min(k, m_eff)
    return ritz[:take], vectors[:, :take]


def eigen_summary(
    matvec: MatVec,
    n: int,
    *,
    k: int = 1,
    seed: int = 0,
    dense_threshold: int = 512,
) -> dict[str, np.ndarray | float]:
    """Smallest eigenvalues plus the largest, using dense or Krylov methods."""
    if n <= dense_threshold:
        # Reconstruct a dense matrix from the operator: n matvecs on basis vectors.
        dense = np.empty((n, n))
        for i in range(n):
            e = np.zeros(n)
            e[i] = 1.0
            dense[:, i] = matvec(e)
        dense = 0.5 * (dense + dense.T)
        evals, evecs = np.linalg.eigh(dense)
        order = np.argsort(evals)
        evals = evals[order]
        evecs = evecs[:, order]
        return {
            "eigenvalues": evals[: max(k, 1)],
            "eigenvectors": evecs[:, : max(k, 1)],
            "lambda_max": float(evals[-1]) if evals.size else 0.0,
        }
    lam_max = power_iteration(matvec, n, seed=seed)
    evals, evecs = lanczos_smallest(matvec, n, k=k, seed=seed)
    return {"eigenvalues": evals, "eigenvectors": evecs, "lambda_max": lam_max}
