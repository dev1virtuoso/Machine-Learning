"""Linear-algebra primitives used by the sheaf and geometry layers.

Everything here is numpy-only.  The module is intentionally dependency-free so
that the *analytical* part of SheafScope has no heavy requirements: installing
``sheafscope`` pulls in numpy and nothing else.

Numerical policy
----------------
* All routines return ``float64`` unless the input is ``float32`` and the
  operation is a pure elementwise transform (to preserve memory).
* Degenerate inputs raise :class:`NumericalError` instead of returning NaNs.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np

from sheafscope.core.errors import NumericalError

_EPS = 1e-12


def softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    """Numerically stable softmax."""
    x = np.asarray(x, dtype=np.float64)
    x_max = np.max(x, axis=axis, keepdims=True)
    e = np.exp(x - x_max)
    return e / np.sum(e, axis=axis, keepdims=True)


def normalize(x: np.ndarray, axis: int = -1, eps: float = 1e-12) -> np.ndarray:
    """L2-normalise along ``axis``; zero vectors are left as zeros."""
    norm = np.linalg.norm(x, axis=axis, keepdims=True)
    return x / np.maximum(norm, eps)


def orthogonal_procrustes(source: np.ndarray, target: np.ndarray) -> np.ndarray:
    """Best orthogonal map ``R`` minimising ``||source @ R - target||_F``.

    Both arrays must have shape ``(n, d)`` with matching ``n``.  If ``d``
    differs, the maps act on the smaller dimension and pad with zeros, which is
    used to align stalks of unequal dimension.

    The returned matrix is orthogonal (``R @ R.T == I``), hence a *metric
    isometry* for every metric on the stalk.  This is exactly the property
    required by axiom A4 of the meaning-space axiomatisation.
    """
    a = np.asarray(source, dtype=np.float64)
    b = np.asarray(target, dtype=np.float64)
    if a.ndim != 2 or b.ndim != 2:
        raise ValueError("procrustes expects 2-D arrays")
    if a.shape[0] != b.shape[0]:
        raise ValueError(f"row count mismatch: {a.shape[0]} vs {b.shape[0]}")
    d_in, d_out = a.shape[1], b.shape[1]
    d = min(d_in, d_out)
    a = a[:, :d]
    b = b[:, :d]
    # Handle tiny / degenerate point clouds: fall back to identity.
    if a.shape[0] < 2 or np.linalg.norm(a) < _EPS or np.linalg.norm(b) < _EPS:
        r = np.eye(d)
    else:
        u, _, vt = np.linalg.svd(a.T @ b, full_matrices=False)
        r = u @ vt
        if r.shape != (d, d):  # pragma: no cover - SVD guarantees this
            r = np.eye(d)
    if d_in == d_out:
        return r
    out = np.zeros((d_in, d_out))
    out[:d, :d] = r
    return out


def project_pca(
    x: np.ndarray, dim: int, *, seed: int = 0, whiten: bool = False, center: bool = False
) -> tuple[np.ndarray, np.ndarray, float]:
    """Data-dependent orthogonal projection to ``dim`` dimensions.

    Returns ``(projector, mean, captured_variance_ratio)`` where ``projector``
    has shape ``(dim, d)``.

    **The projection is linear**: by default it does *not* subtract the mean.
    This matters for the sheaf layer.  A global section is a family of vectors
    that are equal node-to-node; an affine map would send every global section
    to a different vector family (the mean is removed twice, once per node),
    destroying the very fixed points the theory is about.  A linear projection
    sends global sections to global sections, which is required by axioms A2/A3.

    The projector is orthonormal (``P P^T = I``) unless ``whiten`` is set, so it
    is metric-nonexpansive: ``||P v|| <= ||v||``.

    ``center=True`` is available for generic dimensionality reduction but must
    not be used to build sheaf stalks.
    """
    x = np.asarray(x, dtype=np.float64)
    if x.ndim != 2:
        raise ValueError("project_pca expects a 2-D array")
    n, d = x.shape
    dim = max(1, min(dim, d))
    mean = x.mean(axis=0) if center and n else np.zeros(d)
    if dim >= d:
        return np.eye(d), mean, 1.0
    if n < 2:
        rng = np.random.default_rng(seed)
        q, _ = np.linalg.qr(rng.standard_normal((d, dim)))
        return q.T, mean, 0.0
    centered = x - mean
    # The economy SVD of an (n, d) matrix costs O(n^2 d), which is cheap when
    # n is the number of contexts (dozens) even if d is thousands.
    if n <= d:
        _, s, vt = np.linalg.svd(centered, full_matrices=False)
        proj = vt[:dim]
        total = float(np.sum(s**2)) or _EPS
        quality = float(np.sum(s[:dim] ** 2) / total)
    elif d <= 2048:
        _, s, vt = np.linalg.svd(centered, full_matrices=False)
        proj = vt[:dim]
        total = float(np.sum(s**2)) or _EPS
        quality = float(np.sum(s[:dim] ** 2) / total)
    else:
        cov = centered.T @ centered / max(1, n - 1)
        evals, evecs = np.linalg.eigh(cov)
        order = np.argsort(evals)[::-1][:dim]
        proj = evecs[:, order].T
        total = float(np.sum(np.maximum(evals, 0.0))) or _EPS
        quality = float(np.sum(np.maximum(evals[order], 0.0)) / total)
    if whiten:
        scale = np.sqrt(max(quality, _EPS))
        proj = proj / scale
    return proj, mean, quality


def project_jl(d: int, dim: int, *, seed: int = 0) -> np.ndarray:
    """Seeded Gaussian Johnson--Lindenstrauss projection, shape ``(dim, d)``.

    For ``dim >= 8 ln(n) / eps^2`` the map preserves squared norms of ``n``
    vectors within a factor ``1 +- eps`` with high probability.  Because the
    sheaf energy is a sum of squared differences of stalk values, this gives an
    explicit distortion bound on the coherence energy.
    """
    rng = np.random.default_rng(seed)
    p = rng.standard_normal((dim, d)) / np.sqrt(dim)
    return p


def jl_epsilon(dim: int, n_points: int) -> float:
    """Distortion ``eps`` provable for this embedding size (JL lemma, loose form)."""
    if dim <= 0:
        return float("inf")
    return float(np.sqrt(8.0 * np.log(max(n_points, 2)) / dim))


def pava(y: np.ndarray, w: np.ndarray | None = None) -> np.ndarray:
    """Pool-adjacent-violators isotonic regression (non-decreasing fit).

    Used to fit monotone score calibrators without scikit-learn.
    """
    y = np.asarray(y, dtype=np.float64).ravel()
    n = y.size
    if n == 0:
        return y.copy()
    w = np.ones(n) if w is None else np.asarray(w, dtype=np.float64).ravel()
    if w.shape != y.shape:
        raise ValueError("weights must match y")
    values = y.copy().astype(np.float64)
    weights = w.copy()
    idx = np.arange(n)
    # Block merge: each block stores (sum_wy, sum_w, start, end).
    blocks: list[list[float]] = [[values[i] * weights[i], weights[i], i, i] for i in range(n)]
    merged: list[list[float]] = []
    for blk in blocks:
        merged.append(blk)
        while len(merged) > 1:
            prev_mean = merged[-2][0] / merged[-2][1]
            cur_mean = merged[-1][0] / merged[-1][1]
            if prev_mean <= cur_mean:
                break
            b = merged.pop()
            a = merged.pop()
            merged.append([a[0] + b[0], a[1] + b[1], a[2], b[3]])
    out = np.empty(n)
    for swy, sw, start, end in merged:
        out[int(start) : int(end) + 1] = swy / max(sw, _EPS)
    del idx
    return out


def stable_rank(singular_values: np.ndarray) -> float:
    """Stable rank ``||A||_F^2 / ||A||_2^2`` of a spectrum."""
    s = np.asarray(singular_values, dtype=np.float64) ** 2
    denom = float(np.max(s)) if s.size else 0.0
    return float(np.sum(s) / denom) if denom > _EPS else 0.0


def participation_ratio(weights: np.ndarray) -> float:
    """``(sum w)^2 / sum w^2`` -- effective number of active components."""
    w = np.asarray(weights, dtype=np.float64).ravel()
    if w.size == 0:
        return 0.0
    s1 = float(np.sum(w))
    s2 = float(np.sum(w * w))
    return (s1 * s1) / s2 if s2 > _EPS else 0.0


def sym_eigh(matrix: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Symmetric eigendecomposition with a tiny jitter for numerical PD-ness."""
    m = np.asarray(matrix, dtype=np.float64)
    if m.ndim != 2 or m.shape[0] != m.shape[1]:
        raise ValueError("sym_eigh expects a square matrix")
    if not np.all(np.isfinite(m)):
        raise NumericalError("non-finite entries in matrix passed to symmetric eigensolver")
    m = 0.5 * (m + m.T)
    try:
        evals, evecs = np.linalg.eigh(m)
    except np.linalg.LinAlgError as exc:  # pragma: no cover - LAPACK failure
        raise NumericalError(f"eigendecomposition failed: {exc}") from exc
    order = np.argsort(evals)
    return evals[order], evecs[:, order]


def safe_inverse(matrix: np.ndarray, *, rcond: float = 1e-10) -> np.ndarray:
    """Pseudo-inverse with an explicit conditioning cut-off."""
    return np.linalg.pinv(np.atleast_2d(matrix), rcond=rcond)


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Row-wise cosine similarity between two ``(n, d)`` arrays."""
    a = normalize(np.asarray(a, dtype=np.float64))
    b = normalize(np.asarray(b, dtype=np.float64))
    return np.sum(a * b, axis=-1)


def pairwise_cosine(a: np.ndarray, b: np.ndarray | None = None) -> np.ndarray:
    a = normalize(np.asarray(a, dtype=np.float64))
    b = a if b is None else normalize(np.asarray(b, dtype=np.float64))
    return a @ b.T


def top_k_transport(p: np.ndarray, q: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
    """Restrict two dense distributions to their union top-k support."""
    p = np.asarray(p, dtype=np.float64).ravel()
    q = np.asarray(q, dtype=np.float64).ravel()
    if p.shape != q.shape:
        raise ValueError("distributions must have the same support")
    support = np.union1d(np.argsort(p)[::-1][:k], np.argsort(q)[::-1][:k])
    pp = np.zeros(p.size)
    qq = np.zeros(q.size)
    pp[support] = p[support]
    qq[support] = q[support]
    return pp / max(pp.sum(), _EPS), qq / max(qq.sum(), _EPS)


@dataclass(frozen=True)
class WeightedBasis:
    """A weighted inner product ``<x, y>_G = x^T G y`` on a stalk.

    ``G`` is the Fisher information matrix in the coordinates used by the
    sections; ``whiten`` maps to coordinates where the metric is Euclidean.
    """

    gram: np.ndarray

    def __post_init__(self) -> None:
        g = np.asarray(self.gram, dtype=np.float64)
        if g.ndim != 2 or g.shape[0] != g.shape[1]:
            raise ValueError("gram matrix must be square")
        object.__setattr__(self, "gram", g)

    @property
    def dim(self) -> int:
        return self.gram.shape[0]

    def whiten(self, x: np.ndarray) -> np.ndarray:
        """Map to Euclidean coordinates: ``G = L L^T``, return ``L^{-1} x``."""
        evals, evecs = sym_eigh(self.gram)
        evals = np.maximum(evals, 1e-12)
        return (evecs / np.sqrt(evals)) @ (evecs.T @ np.asarray(x, dtype=np.float64))

    def norm(self, x: np.ndarray) -> float:
        x = np.asarray(x, dtype=np.float64)
        return float(np.sqrt(max(0.0, x @ self.gram @ x)))

    def dist2(self, x: np.ndarray, y: np.ndarray) -> float:
        d = np.asarray(x, dtype=np.float64) - np.asarray(y, dtype=np.float64)
        return float(max(0.0, d @ self.gram @ d))


def stacked_norm(blocks: Sequence[np.ndarray]) -> float:
    return float(np.sqrt(sum(float(np.sum(np.asarray(b) ** 2)) for b in blocks)))
