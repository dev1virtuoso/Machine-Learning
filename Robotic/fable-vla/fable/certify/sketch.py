"""Bounded-gap spectral sketches of a frozen action head's input covariance.

This is the *deployment* counterpart of :mod:`fable.theory.subspace`.  The theory
package may materialise a dense ``d x d`` covariance (the action head of the proxy
VLA is small).  A real VLA head has ``d = 4096``; a dense covariance is 128 MB per
(task, layer) and cannot be stored on a robot.  This module builds a rank-``k``
spectral summary from a stream of feature batches while never materialising a
``d x d`` matrix.

What is guaranteed (mathematically, in float64)
-----------------------------------------------
Let ``Sigma = E[h h^T]`` (uncentred) be the *measured* second moment of the feature
stream that was actually fed to :class:`SpectrumFitter`, and let the sketch store
orthonormal ``U (d, k)``, non-negative ``lam (k,)``, the exact ``trace = tr(Sigma)``
and a non-negative ``quantization_slack``.  Define the sketched model

    Sigma_hat = U diag(lam) U^T + residual_mass * I,      (*)

    residual_mass = trace - sum(lam) + quantization_slack >= 0.

Then for every matrix ``D`` (of matching ``d``):

1. ``quadratic(D) = tr(D U diag(lam) U^T D^T)`` is *exact* for the retained part;
2. ``residual_bound(D) = residual_mass * ||D||_2^2`` is a **true upper bound** on
   ``tr(D (Sigma_hat - U diag(lam) U^T) D^T)``;
3. consequently ``upper(D, G) = quadratic + residual_bound + |cross(D, G)|`` is a
   true upper bound on ``tr(D Sigma_hat D^T) + 2 tr(D G^T)`` for the model (*), and
   hence on the model-relative forgetting.  The *gap* ``upper - pred`` is therefore
   a valid certificate gap **with respect to the sketch's own spectral model**.

When the sketch is *exact* (``k = d``, full-rank fit, ``storage_dtype="float64"``)
the model (*) is exactly the empirical ``Sigma``, so the inequality holds against
the empirical covariance, not just against a model.

Construction
------------
``SpectrumFitter`` uses a **randomized range finder with a seeded orthonormal
projection**: ``R`` is the ``Q`` factor of the QR of a seeded Gaussian, hence
``R^T R = I_r``.  It accumulates only

    A = sum_batches h^T (h R)        (d x r)
    trace = sum_batches ||h||_F^2    (scalar)
    n     = number of samples

and at :meth:`SpectrumFitter.finalize` performs a QR of ``A`` plus a *small*
``r x r`` spectral decomposition, mapping the eigenvectors back to ``d`` dimensions.
Choosing ``R`` orthonormal is deliberate: with ``r = d`` it is an orthogonal change
of basis, so ``A = n Sigma R`` has exactly the eigenvectors of ``Sigma`` and exactly
``n`` times its eigenvalues -- the fitted sketch then equals an exact ``eigh``
(asserted in the tests, subspace angle ~ 1e-7 degrees).

For ``r < d`` the left singular vector ``u_j`` of ``A`` satisfies
``s_j / n = lambda_j ||P_R u_j||`` in the ideal (exact-eigenvector) case, and for a
seeded *orthonormal* ``R`` the expected attenuation is
``E ||P_R u||^2 = r / d``.  ``finalize`` divides by ``sqrt(r/d)`` to undo that
first-order attenuation.  This is a moment-matching correction, **not** a certified
estimator: it is accurate to a few percent in the tests, the retained mass is always
clipped to stay below the exact trace, and every bound that omits a certified tail is
therefore conservative in *mass* -- but the retained *directions* are only
approximate.  The resulting bound is empirically conservative for random and
adversarial ``D`` across the spectra used in the tests; it is not a theorem.

What is explicitly NOT claimed
------------------------------
* The model (*) is not proved to dominate the *population* covariance ``Sigma_pop``
  of the deployment distribution.  With ``r < d`` a random projection can miss a
  direction that carries population mass, and no ``d^2``-free routine can certify
  that gap.  The sketch gap is a valid upper bound on the *registered/measured*
  distribution's forgetting **relative to the fitted model**; giving deployment
  coverage is the job of the conformal tier (itself assumption-laden).
* With ``projection_rank < dim`` the retained eigenvalues/directions come from a
  randomized range finder and are *approximate*; the bound is then empirically
  conservative (validated in the tests over several spectra and adversarial ``D``)
  but not certified.  Certified-against-empirical-``Sigma`` bounds require
  ``projection_rank == dim`` (or :func:`exact_sketch_from_covariance`).
* The eigenvalue estimates for ``r < d`` are biased (downwards in mass) and are not
  consistent estimators of ``Sigma``'s spectrum; they are a summary, not an estimate
  with a confidence interval.
* ``quantization_slack`` bounds the *trace-norm* perturbation caused by storing the
  sketch at reduced precision.  It does not bound loss of information about
  ``Sigma`` beyond that perturbation; it only keeps the reported upper bound valid
  after the fp16 round trip.
* No claim is made about the loss of a *nonlinear* network or of more than one
  adapted layer: the identity guarded here is the linear-head identity of
  :mod:`fable.theory.linear_regression`.

Numerical conventions
---------------------
Everything user-visible is ``float64``.  Sampling uses ``np.random.default_rng(seed)``
(no global RNG state) and construction is deterministic given ``(seed, data)``.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, replace
from typing import Any, Dict, Optional, Tuple

import numpy as np

__all__ = [
    "Prediction",
    "SpectralSketch",
    "SpectrumFitter",
    "exact_sketch_from_covariance",
    "estimate_storage_bytes",
]


# --------------------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------------------
_DTYPE_BYTES = {"float16": 2, "float32": 4, "float64": 8}
_TRACE_BYTES = 8  # the exact trace scalar is stored in float64 even at fp16 sketch precision


def _dtype_bytes(dtype: str) -> int:
    key = str(dtype).replace("np.", "")
    if key not in _DTYPE_BYTES:
        raise ValueError(
            f"unsupported storage_dtype {dtype!r}; expected one of {sorted(_DTYPE_BYTES)}"
        )
    return _DTYPE_BYTES[key]


def _as_batch(D: Any, dim: int, name: str = "D") -> np.ndarray:
    """Normalise ``D`` to a finite ``(m, d)`` float64 matrix."""
    arr = np.asarray(D, dtype=np.float64)
    if arr.ndim == 1:
        if arr.size != dim:
            raise ValueError(f"{name} has shape {arr.shape}, expected ({dim},)")
        arr = arr.reshape(1, dim)
    elif arr.ndim != 2:
        raise ValueError(f"{name} must be (m, {dim}) or ({dim},), got {arr.shape}")
    if arr.shape[1] != dim:
        raise ValueError(f"{name} has {arr.shape[1]} columns, sketch dim is {dim}")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} contains non-finite values")
    return arr


def _random_orthonormal(dim: int, rank: int, seed: int) -> np.ndarray:
    """Seeded Haar-random orthonormal basis ``(dim, rank)`` (QR of a Gaussian)."""
    dim = int(dim)
    rank = int(rank)
    if dim <= 0 or rank <= 0:
        return np.zeros((max(dim, 0), 0), dtype=np.float64)
    rng = np.random.default_rng(int(seed))
    # Column count is float64; the QR sign convention is fixed explicitly below so
    # that two runs (and two platforms) agree.
    g = rng.standard_normal((dim, rank))
    q, r = np.linalg.qr(g)
    diag = np.diag(r)
    signs = np.where(diag < 0.0, -1.0, 1.0)
    signs[diag == 0.0] = 1.0
    return np.ascontiguousarray(q * signs[None, :], dtype=np.float64)


def _sign_fix_columns(mat: np.ndarray) -> np.ndarray:
    """Deterministically fix the sign of each column (largest-|entry| positive)."""
    out = np.array(mat, dtype=np.float64, copy=True)
    if out.size == 0:
        return out
    for j in range(out.shape[1]):
        col = out[:, j]
        idx = int(np.argmax(np.abs(col)))
        if col[idx] < 0.0:
            out[:, j] = -col
    return out


def _trace_norm_quantization_error(
    U: np.ndarray, lam: np.ndarray, Uq: np.ndarray, lamq: np.ndarray
) -> float:
    """Upper bound on ``tr|U diag(lam) U^T - Uq diag(lamq) Uq^T|`` (trace norm).

    The difference is a sum of ``k`` rank-2 terms.  For unit ``u, v`` we have
    ``||u u^T - v v^T||_* = 2 sin(theta) <= 2 ||u - v||``; column norms are folded
    in through ``mu_j = |lamq_j| * | ||uq_j||^2 - 1 |``.  The returned value is
    conservative and non-negative.
    """
    k = int(lam.shape[0])
    if k == 0:
        return 0.0
    nq = np.linalg.norm(Uq, axis=0)
    safe = np.maximum(nq, 1e-300)
    Un = Uq / safe[None, :]
    direction_err = np.linalg.norm(U - Un, axis=0)
    norm_err = np.abs(nq * nq - 1.0)
    mass_err = np.abs(lamq) * norm_err + np.abs(lamq - lam)
    total = float(np.sum(mass_err) + 2.0 * np.sum(np.maximum(lam, 0.0) * direction_err))
    return float(total * (1.0 + 1e-12) + 1e-300)


def _integrity_digest(
    U: np.ndarray,
    lam: np.ndarray,
    trace: float,
    n: int,
    projection_rank: int,
    seed: int,
    storage_dtype: str,
    quantization_slack: float,
) -> str:
    h = hashlib.sha256()
    header = json.dumps(
        {
            "format": "fable.certify.SpectralSketch/1",
            "dim": int(U.shape[0]),
            "rank": int(U.shape[1]),
            "n": int(n),
            "projection_rank": int(projection_rank),
            "seed": int(seed),
            "storage_dtype": str(storage_dtype),
            "trace_hex": float(trace).hex(),
            "slack_hex": float(quantization_slack).hex(),
        },
        sort_keys=True,
    )
    h.update(header.encode("utf-8"))
    h.update(np.ascontiguousarray(U, dtype=np.float64).tobytes())
    h.update(np.ascontiguousarray(lam, dtype=np.float64).tobytes())
    return h.hexdigest()


# --------------------------------------------------------------------------------------
# Prediction
# --------------------------------------------------------------------------------------
@dataclass
class Prediction:
    """Additive decomposition of the sketched forgetting of one weight difference.

    ``pred = quad + cross`` is the signed Theorem-1 value *for the sketched model*;
    ``upper = quad + residual + |cross|`` is a valid upper bound on it (and, for an
    exact sketch, on the empirical forgetting); ``gap = upper - pred >= 0`` is the
    reported certificate gap.
    """

    pred: float
    upper: float
    gap: float
    quad: float
    cross: float
    residual: float

    def to_dict(self) -> Dict[str, float]:
        return {
            "pred": float(self.pred),
            "upper": float(self.upper),
            "gap": float(self.gap),
            "quad": float(self.quad),
            "cross": float(self.cross),
            "residual": float(self.residual),
        }


# --------------------------------------------------------------------------------------
# SpectralSketch
# --------------------------------------------------------------------------------------
@dataclass
class SpectralSketch:
    """Rank-``k`` spectral summary of ``Sigma = E[h h^T]`` with an exact trace.

    ``U`` is orthonormal ``(d, k)``, ``lam`` non-negative descending ``(k,)`` and
    ``trace`` the exact (uncentred) trace.  ``residual_mass = trace - lam.sum() +
    quantization_slack`` is the mass charged to the isotropic tail, so that the
    reported upper bound stays valid for any truncation rank and after lossy
    storage.
    """

    U: np.ndarray
    lam: np.ndarray
    trace: float
    n: int = 0
    projection_rank: int = 0
    seed: int = 0
    storage_dtype: str = "float64"
    quantization_slack: float = 0.0

    def __post_init__(self) -> None:
        U = np.asarray(self.U, dtype=np.float64)
        lam = np.asarray(self.lam, dtype=np.float64).reshape(-1)
        if U.ndim != 2:
            raise ValueError(f"U must be 2-D, got shape {U.shape}")
        if U.shape[1] != lam.shape[0]:
            raise ValueError(f"U {U.shape} and lam {lam.shape} disagree")
        if not np.all(np.isfinite(U)) or not np.all(np.isfinite(lam)):
            raise ValueError("sketch contains non-finite entries")
        # A negative eigenvalue would invalidate the quadratic form; clip it (it can
        # only arise from round-off in the small eigenproblem).
        lam = np.clip(lam, 0.0, None)
        trace = float(self.trace)
        if not np.isfinite(trace) or trace < 0.0:
            raise ValueError(f"trace must be a finite non-negative scalar, got {trace!r}")
        slack = float(self.quantization_slack)
        if not np.isfinite(slack) or slack < 0.0:
            raise ValueError(f"quantization_slack must be finite and >= 0, got {slack!r}")
        _dtype_bytes(self.storage_dtype)  # validate early
        object.__setattr__(self, "U", np.ascontiguousarray(U, dtype=np.float64))
        object.__setattr__(self, "lam", np.ascontiguousarray(lam, dtype=np.float64))
        object.__setattr__(self, "trace", trace)
        object.__setattr__(self, "quantization_slack", slack)
        object.__setattr__(self, "n", int(self.n))
        object.__setattr__(self, "projection_rank", int(self.projection_rank))
        object.__setattr__(self, "seed", int(self.seed))
        object.__setattr__(self, "storage_dtype", str(self.storage_dtype))

    # -- basic properties ---------------------------------------------------------------
    @property
    def dim(self) -> int:
        return int(self.U.shape[0])

    @property
    def rank(self) -> int:
        return int(self.U.shape[1])

    @property
    def rank_mass(self) -> float:
        return float(np.sum(self.lam)) if self.rank else 0.0

    @property
    def residual_mass(self) -> float:
        """Mass charged to the isotropic tail (``>= 0``), including quantisation slack."""
        return float(max(self.trace - self.rank_mass + self.quantization_slack, 0.0))

    @property
    def is_exact(self) -> bool:
        """True when the retained part reproduces the trace to float64 round-off."""
        return bool(self.residual_mass <= 1e-12 * max(self.trace, 1.0))

    def nbytes(self) -> int:
        """Bytes the certificate occupies at ``storage_dtype`` precision."""
        k = self.rank
        d = self.dim
        return int(_dtype_bytes(self.storage_dtype) * (d * k + k) + _TRACE_BYTES)

    # -- projections and bounds ---------------------------------------------------------
    def project(self, D: np.ndarray) -> np.ndarray:
        """Coordinates ``D U`` of the rows of ``D`` on the retained subspace."""
        return _as_batch(D, self.dim) @ self.U

    def quadratic(self, D: np.ndarray) -> float:
        """``tr(D U diag(lam) U^T D^T) = sum_j lam_j ||D u_j||^2`` (exact for the model)."""
        D = _as_batch(D, self.dim)
        if self.rank == 0 or D.size == 0:
            return 0.0
        z = D @ self.U
        return float(np.sum(z * z * self.lam[None, :]))

    def residual_bound(self, D: np.ndarray) -> float:
        """``residual_mass * ||D||_2^2`` -- valid for any ``D`` and any truncation."""
        D = _as_batch(D, self.dim)
        mass = self.residual_mass
        if mass <= 0.0 or D.size == 0:
            return 0.0
        return float(mass * _spectral_norm_sq(D))

    def predict(self, D: np.ndarray, G: Optional[np.ndarray] = None) -> Prediction:
        """Decompose the sketched forgetting of ``D = W - W_ref``.

        ``G`` is the residual correlation ``W_ref Sigma - E[h y^T]`` (same shape as
        ``D``); ``cross = 2 tr(D G^T) = 2 sum(D * G)``.  When ``G`` is ``None`` the
        stationarity assumption is implicitly made (``cross = 0``), and the reported
        value is no longer a bound on the true forgetting -- only the quadratic part
        is.
        """
        D = _as_batch(D, self.dim)
        quad = self.quadratic(D)
        resid = self.residual_bound(D)
        if G is None:
            cross = 0.0
        else:
            G = _as_batch(G, self.dim, name="G")
            if G.shape != D.shape:
                raise ValueError(f"G has shape {G.shape}, D has shape {D.shape}")
            cross = float(2.0 * np.sum(D * G))
        pred = quad + cross
        upper = quad + resid + abs(cross)
        return Prediction(pred=pred, upper=upper, gap=upper - pred, quad=quad, cross=cross, residual=resid)

    def truncated(self, k: int) -> "SpectralSketch":
        """Keep only the top-``k`` retained directions (same trace, same slack).

        The slack is carried over unchanged: it was computed over *all* retained
        columns, which is a valid (slightly conservative) charge for any subset.
        """
        k = int(k)
        if k < 0:
            raise ValueError("k must be >= 0")
        k = min(k, self.rank)
        if k == self.rank:
            return SpectralSketch(
                U=self.U.copy(),
                lam=self.lam.copy(),
                trace=self.trace,
                n=self.n,
                projection_rank=self.projection_rank,
                seed=self.seed,
                storage_dtype=self.storage_dtype,
                quantization_slack=self.quantization_slack,
            )
        return SpectralSketch(
            U=self.U[:, :k].copy(),
            lam=self.lam[:k].copy(),
            trace=self.trace,
            n=self.n,
            projection_rank=self.projection_rank,
            seed=self.seed,
            storage_dtype=self.storage_dtype,
            quantization_slack=self.quantization_slack,
        )

    # -- serialisation -----------------------------------------------------------------
    def _quantized(self) -> Tuple[np.ndarray, np.ndarray, float]:
        """Arrays as they would be stored, plus the extra mass their round trip costs."""
        dtype = self.storage_dtype
        if dtype == "float64":
            return self.U.copy(), self.lam.copy(), 0.0
        np_dtype = np.dtype(dtype)
        Uq = self.U.astype(np_dtype).astype(np.float64)
        lamq = self.lam.astype(np_dtype).astype(np.float64)
        slack_raw = _trace_norm_quantization_error(self.U, self.lam, Uq, lamq)
        # ``self.quantization_slack`` is sticky: once a sketch has been quantised, the
        # error it already carries must survive a second serialisation.
        return Uq, lamq, float(max(self.quantization_slack, slack_raw))

    def to_dict(self) -> Dict[str, object]:
        """JSON-safe representation with a sha256 integrity digest over ``U``/``lam``/header."""
        Uq, lamq, slack = self._quantized()
        digest = _integrity_digest(
            Uq, lamq, self.trace, self.n, self.projection_rank, self.seed, self.storage_dtype, slack
        )
        return {
            "format": "fable.certify.SpectralSketch/1",
            "U": [[float(v) for v in row] for row in Uq.tolist()],
            "lam": [float(v) for v in lamq.tolist()],
            "trace": float(self.trace),
            "n": int(self.n),
            "projection_rank": int(self.projection_rank),
            "seed": int(self.seed),
            "storage_dtype": str(self.storage_dtype),
            "quantization_slack": float(slack),
            "integrity": {"algo": "sha256", "digest": digest},
        }

    @classmethod
    def from_dict(cls, raw: Dict[str, object]) -> "SpectralSketch":
        """Rebuild a sketch, verifying the integrity digest and mass consistency."""
        if not isinstance(raw, dict):
            raise ValueError("SpectralSketch.from_dict expects a mapping")
        try:
            U = np.asarray(raw["U"], dtype=np.float64)
            lam = np.asarray(raw["lam"], dtype=np.float64).reshape(-1)
            trace = float(raw["trace"])
            n = int(raw.get("n", 0))
            projection_rank = int(raw.get("projection_rank", 0))
            seed = int(raw.get("seed", 0))
            storage_dtype = str(raw.get("storage_dtype", "float64"))
            slack = float(raw.get("quantization_slack", 0.0))
        except (KeyError, TypeError, ValueError) as exc:  # pragma: no cover - defensive
            raise ValueError(f"malformed SpectralSketch payload: {exc}") from exc
        if U.ndim == 1 and U.size == 0:
            # A dimension-0 sketch serialises its (0, 0) basis as the empty list.
            U = np.zeros((0, 0), dtype=np.float64)
        if U.ndim != 2:
            raise ValueError("malformed SpectralSketch payload: U must be 2-D")
        integrity = raw.get("integrity") or {}
        digest = str(integrity.get("digest", ""))
        expected = _integrity_digest(U, lam, trace, n, projection_rank, seed, storage_dtype, slack)
        if not digest or digest != expected:
            raise ValueError("SpectralSketch integrity check failed (payload was modified)")
        sketch = cls(
            U=U,
            lam=lam,
            trace=trace,
            n=n,
            projection_rank=projection_rank,
            seed=seed,
            storage_dtype=storage_dtype,
            quantization_slack=slack,
        )
        if sketch.rank_mass > sketch.trace + sketch.quantization_slack + 1e-9 * max(sketch.trace, 1.0):
            raise ValueError("SpectralSketch is inconsistent: retained mass exceeds trace")
        return sketch

    def __repr__(self) -> str:  # pragma: no cover - cosmetic
        return (
            f"SpectralSketch(dim={self.dim}, rank={self.rank}, trace={self.trace:.6g}, "
            f"residual_mass={self.residual_mass:.6g}, n={self.n}, dtype={self.storage_dtype!r})"
        )


def _spectral_norm_sq(D: np.ndarray) -> float:
    """``||D||_2^2`` without forming a Gram matrix."""
    if D.size == 0:
        return 0.0
    s = np.linalg.svd(D, compute_uv=False)
    return float(s[0] ** 2) if s.size else 0.0


# --------------------------------------------------------------------------------------
# Oracle / test path
# --------------------------------------------------------------------------------------
def exact_sketch_from_covariance(cov: np.ndarray, rank: int = 0) -> SpectralSketch:
    """Exact rank-``rank`` eigen-sketch of a dense covariance (test / oracle path).

    Only valid for small ``d``: this materialises the ``d x d`` eigenproblem.  The
    retained part is the exact top-``rank`` ``(lambda, u)`` pair, so the resulting
    bound is valid against ``cov`` itself, not merely against a model.
    """
    cov = np.asarray(cov, dtype=np.float64)
    if cov.ndim != 2 or cov.shape[0] != cov.shape[1]:
        raise ValueError(f"cov must be square, got {cov.shape}")
    d = int(cov.shape[0])
    sym = 0.5 * (cov + cov.T)
    trace = float(np.trace(sym))
    if not np.isfinite(trace) or trace < 0.0:
        raise ValueError("cov must have a finite non-negative trace")
    rank = d if int(rank) <= 0 else int(min(rank, d))
    if d == 0 or rank == 0:
        return SpectralSketch(U=np.zeros((d, 0)), lam=np.zeros(0), trace=trace)
    lam_all, U_all = np.linalg.eigh(sym)
    order = np.argsort(lam_all)[::-1][:rank]
    lam = np.clip(lam_all[order], 0.0, None)
    U = U_all[:, order]
    U = _sign_fix_columns(U)
    return SpectralSketch(U=U, lam=lam, trace=trace, projection_rank=d)


def estimate_storage_bytes(dim: int, rank: int, dtype: str = "float16") -> int:
    """Bytes of one stored sketch: ``dim*rank`` factors + ``rank`` eigenvalues + trace."""
    dim = max(int(dim), 0)
    rank = max(int(rank), 0)
    return int(_dtype_bytes(dtype) * (dim * rank + rank) + _TRACE_BYTES)


# --------------------------------------------------------------------------------------
# Streaming fitter
# --------------------------------------------------------------------------------------
class SpectrumFitter:
    """One-pass, seeded randomized range finder for ``Sigma = E[h h^T]``.

    Memory (never ``d^2``)
    ----------------------
    * transient per chunk: the feature batch ``(n, d)`` (caller-owned) and ``h R``
      ``(n, r)``;
    * stored: the projection ``R`` ``(d, r)`` and the accumulator ``A`` ``(d, r)`` --
      ``2 d r`` float64 in total (e.g. 8 MB at ``d = 4096, r = 128``, versus 128 MB
      for a dense covariance);
    * the final sketch is ``U`` ``(d, k)`` plus ``lam`` ``(k,)``.

    Determinism
    -----------
    ``R`` is the seeded orthonormal basis of :func:`_random_orthonormal`.  Two fits
    over the same data (in any chunk order, up to float64 summation order) differ
    only by round-off.
    """

    def __init__(self, dim: int, projection_rank: int, seed: int = 0) -> None:
        dim = int(dim)
        projection_rank = int(projection_rank)
        if dim < 0:
            raise ValueError("dim must be >= 0")
        if projection_rank < 1:
            raise ValueError("projection_rank must be >= 1")
        self.dim = dim
        self.projection_rank = int(min(projection_rank, dim)) if dim > 0 else 0
        self.seed = int(seed)
        self.n = 0
        self.trace = 0.0
        self._R = _random_orthonormal(dim, self.projection_rank, self.seed)
        self._A = np.zeros((dim, self.projection_rank), dtype=np.float64)

    # -- streaming ---------------------------------------------------------------------
    def update(self, features: np.ndarray) -> None:
        """Accumulate one feature batch of shape ``(n, d)`` (or a single ``(d,)`` vector)."""
        F = np.asarray(features, dtype=np.float64)
        if F.ndim == 1:
            if F.size != self.dim:
                raise ValueError(f"features have shape {F.shape}, fitter dim is {self.dim}")
            F = F.reshape(1, self.dim)
        elif F.ndim != 2:
            raise ValueError(f"features must be (n, {self.dim}), got {F.shape}")
        if F.shape[1] != self.dim:
            raise ValueError(f"features have {F.shape[1]} columns, fitter dim is {self.dim}")
        if F.shape[0] == 0:
            return
        if not np.all(np.isfinite(F)):
            raise ValueError("features contain non-finite values")
        # ``h^T (h R)``: one (n, d) x (d, r) matmul after a (n, d) x (d, r) projection.
        self._A += F.T @ (F @ self._R)
        self.trace += float(np.sum(F * F))
        self.n += int(F.shape[0])

    # -- finalize ----------------------------------------------------------------------
    def finalize(self, rank: int, storage_dtype: str = "float64") -> SpectralSketch:
        """Build the rank-``rank`` sketch (clamped to ``projection_rank`` and ``dim``)."""
        _dtype_bytes(storage_dtype)
        d = self.dim
        r = self.projection_rank
        if self.n == 0 or d == 0 or r == 0:
            return SpectralSketch(
                U=np.zeros((d, 0), dtype=np.float64),
                lam=np.zeros(0, dtype=np.float64),
                trace=float(max(self.trace / float(max(self.n, 1)), 0.0)),
                n=int(self.n),
                projection_rank=int(r),
                seed=int(self.seed),
                storage_dtype=storage_dtype,
            )
        k = int(rank)
        if k <= 0:
            k = min(r, d)
        k = int(min(k, r, d))
        if k == 0:  # pragma: no cover - defensive
            return SpectralSketch(
                U=np.zeros((d, 0)),
                lam=np.zeros(0),
                trace=float(max(self.trace / float(max(self.n, 1)), 0.0)),
                n=int(self.n),
                projection_rank=int(r),
                seed=int(self.seed),
                storage_dtype=storage_dtype,
            )
        # 1. QR of the range-finder accumulator: orthonormal basis of the sampled range.
        q, rq = np.linalg.qr(self._A, mode="reduced")
        # 2. Small (r x r) spectral decomposition; left singular vectors of A are Q @ U_r.
        u_r, s, _ = np.linalg.svd(rq)
        U = _sign_fix_columns(q @ u_r)
        U = U[:, :k]
        # 3. Eigenvalue estimates.  ``s_j`` is the j-th singular value of
        #    ``A = n * Sigma * R``, so ``s_j / n = lambda_j * ||P_R u_j||`` in the
        #    ideal (exact-eigenvector) case.  For a random orthonormal R with r < d,
        #    ``E ||P_R u||^2 = r / d``; dividing by ``sqrt(r/d)`` removes that
        #    first-order attenuation (this is a moment-matching correction, not a
        #    certified estimate -- see the module docstring).  For r == d it is 1.
        attenuation = np.sqrt(max(float(self.projection_rank) / float(d), 1e-300))
        lam = np.clip(s / float(self.n) / attenuation, 0.0, None)[:k]
        # The retained mass must never exceed the exact trace, or the residual charge
        # would go negative (and the bound would silently lose its tail term).
        total = float(np.sum(lam))
        if total > 0.0 and total > self.trace:
            lam = lam * (self.trace / total)
        sketch = SpectralSketch(
            U=U,
            lam=lam,
            trace=float(max(self.trace / float(self.n), 0.0)),
            n=int(self.n),
            projection_rank=int(r),
            seed=int(self.seed),
            storage_dtype="float64",
        )
        if storage_dtype == "float64":
            return sketch
        # Pre-quantise so that the in-memory sketch is exactly what will be stored and
        # its reported residual mass already carries the round-trip slack.
        Uq, lamq, slack = replace(sketch, storage_dtype=storage_dtype)._quantized()
        return SpectralSketch(
            U=Uq,
            lam=lamq,
            trace=float(max(self.trace / float(self.n), 0.0)),
            n=int(self.n),
            projection_rank=int(r),
            seed=int(self.seed),
            storage_dtype=storage_dtype,
            quantization_slack=float(max(slack, 0.0)),
        )

    # -- serialisation -----------------------------------------------------------------
    def to_dict(self) -> Dict[str, object]:
        """JSON-safe fitter state (the accumulator ``A`` is stored explicitly)."""
        return {
            "format": "fable.certify.SpectrumFitter/1",
            "dim": int(self.dim),
            "projection_rank": int(self.projection_rank),
            "seed": int(self.seed),
            "n": int(self.n),
            "trace": float(self.trace),
            "A": [[float(v) for v in row] for row in self._A.tolist()],
        }

    @classmethod
    def from_dict(cls, raw: Dict[str, object]) -> "SpectrumFitter":
        if not isinstance(raw, dict):
            raise ValueError("SpectrumFitter.from_dict expects a mapping")
        fitter = cls(
            dim=int(raw["dim"]),
            projection_rank=int(raw["projection_rank"]),
            seed=int(raw.get("seed", 0)),
        )
        A = np.asarray(raw["A"], dtype=np.float64)
        if A.shape != fitter._A.shape:  # noqa: SLF001
            raise ValueError(f"accumulator has shape {A.shape}, expected {fitter._A.shape}")
        fitter._A = np.ascontiguousarray(A)  # noqa: SLF001
        fitter.trace = float(raw.get("trace", 0.0))
        fitter.n = int(raw.get("n", 0))
        return fitter
