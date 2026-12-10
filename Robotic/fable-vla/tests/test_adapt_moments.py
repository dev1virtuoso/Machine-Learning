"""Tests for the deployment-side streaming task moments (fable.deploy.adapt.moments).

The spectral sketch is owned by the certify stack
(``fable.certify.sketch.SpectrumFitter``), which is developed in parallel with this
module.  When those files are not importable yet, this test module installs a
minimal, *test-local* stand-in in ``sys.modules`` so the deployment code can be
tested against the exact contract it codes against.  The stand-in lives only in this
file and is never added to the package.  Once the real certify files land, this
bootstrap steps aside and the same tests run against them.
"""

from __future__ import annotations

import importlib.util
import json
import sys
import types
from dataclasses import dataclass

import numpy as np
import pytest

from fable.theory.linear_regression import cross_term

# --------------------------------------------------------------------------------------
# Test-local certify stand-in (ONLY used when the real certify files are absent)
# --------------------------------------------------------------------------------------
class _StubSpectralSketch:
    """Contract-compatible stand-in for ``fable.certify.sketch.SpectralSketch``."""

    def __init__(
        self,
        U: np.ndarray,
        lam: np.ndarray,
        trace: float,
        *,
        n: int = 0,
        projection_rank: int = 0,
        seed: int = 0,
        storage_dtype: str = "float64",
        quantization_slack: float = 0.0,
    ) -> None:
        dtype = np.dtype(storage_dtype)
        self.U = np.asarray(U, dtype=dtype)
        self.lam = np.asarray(lam, dtype=dtype).reshape(-1)
        self.trace = float(trace)
        self.n = int(n)
        self.projection_rank = int(projection_rank)
        self.seed = int(seed)
        self.storage_dtype = str(storage_dtype)
        self.quantization_slack = float(quantization_slack)

    @property
    def dim(self) -> int:
        return int(self.U.shape[0])

    @property
    def rank(self) -> int:
        return int(self.lam.shape[0])

    @property
    def rank_mass(self) -> float:
        return float(np.asarray(self.lam, dtype=np.float64).sum())

    @property
    def residual_mass(self) -> float:
        return float(max(self.trace - self.rank_mass + self.quantization_slack, 0.0))

    @property
    def is_exact(self) -> bool:
        return self.residual_mass <= 1e-12 * max(self.trace, 1.0)

    def project(self, D: np.ndarray) -> np.ndarray:
        return np.asarray(D, dtype=np.float64) @ np.asarray(self.U, dtype=np.float64)

    def quadratic(self, D: np.ndarray) -> float:
        Z = self.project(D)
        lam = np.asarray(self.lam, dtype=np.float64)
        return float(np.sum(Z * Z * lam[None, :]))

    def nbytes(self) -> int:
        return int(self.U.nbytes + self.lam.nbytes + 8 * 5)

    def to_dict(self):
        return {
            "U": self.U.tolist(),
            "lam": self.lam.tolist(),
            "trace": self.trace,
            "n": self.n,
            "projection_rank": self.projection_rank,
            "seed": self.seed,
            "storage_dtype": self.storage_dtype,
            "quantization_slack": self.quantization_slack,
        }

    @classmethod
    def from_dict(cls, raw):
        return cls(
            np.asarray(raw["U"], dtype=np.dtype(raw["storage_dtype"])),
            np.asarray(raw["lam"], dtype=np.dtype(raw["storage_dtype"])),
            float(raw["trace"]),
            n=int(raw.get("n", 0)),
            projection_rank=int(raw.get("projection_rank", 0)),
            seed=int(raw.get("seed", 0)),
            storage_dtype=str(raw.get("storage_dtype", "float64")),
            quantization_slack=float(raw.get("quantization_slack", 0.0)),
        )


class _StubSpectrumFitter:
    """Streaming randomized range finder + Nystrom eigenvalue estimates (test only)."""

    def __init__(self, dim: int, projection_rank: int = 128, seed: int = 0) -> None:
        self.dim = int(dim)
        self.projection_rank = int(min(int(projection_rank), int(dim)))
        self.seed = int(seed)
        self._rng = np.random.default_rng(self.seed)
        self._omega = self._rng.standard_normal((self.dim, self.projection_rank))
        self._omega /= np.sqrt(self.projection_rank)
        self._Y = np.zeros((self.dim, self.projection_rank))
        self._Z = np.zeros((self.projection_rank, self.projection_rank))
        self._sum_sq = 0.0
        self.n = 0

    def update(self, features: np.ndarray) -> None:
        X = np.asarray(features, dtype=np.float64)
        if X.ndim != 2 or X.shape[1] != self.dim:
            raise ValueError(f"features must be (n, {self.dim}), got {X.shape}")
        P = X @ self._omega
        self._Y += X.T @ P
        self._Z += P.T @ P
        self._sum_sq += float(np.einsum("ij,ij->", X, X))
        self.n += int(X.shape[0])

    def finalize(self, rank: int, storage_dtype: str = "float64") -> _StubSpectralSketch:
        Z = 0.5 * (self._Z + self._Z.T)
        evals, evecs = np.linalg.eigh(Z)
        tol = max(float(evals[-1]), 1e-30) * 1e-12
        inv_sqrt_evals = np.where(evals > tol, 1.0 / np.sqrt(np.maximum(evals, tol)), 0.0)
        inv_sqrt = (evecs * inv_sqrt_evals[None, :]) @ evecs.T
        B = self._Y @ inv_sqrt
        C = 0.5 * (B.T @ B + (B.T @ B).T)
        lam, V = np.linalg.eigh(C)
        order = np.argsort(lam)[::-1]
        lam, V = lam[order], V[:, order]
        rank = int(rank)
        U_out = np.zeros((self.dim, rank))
        lam_out = np.zeros(rank)
        for i in range(min(rank, lam.size)):
            if lam[i] > 1e-12:
                U_out[:, i] = B @ V[:, i] / np.sqrt(lam[i])
                lam_out[i] = lam[i]
        trace = self._sum_sq / max(self.n, 1)
        return _StubSpectralSketch(
            U_out.astype(np.dtype(storage_dtype)),
            lam_out.astype(np.dtype(storage_dtype)),
            trace,
            n=self.n,
            projection_rank=self.projection_rank,
            seed=self.seed,
            storage_dtype=storage_dtype,
        )

    def to_dict(self):
        return {
            "dim": self.dim,
            "projection_rank": self.projection_rank,
            "seed": self.seed,
            "omega": self._omega.tolist(),
            "Y": self._Y.tolist(),
            "Z": self._Z.tolist(),
            "sum_sq": self._sum_sq,
            "n": self.n,
        }

    @classmethod
    def from_dict(cls, raw):
        obj = cls(int(raw["dim"]), int(raw["projection_rank"]), int(raw["seed"]))
        obj._omega = np.asarray(raw["omega"], dtype=np.float64)
        obj._Y = np.asarray(raw["Y"], dtype=np.float64)
        obj._Z = np.asarray(raw["Z"], dtype=np.float64)
        obj._sum_sq = float(raw["sum_sq"])
        obj.n = int(raw["n"])
        return obj


@dataclass
class _StubTaskStats:
    """Contract-compatible stand-in for ``fable.certify.predictor.TaskStats``."""

    task_id: int
    layer: str
    W_ref: np.ndarray
    G: np.ndarray
    sketch: object
    ref_loss: float
    n: int = 0


def _module_exists(name: str) -> bool:
    """True iff ``name`` can be found as a module (regardless of import success)."""
    try:
        return importlib.util.find_spec(name) is not None
    except (ImportError, ValueError):
        return False


def _install_certify_stand_ins() -> None:
    """Install the test-local sketch/predictor stand-ins for whatever is missing."""
    have_sketch = _module_exists("fable.certify.sketch")
    have_predictor = _module_exists("fable.certify.predictor")
    if have_sketch and have_predictor:
        return
    import fable as fable_pkg

    try:
        certify_pkg = importlib.import_module("fable.certify")
    except ImportError:
        certify_pkg = types.ModuleType("fable.certify")
        certify_pkg.__path__ = []  # type: ignore[attr-defined]
        sys.modules["fable.certify"] = certify_pkg
        setattr(fable_pkg, "certify", certify_pkg)
    if not have_sketch:
        sketch_mod = types.ModuleType("fable.certify.sketch")
        sketch_mod.SpectralSketch = _StubSpectralSketch  # type: ignore[attr-defined]
        sketch_mod.SpectrumFitter = _StubSpectrumFitter  # type: ignore[attr-defined]
        sys.modules["fable.certify.sketch"] = sketch_mod
        setattr(certify_pkg, "sketch", sketch_mod)
    if not have_predictor:
        predictor_mod = types.ModuleType("fable.certify.predictor")
        predictor_mod.TaskStats = _StubTaskStats  # type: ignore[attr-defined]
        sys.modules["fable.certify.predictor"] = predictor_mod
        setattr(certify_pkg, "predictor", predictor_mod)


_install_certify_stand_ins()

# Imported *after* the stand-ins so the module-level certify import in moments.py
# takes the same path it will take in production.
from fable.deploy.adapt.moments import (  # noqa: E402
    CHUNK_ROWS,
    DENSE_GUARD_DIM,
    MomentAccumulator,
    TaskMoments,
    mean_loss_from_moments,
)
from fable.deploy.adapt import DENSE_GUARD_DIM as _DENSE_GUARD_FROM_PKG  # noqa: E402


# --------------------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------------------
def _dataset(d: int = 16, m: int = 5, n: int = 512, seed: int = 0):
    rng = np.random.default_rng(seed)
    H = rng.normal(size=(n, d)) * 1.3 + 0.2
    W_true = rng.normal(size=(m, d))
    Y = H @ W_true.T + 0.1 * rng.normal(size=(n, m))
    return H, Y, W_true


def _lam(moments: TaskMoments) -> np.ndarray:
    return np.asarray(moments.sketch.lam, dtype=np.float64)


def _dense_loss(H: np.ndarray, Y: np.ndarray, W: np.ndarray) -> float:
    return float(np.mean(np.sum((H @ W.T - Y) ** 2, axis=1)))


def _feed(acc: MomentAccumulator, H: np.ndarray, Y: np.ndarray, chunk: int = 37) -> None:
    for start in range(0, H.shape[0], chunk):
        acc.update(H[start : start + chunk], Y[start : start + chunk])


# --------------------------------------------------------------------------------------
# Moment correctness against brute force
# --------------------------------------------------------------------------------------
def test_moments_match_dense_reference():
    d, m, n = 16, 5, 512
    H, Y, W = _dataset(d, m, n, seed=0)
    acc = MomentAccumulator(d, m, projection_rank=d, seed=0)
    _feed(acc, H, Y)
    assert acc.n == n
    moments = acc.finalize("action_head", rank=d)

    sigma = H.T @ H / n
    assert np.allclose(moments.mean, H.mean(axis=0), atol=1e-12)
    assert np.allclose(moments.cross, H.T @ Y / n, atol=1e-12)
    assert moments.mean_yy == pytest.approx(float(np.sum(Y * Y) / n), rel=1e-12)
    assert moments.trace == pytest.approx(float(np.trace(sigma)), rel=1e-12)
    assert moments.n == n
    assert moments.dim == d and moments.target_dim == m and moments.rank == d

    # Exact sketch: retained eigenpairs reproduce the dense spectrum.
    lam_dense = np.sort(np.linalg.eigvalsh(sigma))[::-1]
    assert np.allclose(_lam(moments), lam_dense, rtol=1e-6, atol=1e-8 * lam_dense[0])
    assert np.allclose(moments.sigma_dense(), sigma, atol=1e-9)

    # The reference loss is the dense mean squared loss: E||W h - y||^2.
    assert moments.ref_loss(W) == pytest.approx(_dense_loss(H, Y, W), rel=1e-9, abs=1e-9)
    assert mean_loss_from_moments(W, moments) == pytest.approx(
        _dense_loss(H, Y, W), rel=1e-9, abs=1e-9
    )


def test_sketch_trace_is_exact_and_residual_mass_is_charged():
    d, m, n = 16, 5, 512
    H, Y, W = _dataset(d, m, n, seed=1)
    acc = MomentAccumulator(d, m, projection_rank=d, seed=0)
    _feed(acc, H, Y)

    exact = acc.finalize("head", rank=d)
    assert exact.residual_mass <= 1e-9 * max(exact.trace, 1.0)

    truncated = acc.finalize("head", rank=4)
    assert truncated.rank == 4
    # The trace is exact even though the retained subspace is approximate.
    assert truncated.trace == pytest.approx(exact.trace, rel=1e-12)
    assert truncated.residual_mass > 0.0
    lam_dense = np.sort(np.linalg.eigvalsh(H.T @ H / n))[::-1]
    assert np.allclose(_lam(truncated), lam_dense[:4], rtol=1e-6, atol=1e-8 * lam_dense[0])

    # The truncated reference loss is off by at most the discarded mass x ||W||_2^2.
    dense = _dense_loss(H, Y, W)
    error = abs(truncated.ref_loss(W) - dense)
    bound = truncated.residual_mass * float(np.linalg.norm(W, ord=2) ** 2)
    assert error <= bound + 1e-9
    assert error > 1e-6  # rank-4 of a 16-dim problem does throw mass away

    # Both data-free helpers must agree with the dense isotropic completion
    # Sigma_hat = U diag(lam) U^T + (residual_mass / d) I used by the research core.
    sigma_hat = truncated.sigma_dense(include_residual=True)
    assert np.allclose(
        truncated.residual_corr(W), W @ sigma_hat - truncated.cross.T, atol=1e-10
    )
    expected = (
        float(np.trace(W @ sigma_hat @ W.T))
        - 2.0 * float(np.sum(W * truncated.cross.T))
        + truncated.mean_yy
    )
    assert truncated.ref_loss(W) == pytest.approx(expected, rel=1e-12, abs=1e-12)


def test_residual_corr_matches_dense_and_theory_identity():
    d, m, n = 16, 5, 512
    H, Y, W = _dataset(d, m, n, seed=2)
    rng = np.random.default_rng(7)
    W2 = W + 0.05 * rng.normal(size=W.shape)
    acc = MomentAccumulator(d, m, projection_rank=d, seed=0)
    _feed(acc, H, Y)
    moments = acc.finalize("head", rank=d)
    sigma = H.T @ H / n

    G = moments.residual_corr(W)
    assert G.shape == (m, d)
    cross_yh = (H.T @ Y / n).T  # E[y h^T]
    assert np.allclose(G, W @ sigma - cross_yh, atol=1e-10)

    # Theorem 1 with the sketch is exact when the sketch is exact.
    D = W2 - W
    sk = moments.sketch
    from_sketch = sk.quadratic(D) + moments.residual_mass * float(np.linalg.norm(D, ord=2) ** 2)
    from_sketch += cross_term(D, G)
    dense = _dense_loss(H, Y, W2) - _dense_loss(H, Y, W)
    assert from_sketch == pytest.approx(dense, rel=1e-9, abs=1e-9)


def test_chunked_updates_equal_single_batch():
    d, m, n = 16, 4, 400
    H, Y, _ = _dataset(d, m, n, seed=3)
    single = MomentAccumulator(d, m, projection_rank=d, seed=11)
    single.update(H, Y)
    streamed = MomentAccumulator(d, m, projection_rank=d, seed=11)
    for start, stop in [(0, 1), (1, 17), (17, 41), (41, 200), (200, 399), (399, 400)]:
        streamed.update(H[start:stop], Y[start:stop])
    assert streamed.n == n == single.n

    a = single.finalize("head", rank=d)
    b = streamed.finalize("head", rank=d)
    assert np.allclose(a.mean, b.mean, rtol=0, atol=1e-12)
    assert np.allclose(a.cross, b.cross, rtol=0, atol=1e-12)
    assert a.mean_yy == pytest.approx(b.mean_yy, rel=1e-12)
    assert a.trace == pytest.approx(b.trace, rel=1e-12)
    assert np.allclose(_lam(a), _lam(b), rtol=1e-8, atol=1e-10 * _lam(a)[0])
    assert a.ref_loss(np.zeros((m, d))) == pytest.approx(
        b.ref_loss(np.zeros((m, d))), rel=1e-12
    )


def test_accumulator_chunk_rows_is_bounded():
    # Processing is chunked internally; the constant is exported for the worker's
    # memory accounting and must keep the transient working set small.
    assert 1 <= CHUNK_ROWS <= 4096
    d, m, n = 8, 3, 5 * CHUNK_ROWS + 3
    H, Y, _ = _dataset(d, m, n, seed=4)
    acc = MomentAccumulator(d, m, projection_rank=d, seed=0)
    acc.update(H, Y)  # one batch larger than CHUNK_ROWS
    assert acc.n == n
    assert acc.finalize("head", rank=d).n == n


# --------------------------------------------------------------------------------------
# Guarantees / failure modes
# --------------------------------------------------------------------------------------
def test_finalize_does_not_mutate_and_is_repeatable():
    d, m, n = 16, 3, 128
    H, Y, _ = _dataset(d, m, n, seed=5)
    acc = MomentAccumulator(d, m, projection_rank=d, seed=2)
    _feed(acc, H, Y, chunk=31)
    first = acc.finalize("head", rank=8)
    second = acc.finalize("head", rank=8)
    assert acc.n == n
    assert np.array_equal(first.mean, second.mean)
    assert np.array_equal(first.cross, second.cross)
    assert first.trace == second.trace
    assert np.allclose(_lam(first), _lam(second), rtol=0, atol=0)
    # ... and the accumulator can still accept more data and reset cleanly.
    acc.update(H[:4], Y[:4])
    assert acc.n == n + 4
    acc.reset()
    assert acc.n == 0
    assert acc.trace == 0.0
    with pytest.raises(ValueError):
        acc.finalize("head", rank=8)


def test_finalize_with_no_samples_raises():
    acc = MomentAccumulator(8, 3, projection_rank=8, seed=0)
    with pytest.raises(ValueError, match="no samples"):
        acc.finalize("head", rank=4)
    with pytest.raises(ValueError):
        acc.finalize("head", rank=0)


def test_non_finite_input_raises_and_leaves_state_untouched():
    d, m = 8, 3
    acc = MomentAccumulator(d, m, projection_rank=8, seed=0)
    H, Y, _ = _dataset(d, m, 10, seed=6)
    bad = H.copy()
    bad[3, 2] = np.nan
    with pytest.raises(ValueError, match="non-finite"):
        acc.update(bad, Y)
    assert acc.n == 0
    bad_y = Y.copy()
    bad_y[5, 1] = np.inf
    with pytest.raises(ValueError, match="non-finite"):
        acc.update(H, bad_y)
    assert acc.n == 0
    acc.update(H, Y)
    assert acc.n == 10


def test_shape_validation_and_flattened_targets():
    d, m = 8, 3
    acc = MomentAccumulator(d, m, projection_rank=8, seed=0)
    H, Y, _ = _dataset(d, m, 6, seed=7)
    with pytest.raises(ValueError):
        acc.update(H[:, :-1], Y)
    with pytest.raises(ValueError):
        acc.update(H, Y[:, :-1])
    with pytest.raises(ValueError):
        acc.update(H[:3], Y[:4])
    acc.update(np.zeros((0, d)), np.zeros((0, m)))  # empty batch is a no-op
    assert acc.n == 0
    # Accepted: a single 1-D sample.
    acc.update(H[0], Y[0])
    assert acc.n == 1

    # Targets may arrive as (n, chunk, dim) and are flattened to (n, chunk*dim).
    chunk, adim = 2, 3
    rng = np.random.default_rng(17)
    Y3 = rng.normal(size=(6, chunk, adim))
    Y_flat = Y3.reshape(6, chunk * adim)
    acc2 = MomentAccumulator(d, chunk * adim, projection_rank=8, seed=0)
    acc2.update(H, Y3)
    moments = acc2.finalize("head", rank=8)
    assert np.allclose(moments.cross, H.T @ Y_flat / 6, atol=1e-12)
    assert moments.mean_yy == pytest.approx(float(np.sum(Y_flat * Y_flat) / 6), rel=1e-12)

    # Accepted: the 1-D (m,) target as well.
    acc3 = MomentAccumulator(d, m, projection_rank=8, seed=0)
    acc3.update(H[0], Y[0].reshape(1, -1))
    assert acc3.n == 1


def test_invalid_configuration_raises():
    with pytest.raises(ValueError):
        MomentAccumulator(0, 3)
    with pytest.raises(ValueError):
        MomentAccumulator(4, 0)
    with pytest.raises(ValueError):
        MomentAccumulator(4, 2, projection_rank=0)
    with pytest.raises(ValueError):
        MomentAccumulator(4, 2, storage_dtype="int8")
    acc = MomentAccumulator(4, 2, projection_rank=4)
    acc.update(np.ones((2, 4)), np.ones((2, 2)))
    with pytest.raises(ValueError):
        acc.finalize("head", rank=0)
    # A rank larger than the ambient/projection dimension is clamped, not an error
    # (the certify fitter clamps identically; a rank-k sketch cannot exceed d).
    assert acc.finalize("head", rank=5).rank == 4


def test_mean_loss_rejects_transposed_weight():
    d, m, n = 8, 3, 64
    H, Y, W = _dataset(d, m, n, seed=8)
    acc = MomentAccumulator(d, m, projection_rank=d, seed=0)
    acc.update(H, Y)
    moments = acc.finalize("head", rank=d)
    with pytest.raises(ValueError, match=r"\(m, d\)"):
        mean_loss_from_moments(moments.cross.copy(), moments)  # (d, m) by mistake
    assert mean_loss_from_moments(W, moments) == pytest.approx(moments.ref_loss(W))


# --------------------------------------------------------------------------------------
# TaskStats conversion
# --------------------------------------------------------------------------------------
def test_to_task_stats_matches_moments():
    d, m, n = 16, 5, 128
    H, Y, W = _dataset(d, m, n, seed=9)
    acc = MomentAccumulator(d, m, projection_rank=d, seed=0)
    _feed(acc, H, Y)
    moments = acc.finalize("action_head", rank=d)
    with pytest.raises(ValueError, match="reference weight"):
        moments.to_task_stats(task_id=0, budget_frac=1.0)

    moments.attach_reference(W)
    stats = moments.to_task_stats(task_id=3, budget_frac=0.5, floor=1e-6)
    assert stats.task_id == 3
    assert stats.layer == "action_head"
    assert stats.n == n
    assert np.allclose(stats.W_ref, W, atol=0)
    assert np.allclose(stats.G, moments.residual_corr(W), atol=0)
    assert stats.ref_loss == pytest.approx(moments.ref_loss(W), rel=1e-12)
    assert stats.sketch is moments.sketch

    # The registration-time reference weight survives a JSON round trip.
    restored = TaskMoments.from_dict(json.loads(json.dumps(moments.to_dict())))
    assert np.allclose(restored.W_ref, W, atol=0)
    assert restored.ref_loss(W) == pytest.approx(moments.ref_loss(W), rel=1e-12)
    assert np.allclose(restored.residual_corr(W), moments.residual_corr(W), atol=0)


# --------------------------------------------------------------------------------------
# Serialisation + memory model at the production geometry (d = 4096, m = 56, k = 64)
# --------------------------------------------------------------------------------------
def test_roundtrip_and_memory_at_production_geometry():
    d, m, k = 4096, 56, 64
    n = 256
    rng = np.random.default_rng(12)
    H = rng.normal(size=(n, d)).astype(np.float32)
    Y = rng.normal(size=(n, m)).astype(np.float32)

    acc = MomentAccumulator(
        d, m, projection_rank=128, seed=0, storage_dtype="float16"
    )
    acc.update(H, Y)
    moments = acc.finalize("action_head", rank=k)
    assert moments.dim == d and moments.target_dim == m and moments.rank == k
    assert moments.trace == pytest.approx(float(np.mean(np.sum(H.astype(np.float64) ** 2, axis=1))), rel=1e-6)

    # Memory: the dense d x d covariance would be 128 MiB; the certificate summary is
    # a few MiB.  The sketch alone must stay below 3 MiB (the explicit bar), and the
    # full float16-stored summary stays within ~2.5 MiB including the cross moment.
    sketch_bytes = moments.sketch_nbytes()
    assert sketch_bytes < 3 * 1024**2, f"sketch is {sketch_bytes / 1024**2:.2f} MiB"
    assert moments.nbytes() < 3 * 1024**2, f"summary is {moments.nbytes() / 1024**2:.2f} MiB"
    assert moments.nbytes() < (d * d * 8) / 8  # nowhere near the dense covariance

    # The dense helper is guarded against the production width.
    assert d > DENSE_GUARD_DIM == _DENSE_GUARD_FROM_PKG
    with pytest.raises(RuntimeError):
        moments.sigma_dense()

    # JSON-safe round trip (the certificate store serialises JSON).
    payload = json.dumps(moments.to_dict())
    restored = TaskMoments.from_dict(json.loads(payload))
    assert restored.layer == moments.layer
    assert restored.n == moments.n
    assert restored.storage_dtype == moments.storage_dtype
    assert np.array_equal(restored.mean, moments.mean)
    assert np.array_equal(restored.cross, moments.cross)
    assert restored.mean_yy == moments.mean_yy
    assert restored.trace == pytest.approx(moments.trace, rel=1e-12)
    assert np.allclose(_lam(restored), _lam(moments), rtol=0, atol=0)
    assert restored.nbytes() == moments.nbytes()

    # Also verify the float64-storage size, which is the worst case.
    acc64 = MomentAccumulator(d, m, projection_rank=128, seed=0, storage_dtype="float64")
    acc64.update(H, Y)
    moments64 = acc64.finalize("action_head", rank=k)
    assert moments64.sketch_nbytes() < 3 * 1024**2
    assert moments64.nbytes() < 6 * 1024**2


def test_accumulator_dict_roundtrip_and_continuation():
    d, m, n = 16, 3, 256
    H, Y, _ = _dataset(d, m, n, seed=13)
    H2, Y2, _ = _dataset(d, m, 64, seed=14)
    acc = MomentAccumulator(d, m, projection_rank=d, seed=5)
    _feed(acc, H, Y, chunk=53)
    state = json.loads(json.dumps(acc.to_dict()))
    restored = MomentAccumulator.from_dict(state)
    assert restored.n == acc.n

    acc.update(H2, Y2)
    restored.update(H2, Y2)
    a = acc.finalize("head", rank=d)
    b = restored.finalize("head", rank=d)
    assert np.array_equal(a.mean, b.mean)
    assert np.array_equal(a.cross, b.cross)
    assert a.trace == pytest.approx(b.trace, rel=1e-12)
    assert np.allclose(_lam(a), _lam(b), rtol=0, atol=1e-10 * _lam(a)[0])

    # An empty accumulator round-trips without any fitter state.
    empty = MomentAccumulator(d, m, projection_rank=d, seed=5)
    empty2 = MomentAccumulator.from_dict(json.loads(json.dumps(empty.to_dict())))
    assert empty2.n == 0
    empty2.update(H, Y)
    assert empty2.n == n
