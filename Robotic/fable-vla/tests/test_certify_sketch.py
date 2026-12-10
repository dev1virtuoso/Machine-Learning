"""Tests for bounded-gap spectral sketches (fable.certify.sketch)."""

import numpy as np
import pytest

from fable.certify.sketch import (
    SpectralSketch,
    SpectrumFitter,
    estimate_storage_bytes,
    exact_sketch_from_covariance,
)


# --------------------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------------------
def _decaying_data(n=400, d=32, seed=0, decay=(2.0, 0.1), mean=0.5):
    """Gaussian features with a decaying spectrum and a non-zero mean."""
    rng = np.random.default_rng(seed)
    eig = np.linspace(decay[0] ** 2, decay[1] ** 2, d) ** 0.5
    q, _ = np.linalg.qr(rng.standard_normal((d, d)))
    L = q @ np.diag(eig)
    X = rng.standard_normal((n, d)) @ L.T + mean
    return X


def _exact(d=32, seed=0, rank=None):
    X = _decaying_data(seed=seed, d=d)
    cov = X.T @ X / X.shape[0]
    return cov, exact_sketch_from_covariance(cov, d if rank is None else rank)


def _principal_angle_deg(U, V):
    s = np.clip(np.linalg.svd(U.T @ V, compute_uv=False), -1.0, 1.0)
    return float(np.degrees(np.arccos(s)).max())


def _dense_truth(cov, D, G=None):
    value = float(np.trace(D @ cov @ D.T))
    if G is not None:
        value += 2.0 * float(np.sum(D * G))
    return value


# --------------------------------------------------------------------------------------
# exactness of the randomized range finder
# --------------------------------------------------------------------------------------
def test_exact_sketch_matches_eigh():
    cov, sketch = _exact(d=32, rank=32)
    lam = np.sort(np.linalg.eigvalsh(cov))[::-1]
    assert sketch.rank == 32
    assert sketch.trace == pytest.approx(float(np.trace(cov)), rel=1e-12)
    assert np.max(np.abs(sketch.lam - lam)) <= 1e-9 * max(1.0, lam[0])
    assert sketch.residual_mass == pytest.approx(0.0, abs=1e-10)
    assert sketch.is_exact


def test_fitter_projection_rank_equal_dim_is_exact():
    """With a full-rank orthonormal projection the fitter reproduces eigh exactly."""
    d = 32
    X = _decaying_data(n=320, d=d, seed=3)
    cov = X.T @ X / X.shape[0]
    lam = np.sort(np.linalg.eigvalsh(cov))[::-1]

    fitter = SpectrumFitter(d, d, seed=3)
    for start in range(0, X.shape[0], 40):
        fitter.update(X[start : start + 40])
    sketch = fitter.finalize(d)

    assert sketch.trace == pytest.approx(float(np.trace(cov)), rel=1e-12)
    assert np.max(np.abs(sketch.lam - lam)) <= 1e-9 * max(1.0, lam[0])
    _, U_true = np.linalg.eigh(cov)
    U_true = U_true[:, ::-1]
    assert _principal_angle_deg(sketch.U, U_true) <= 1e-3
    assert sketch.is_exact
    assert sketch.rank == d


def test_streaming_fit_equals_batch_fit():
    d = 24
    X = _decaying_data(n=240, d=d, seed=5)
    batch = SpectrumFitter(d, 24, seed=9)
    batch.update(X)
    stream = SpectrumFitter(d, 24, seed=9)
    for start in range(0, 240, 17):
        stream.update(X[start : start + 17])
    a, b = batch.finalize(16), stream.finalize(16)
    assert a.rank == b.rank == 16
    assert a.trace == pytest.approx(b.trace, rel=1e-12)
    assert np.allclose(a.lam, b.lam, rtol=1e-10, atol=1e-12)
    # Eigenvectors match up to sign.
    assert np.allclose(np.abs(np.sum(a.U * b.U, axis=0)), 1.0, atol=1e-9)


def test_fitter_never_materialises_d2():
    d = 64
    fitter = SpectrumFitter(d, 16, seed=1)
    fitter.update(_decaying_data(n=32, d=d, seed=1))
    for name, value in vars(fitter).items():
        if isinstance(value, np.ndarray):
            assert value.shape != (d, d), f"fitter stored a d^2 array in {name!r}"
    assert fitter._A.shape == (d, 16)


def test_fitter_serialisation_roundtrip():
    d = 16
    X = _decaying_data(n=128, d=d, seed=2)
    fitter = SpectrumFitter(d, 8, seed=4)
    fitter.update(X[:64])
    raw = fitter.to_dict()
    restored = SpectrumFitter.from_dict(raw)
    assert restored.to_dict() == raw
    restored.update(X[64:])
    fitter.update(X[64:])
    assert np.allclose(fitter.finalize(8).lam, restored.finalize(8).lam, rtol=1e-12)


# --------------------------------------------------------------------------------------
# bound validity
# --------------------------------------------------------------------------------------
def test_exact_sketch_bound_is_valid_over_250_random_cases():
    rng = np.random.default_rng(11)
    cov, sketch = _exact(d=32, rank=32)
    for _ in range(250):
        D = rng.normal(size=(4, 32)) * 0.3
        G = rng.normal(size=(4, 32)) * 0.2
        true = _dense_truth(cov, D, G)
        pred = sketch.predict(D, G)
        assert pred.pred == pytest.approx(true, rel=1e-10, abs=1e-12)
        assert pred.upper >= true - 1e-10
        assert pred.gap >= -1e-12
        assert pred.upper == pytest.approx(pred.quad + pred.residual + abs(pred.cross), rel=1e-12)


def test_truncated_exact_sketch_bound_is_valid_over_250_random_cases():
    rng = np.random.default_rng(12)
    cov, full = _exact(d=32, rank=32)
    trunc = full.truncated(8)
    assert trunc.rank == 8
    assert trunc.residual_mass > 0.0
    assert not trunc.is_exact
    assert trunc.trace == full.trace
    for _ in range(250):
        D = rng.normal(size=(4, 32)) * 0.4
        G = rng.normal(size=(4, 32)) * 0.2
        true = _dense_truth(cov, D, G)
        pred = trunc.predict(D, G)
        assert pred.upper >= true - 1e-10
        assert pred.quad <= float(np.trace(D @ cov @ D.T)) + 1e-10


def test_fitted_r_less_than_d_bound_is_conservative():
    """Empirically conservative for r < d (see the module docstring for the scope)."""
    rng = np.random.default_rng(13)
    d = 24
    X = _decaying_data(n=3000, d=d, seed=13, decay=(3.0, 0.05))
    cov = X.T @ X / X.shape[0]
    fitter = SpectrumFitter(d, 12, seed=13)
    fitter.update(X)
    sketch = fitter.finalize(6)
    assert sketch.residual_mass > 0.0
    for _ in range(250):
        D = rng.normal(size=(4, d)) * 0.3
        pred = sketch.predict(D, None)
        assert pred.upper + 1e-10 >= float(np.trace(D @ cov @ D.T))
    # adversarial: rows on the estimated eigenbasis
    for j in range(sketch.rank):
        D = sketch.U[:, j : j + 1].T.copy()
        assert sketch.predict(D, None).upper + 1e-10 >= float(np.trace(D @ cov @ D.T))


# --------------------------------------------------------------------------------------
# lossy storage
# --------------------------------------------------------------------------------------
def test_fp16_storage_keeps_bound_valid_with_reported_gap():
    rng = np.random.default_rng(14)
    cov, exact = _exact(d=32, rank=32)
    # Rebuild with the fp16 storage path (the same eager quantisation finalize uses).
    import dataclasses

    stored = SpectralSketch.from_dict(dataclasses.replace(exact, storage_dtype="float16").to_dict())
    assert stored.storage_dtype == "float16"
    assert stored.quantization_slack > 0.0
    assert not stored.is_exact
    assert stored.residual_mass >= stored.quantization_slack
    assert stored.nbytes() < exact.nbytes()
    gap_exact = 0.0
    gap_stored = 0.0
    for _ in range(200):
        D = rng.normal(size=(4, 32)) * 0.3
        G = rng.normal(size=(4, 32)) * 0.2
        true = _dense_truth(cov, D, G)
        pred = stored.predict(D, G)
        assert pred.upper >= true - 1e-10
        gap_stored += pred.gap
        gap_exact += exact.predict(D, G).gap
    assert gap_stored > gap_exact  # the reported gap widened to pay for fp16
    # A truncation of the quantised sketch stays valid as well.
    truncated = stored.truncated(8)
    for _ in range(100):
        D = rng.normal(size=(4, 32)) * 0.3
        assert truncated.predict(D).upper >= float(np.trace(D @ cov @ D.T)) - 1e-10


def test_storage_bytes_d4096_k64():
    d, k = 4096, 64
    expected = 2 * (d * k + k) + 8
    assert estimate_storage_bytes(d, k) == expected
    U = np.zeros((d, k))
    U[np.arange(k), np.arange(k)] = 1.0
    sketch = SpectralSketch(
        U=U, lam=np.full(k, 1.0), trace=float(d), n=10, storage_dtype="float16"
    )
    assert sketch.nbytes() == expected
    dense = 8 * d * d
    assert dense / sketch.nbytes() == pytest.approx(dense / expected, rel=1e-12)
    assert dense / sketch.nbytes() > 255.0  # ~256x smaller than the dense covariance
    assert estimate_storage_bytes(d, k, "float64") == 8 * (d * k + k) + 8
    assert estimate_storage_bytes(d, k, "float32") == 4 * (d * k + k) + 8
    with pytest.raises(ValueError):
        estimate_storage_bytes(d, k, "bfloat16")


# --------------------------------------------------------------------------------------
# serialisation integrity
# --------------------------------------------------------------------------------------
def test_serialisation_roundtrip_and_tamper_detection():
    cov, sketch = _exact(d=16, rank=8)
    raw = sketch.to_dict()
    restored = SpectralSketch.from_dict(raw)
    assert restored.to_dict() == raw
    assert restored.trace == sketch.trace
    assert np.array_equal(restored.U, sketch.U)

    tampered = sketch.to_dict()
    tampered["U"][0][0] += 0.25
    with pytest.raises(ValueError):
        SpectralSketch.from_dict(tampered)

    tampered = sketch.to_dict()
    tampered["trace"] = float(tampered["trace"]) * 0.5
    with pytest.raises(ValueError):
        SpectralSketch.from_dict(tampered)

    tampered = sketch.to_dict()
    del tampered["integrity"]
    with pytest.raises(ValueError):
        SpectralSketch.from_dict(tampered)


# --------------------------------------------------------------------------------------
# degenerate inputs
# --------------------------------------------------------------------------------------
def test_degenerate_inputs():
    empty = SpectrumFitter(0, 4, seed=0).finalize(4)
    assert empty.dim == 0 and empty.rank == 0
    assert empty.trace == 0.0
    assert empty.predict(np.zeros((0, 0))).upper == 0.0
    # empty sketches survive serialisation too (both d = 0 and rank = 0)
    assert SpectralSketch.from_dict(empty.to_dict()).to_dict() == empty.to_dict()

    unfed = SpectrumFitter(8, 4, seed=0).finalize(4)
    assert unfed.rank == 0 and unfed.trace == 0.0 and unfed.residual_mass == 0.0
    unfed_serialised = SpectralSketch.from_dict(unfed.to_dict())
    assert unfed_serialised.rank == 0 and unfed_serialised.dim == 8

    _, sketch8 = _exact(d=8, rank=8)
    zero = sketch8.predict(np.zeros((2, 8)))
    assert zero.pred == 0.0 and zero.upper == 0.0 and zero.gap == 0.0

    # rank clamping and validation
    fitter = SpectrumFitter(8, 4, seed=0)
    fitter.update(_decaying_data(n=32, d=8, seed=0))
    assert fitter.finalize(99).rank == 4
    with pytest.raises(ValueError):
        fitter.update(np.zeros((2, 5)))
    with pytest.raises(ValueError):
        fitter.update(np.full((2, 8), np.nan))
    with pytest.raises(ValueError):
        sketch8.predict(np.zeros((2, 7)))
    with pytest.raises(ValueError):
        sketch8.predict(np.zeros((2, 8)), np.zeros((3, 8)))
    with pytest.raises(ValueError):
        SpectralSketch(U=np.zeros((4, 1)), lam=np.array([1.0]), trace=-1.0)
