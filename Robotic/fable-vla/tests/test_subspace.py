"""Tests for covariance sketches, streaming moments and principal angles."""

import numpy as np
import pytest

from fable.theory.subspace import (
    CovarianceSketch,
    StreamingMoments,
    effective_rank,
    fit_covariance_sketch,
    mean_cos2,
    principal_angles,
    subspace_drift,
    update_geometry,
)


def test_full_sketch_reconstructs_covariance():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(300, 7))
    sketch = fit_covariance_sketch(X, rank=0)
    sigma = X.T @ X / len(X)
    reconstructed = (sketch.U * sketch.lam[None, :]) @ sketch.U.T
    assert np.allclose(reconstructed, sigma, atol=1e-10)


def test_truncated_sketch_tracks_residual_mass():
    rng = np.random.default_rng(1)
    X = rng.normal(size=(300, 9)) * np.linspace(3, 0.1, 9)
    sketch = fit_covariance_sketch(X, rank=3)
    assert sketch.rank == 3
    assert sketch.rank_mass <= sketch.trace + 1e-12
    assert sketch.residual_mass > 0
    assert not sketch.is_exact


def test_full_sketch_is_exact():
    rng = np.random.default_rng(2)
    sketch = fit_covariance_sketch(rng.normal(size=(200, 5)), rank=0)
    assert sketch.is_exact


def test_quadratic_matches_dense():
    rng = np.random.default_rng(3)
    X = rng.normal(size=(150, 6))
    sketch = fit_covariance_sketch(X, rank=0)
    sigma = X.T @ X / len(X)
    D = rng.normal(size=(3, 6))
    assert sketch.quadratic(D) == pytest.approx(float(np.trace(D @ sigma @ D.T)), abs=1e-10)


def test_streaming_moments_match_batch():
    rng = np.random.default_rng(4)
    X = rng.normal(size=(100, 5))
    Y = rng.normal(size=(100, 3))
    batch = StreamingMoments(5, 3).update(X, Y)
    streamed = StreamingMoments(5, 3)
    for start in range(0, 100, 17):
        streamed.update(X[start : start + 17], Y[start : start + 17])
    assert np.allclose(batch.sigma, streamed.sigma)
    assert np.allclose(batch.cross, streamed.cross)
    assert batch.n == streamed.n == 100
    sketch = streamed.sketch(rank=0)
    assert np.allclose((sketch.U * sketch.lam[None, :]) @ sketch.U.T, batch.sigma, atol=1e-10)


def test_principal_angles_known_configurations():
    basis = np.eye(6)[:, :3]
    assert np.allclose(principal_angles(basis, basis), 0.0, atol=1e-8)
    orthogonal = np.eye(6)[:, 3:]
    assert np.allclose(principal_angles(basis, orthogonal), np.pi / 2, atol=1e-8)
    # 45-degree rotation of one basis vector
    other = basis.copy()
    c, s = np.cos(np.pi / 4), np.sin(np.pi / 4)
    other[:, 0] = c * np.eye(6)[:, 0] + s * np.eye(6)[:, 3]
    angles = principal_angles(basis, other)
    # two columns are unchanged (angle 0); the rotated one contributes pi/4
    assert angles[:2] == pytest.approx(0.0, abs=1e-6)
    assert angles.max() == pytest.approx(np.pi / 4, abs=1e-6)


def test_mean_cos2_and_drift():
    basis = np.eye(5)[:, :2]
    assert mean_cos2(basis, basis) == pytest.approx(1.0)
    assert subspace_drift(basis, basis) == pytest.approx(0.0, abs=1e-8)
    assert mean_cos2(basis, np.eye(5)[:, 2:4]) == pytest.approx(0.0, abs=1e-8)


def test_effective_rank():
    rng = np.random.default_rng(5)
    U, _ = np.linalg.qr(rng.normal(size=(6, 6)))
    V, _ = np.linalg.qr(rng.normal(size=(6, 6)))
    full = U @ np.diag([1, 1, 1, 1, 1, 1]) @ V.T
    assert effective_rank(full) == pytest.approx(6.0, rel=1e-6)
    rank_one = U[:, :1] @ np.diag([3.0]) @ V[:, :1].T
    assert effective_rank(rank_one) == pytest.approx(1.0, rel=1e-6)


def test_update_geometry():
    rng = np.random.default_rng(6)
    U = np.eye(8)[:, :3]
    sketch = CovarianceSketch(U=U, lam=np.array([3.0, 2.0, 1.0]), trace=6.0, n=100)
    aligned = np.zeros((4, 8))
    aligned[:, 0] = 1.0  # entirely inside the old subspace
    geom = update_geometry(aligned, sketch)
    assert geom["energy_in_old_subspace"] == pytest.approx(0.25, rel=1e-6) or geom["max_cos2"] > 0.99
    outside = np.zeros((4, 8))
    outside[:, 5] = 1.0
    assert update_geometry(outside, sketch)["max_cos2"] < 1e-8


def test_sketch_serialisation_roundtrip():
    rng = np.random.default_rng(7)
    sketch = fit_covariance_sketch(rng.normal(size=(80, 4)), rank=2)
    clone = CovarianceSketch.from_dict(sketch.to_dict())
    assert np.allclose(clone.U, sketch.U)
    assert np.allclose(clone.lam, sketch.lam)
    assert clone.trace == pytest.approx(sketch.trace)
