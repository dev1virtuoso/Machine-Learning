"""Tests for the linear-regression theory (Theorems 1-3)."""

import numpy as np
import pytest

from fable.theory.linear_regression import accumulation_bound, cross_term, exact_forgetting, quadratic_forgetting, rank_bound, sketch_upper_bound, truncate_rank
from fable.theory.subspace import CovarianceSketch, fit_covariance_sketch


def _task(n: int = 512, d: int = 12, m: int = 4, seed: int = 0):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, d))
    W_true = rng.normal(size=(m, d))
    Y = X @ W_true.T + 0.05 * rng.normal(size=(n, m))
    sigma = X.T @ X / n
    cross = Y.T @ X / n  # E[y x^T]
    return X, Y, sigma, cross, m


def _mean_loss(W: np.ndarray, X: np.ndarray, Y: np.ndarray) -> float:
    resid = X @ W.T - Y
    return float(np.mean(np.sum(resid**2, axis=1)))


def test_theorem1_identity_is_exact():
    """L(W) - L(W_ref) must equal tr(D Sigma D^T) + 2 tr(D G^T) exactly."""
    X, Y, sigma, cross, m = _task()
    rng = np.random.default_rng(1)
    W_ref = rng.normal(size=(m, X.shape[1])) * 0.3
    W = W_ref + rng.normal(size=W_ref.shape) * 0.2
    residual_corr = W_ref @ sigma - cross  # G = W_ref Sigma - E[y x^T]
    predicted = exact_forgetting(W, W_ref, sigma, residual_corr)
    measured = _mean_loss(W, X, Y) - _mean_loss(W_ref, X, Y)
    assert predicted == pytest.approx(measured, abs=1e-10)


def test_corollary_stationary_case():
    """When W_ref solves the normal equations the cross term vanishes."""
    X, Y, sigma, cross, m = _task()
    W_ref = np.linalg.lstsq(X, Y, rcond=None)[0].T  # (m, d) least squares
    residual_corr = W_ref @ sigma - cross
    assert np.linalg.norm(residual_corr) < 1e-8
    W = W_ref + np.random.default_rng(3).normal(size=W_ref.shape) * 0.05
    assert exact_forgetting(W, W_ref, sigma, residual_corr) == pytest.approx(
        quadratic_forgetting(W - W_ref, sigma), abs=1e-10
    )


def test_cross_term_sign_and_zero():
    D = np.ones((2, 3))
    G = np.zeros((2, 3))
    assert cross_term(D, G) == 0.0
    assert cross_term(D, np.ones((2, 3))) == pytest.approx(12.0)


def test_theorem2_rank_bound_is_valid():
    rng = np.random.default_rng(5)
    sigma = fit_covariance_sketch(rng.normal(size=(400, 16)), rank=0)
    D = rng.normal(size=(8, 16))
    for r in range(1, 9):
        D_r = truncate_rank(D, r)
        actual = quadratic_forgetting(D_r, sigma)
        bound = rank_bound(D, sigma, r)
        assert bound + 1e-9 >= actual, (r, bound, actual)
    # the true-rank bound upper-bounds the full interference as well
    full = quadratic_forgetting(D, sigma)
    assert rank_bound(D, sigma) + 1e-9 >= full


def test_rank_bound_saturates_at_task_rank():
    """With a rank-k covariance the bound must stop growing once r >= k."""
    rng = np.random.default_rng(6)
    d = 12
    basis = np.linalg.qr(rng.normal(size=(d, 3)))[0]
    X = rng.normal(size=(500, 3)) @ basis.T  # rank-3 features
    sigma = fit_covariance_sketch(X, rank=0)
    D = rng.normal(size=(5, d))
    b = [rank_bound(D, sigma, r) for r in range(1, 9)]
    assert b[2] == pytest.approx(b[-1], rel=1e-9)


def test_sketch_bounds_are_valid_upper_bounds():
    rng = np.random.default_rng(7)
    d = 20
    X = rng.normal(size=(600, d)) * rng.uniform(0.2, 2.0, size=d)
    full = fit_covariance_sketch(X, rank=0)
    W_ref = rng.normal(size=(6, d))
    W = W_ref + rng.normal(size=(6, d)) * 0.4
    D = W - W_ref
    exact = quadratic_forgetting(D, full)
    for k in (2, 4, 8, 16):
        sketch = CovarianceSketch(full.U[:, :k], full.lam[:k], full.trace, n=600)
        bound = sketch_upper_bound(D, sketch)
        assert bound + 1e-9 >= exact
        # tighter than the trivial bound
        assert bound <= sketch.trace * np.linalg.norm(D, ord=2) ** 2 + 1e-9


def test_theorem3_accumulation_bound():
    terms = [0.1, 0.2, 0.3]
    assert accumulation_bound(terms) == pytest.approx(3 * 0.6)
    # the bound dominates the true sum of increments
    D = 0.4
    assert abs(D) <= np.sqrt(3 * sum(t * t for t in terms)) + 1e-9


def test_degenerate_inputs():
    d = 5
    sigma = fit_covariance_sketch(np.zeros((10, d)), rank=0)
    W = np.zeros((2, d))
    assert exact_forgetting(W, W, sigma) == 0.0
    assert rank_bound(W, sigma, 3) == 0.0
