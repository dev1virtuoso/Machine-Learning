"""Tests for :mod:`sheafscope.core.linalg` -- the numpy-only numerical primitives.

Each test is a mathematical invariant (orthogonality, variance capture, JL
distortion, isotonic optimality) rather than a smoke check.
"""

from __future__ import annotations

import numpy as np
import pytest
from numpy.testing import assert_allclose

from sheafscope.core.errors import NumericalError
from sheafscope.core.linalg import (
    cosine_similarity,
    jl_epsilon,
    orthogonal_procrustes,
    pairwise_cosine,
    participation_ratio,
    pava,
    project_jl,
    project_pca,
    safe_inverse,
    softmax,
    stable_rank,
    sym_eigh,
)


def _random_orthogonal(rng: np.random.Generator, d: int) -> np.ndarray:
    q, r = np.linalg.qr(rng.standard_normal((d, d)))
    # Fix the signs so the QR factor is a genuine orthogonal matrix, not just
    # orthogonal up to the diagonal sign choice of ``r``.
    return q @ np.diag(np.sign(np.diag(r)))


class TestSoftmax:
    def test_sums_to_one_and_is_shift_invariant(self):
        rng = np.random.default_rng(0)
        x = rng.standard_normal((4, 7))
        p = softmax(x)
        assert p.shape == x.shape
        assert np.all(p >= 0.0)
        assert_allclose(p.sum(axis=1), np.ones(4), atol=1e-14)
        # softmax(x + c) == softmax(x) for any scalar shift c.
        assert_allclose(softmax(x + 123.0), p, atol=1e-14)
        assert_allclose(softmax(x - 1e4), p, atol=1e-14)

    def test_stable_for_large_logits(self):
        p = softmax(np.array([-1000.0, 0.0, 1000.0]))
        assert np.all(np.isfinite(p))
        assert_allclose(p, np.array([0.0, 0.0, 1.0]), atol=1e-12)

    def test_axis_argument(self):
        x = np.array([[0.0, 0.0], [1.0, 1.0]])
        expected = np.array([[1.0, 1.0], [np.e, np.e]]) / (1.0 + np.e)
        assert_allclose(softmax(x, axis=0), expected, atol=1e-15)


class TestOrthogonalProcrustes:
    def test_recovers_rotation_and_is_orthogonal(self):
        rng = np.random.default_rng(1)
        a = rng.standard_normal((30, 5))
        r = _random_orthogonal(rng, 5)
        target = a @ r
        r_hat = orthogonal_procrustes(a, target)
        assert r_hat.shape == (5, 5)
        # Optimal map must be orthogonal, hence a metric isometry (axiom A4).
        assert_allclose(r_hat @ r_hat.T, np.eye(5), atol=1e-12)
        assert_allclose(r_hat.T @ r_hat, np.eye(5), atol=1e-12)
        assert np.linalg.norm(a @ r_hat - target) < 1e-8
        # ``a`` has full column rank, so the minimiser is unique: it is ``r``.
        assert_allclose(r_hat, r, atol=1e-8)

    def test_improper_rotation_is_recovered_too(self):
        rng = np.random.default_rng(2)
        a = rng.standard_normal((20, 4))
        r = _random_orthogonal(rng, 4)
        r[:, -1] *= -1.0  # det = -1: a reflection composed with a rotation
        r_hat = orthogonal_procrustes(a, a @ r)
        # The optimal orthogonal map is unique for full-rank ``a``; a "reflection
        # corrected" Procrustes variant would fail here.
        assert_allclose(a @ r_hat, a @ r, atol=1e-8)

    def test_degenerate_single_row_returns_identity(self):
        a = np.array([[0.3, -1.2, 2.0]])
        assert_allclose(orthogonal_procrustes(a, 2.0 * a), np.eye(3))
        c = np.array([[1.0, 0.0, 0.0]])
        assert_allclose(orthogonal_procrustes(c, c), np.eye(3))

    def test_unequal_stalk_dims_are_zero_padded(self):
        rng = np.random.default_rng(3)
        a = rng.standard_normal((10, 3))
        b = rng.standard_normal((10, 6))
        out = orthogonal_procrustes(a, b)
        assert out.shape == (3, 6)
        assert_allclose(out[3:, :], 0.0)
        assert_allclose(out[:, 3:], 0.0)
        # The active 3x3 block is still orthogonal.
        assert_allclose(out[:3, :3] @ out[:3, :3].T, np.eye(3), atol=1e-12)


class TestProjectPCA:
    def test_projector_is_orthonormal_and_captures_variance(self):
        rng = np.random.default_rng(4)
        x = rng.standard_normal((60, 9)) @ rng.standard_normal((9, 9))
        proj, mean, quality = project_pca(x, 3)
        assert proj.shape == (3, 9)
        assert mean.shape == (9,)
        assert_allclose(proj @ proj.T, np.eye(3), atol=1e-12)
        assert 0.0 < quality <= 1.0
        # Quality is exactly the captured-variance ratio of the data the
        # projector is fitted to, i.e. of ``x - mean``.
        s = np.linalg.svd(x - mean, compute_uv=False)
        assert_allclose(quality, np.sum(s[:3] ** 2) / np.sum(s**2), rtol=1e-12)
        # Metric non-expansiveness of the (orthogonal) projection.
        v = rng.standard_normal(9)
        assert np.linalg.norm(proj @ v) <= np.linalg.norm(v) + 1e-12

    def test_dim_at_least_d_returns_identity_with_quality_one(self):
        rng = np.random.default_rng(5)
        x = rng.standard_normal((10, 4))
        for dim in (4, 17):
            proj, mean, quality = project_pca(x, dim)
            assert proj.shape == (4, 4)
            assert_allclose(proj, np.eye(4), atol=1e-15)
            assert mean.shape == (4,)
            assert quality == 1.0

    def test_rank_deficient_input_stays_finite(self):
        # All rows identical: every direction captures no variance, but project_pca
        # must not return NaN quality.
        x = np.tile(np.array([1.0, 2.0, 3.0]), (5, 1))
        proj, _, quality = project_pca(x, 2)
        assert np.all(np.isfinite(proj))
        assert np.isfinite(quality)


class TestJohnsonLindenstrauss:
    def test_epsilon_decreases_with_dimension(self):
        eps = [jl_epsilon(dim, 50) for dim in (16, 64, 256, 1024)]
        assert all(a > b for a, b in zip(eps, eps[1:]))
        assert jl_epsilon(0, 10) == float("inf")
        assert jl_epsilon(256, 1) == jl_epsilon(256, 2)  # max(n,2) clamp

    def test_squared_norms_preserved_within_bound(self):
        d, dim, n = 512, 256, 50
        rng = np.random.default_rng(6)
        x = rng.standard_normal((n, d))
        proj = project_jl(d, dim, seed=7)
        assert proj.shape == (dim, d)
        ratios = np.sum((x @ proj.T) ** 2, axis=1) / np.sum(x**2, axis=1)
        eps = jl_epsilon(dim, n)
        assert abs(ratios.mean() - 1.0) < eps
        # Empirical Gaussian JL: deviations concentrate; 3*eps is a very safe
        # high-probability envelope for n=50 vectors.
        assert np.max(np.abs(ratios - 1.0)) < 3.0 * eps

    def test_seed_is_reproducible_and_seed_sensitive(self):
        assert_allclose(project_jl(20, 5, seed=0), project_jl(20, 5, seed=0))
        assert not np.allclose(project_jl(20, 5, seed=0), project_jl(20, 5, seed=1))


class TestPava:
    def test_known_small_example(self):
        # PAVA merges the violating pair (3, 1) into the weighted mean 2, so the
        # blocks are [3, 1] -> 2 and [2] -> 2.  The isotonic (least-squares)
        # projection is therefore [2, 2, 2]; the naive [3, 2, 2] is not even
        # monotone (3 > 2), so it cannot be the answer.
        assert_allclose(pava(np.array([3.0, 1.0, 2.0])), [2.0, 2.0, 2.0])

    def test_monotone_input_returned_unchanged(self):
        y = np.array([-2.0, 0.0, 0.5, 3.0, 3.0])
        assert_allclose(pava(y), y)

    def test_non_decreasing_and_weighted_mean_preserved(self):
        rng = np.random.default_rng(8)
        y = rng.standard_normal(50)
        w = rng.uniform(0.1, 3.0, 50)
        out = pava(y, w)
        assert np.all(np.diff(out) >= -1e-12)
        # PAVA is the weighted least-squares projection onto the monotone cone:
        # the weighted mean is its first moment, which must be preserved.
        assert_allclose(np.dot(w, out), np.dot(w, y), rtol=1e-12)
        # Least-squares optimality: any monotone competitor has larger cost.
        competitor = np.sort(y)  # feasible monotone competitor
        cost = lambda z: float(np.sum(w * (z - y) ** 2))  # noqa: E731
        assert cost(out) <= cost(competitor) + 1e-12

    def test_empty_input(self):
        assert pava(np.array([])).size == 0

    def test_weight_shape_mismatch_raises(self):
        with pytest.raises(ValueError):
            pava(np.array([1.0, 2.0]), np.array([1.0]))


class TestSimilarityMeasures:
    def test_cosine_similarity_edge_cases(self):
        a = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [1.0, 1.0, 0.0]])
        b = np.array([[1.0, 0.0, 0.0], [1.0, 0.0, 0.0], [-1.0, -1.0, 0.0]])
        assert_allclose(cosine_similarity(a, b), [1.0, 0.0, -1.0], atol=1e-12)
        assert_allclose(cosine_similarity(a, a), np.ones(3), atol=1e-12)

    def test_pairwise_cosine(self):
        rng = np.random.default_rng(9)
        a = rng.standard_normal((5, 7))
        m = pairwise_cosine(a)
        assert m.shape == (5, 5)
        assert_allclose(np.diag(m), np.ones(5), atol=1e-12)
        assert_allclose(m, m.T, atol=1e-12)
        b = rng.standard_normal((3, 7))
        m2 = pairwise_cosine(a, b)
        assert m2.shape == (5, 3)
        an = a / np.linalg.norm(a, axis=1, keepdims=True)
        bn = b / np.linalg.norm(b, axis=1, keepdims=True)
        assert_allclose(m2, an @ bn.T, atol=1e-12)
        # Orthonormal rows => identity Gram matrix.
        assert_allclose(pairwise_cosine(np.eye(3)), np.eye(3), atol=1e-12)


class TestRankMeasures:
    def test_participation_ratio(self):
        assert_allclose(participation_ratio([1.0, 1.0, 1.0, 1.0]), 4.0)
        assert_allclose(participation_ratio([5.0]), 1.0)
        assert_allclose(participation_ratio([2.0, 0.0, 0.0]), 1.0)
        w = np.array([1.0, 2.0, 3.0])
        assert_allclose(participation_ratio(2.0 * w), participation_ratio(w))
        assert participation_ratio([]) == 0.0

    def test_stable_rank(self):
        assert_allclose(stable_rank([1.0, 1.0, 1.0, 1.0]), 4.0)
        assert_allclose(stable_rank([3.0, 0.0, 0.0]), 1.0)
        assert_allclose(stable_rank([2.0, 1.0, 1.0]), (4.0 + 1.0 + 1.0) / 4.0)
        assert stable_rank([0.0, 0.0]) == 0.0


class TestSymEigh:
    def test_sorts_ascending_and_reconstructs(self):
        rng = np.random.default_rng(10)
        a = rng.standard_normal((6, 6))
        m = a + a.T
        evals, evecs = sym_eigh(m)
        assert np.all(np.diff(evals) >= -1e-12)
        assert_allclose(evals, np.linalg.eigvalsh(m), atol=1e-10)
        assert_allclose(evecs @ np.diag(evals) @ evecs.T, m, atol=1e-10)
        assert_allclose(evecs.T @ evecs, np.eye(6), atol=1e-12)

    def test_rejects_bad_input(self):
        with pytest.raises(ValueError):
            sym_eigh(np.zeros((2, 3)))
        with pytest.raises(NumericalError):
            sym_eigh(np.array([[1.0, np.nan], [np.nan, 1.0]]))


class TestSafeInverse:
    def test_rank_deficient_matrix(self):
        a = np.array([[1.0, 2.0], [2.0, 4.0]])  # rank 1
        inv = safe_inverse(a)
        assert_allclose(inv, np.linalg.pinv(a), atol=1e-12)
        assert_allclose(a @ inv @ a, a, atol=1e-12)
        assert_allclose(inv, inv.T, atol=1e-12)

    def test_full_rank_matrix_is_inverted(self):
        a = np.array([[2.0, 0.0], [0.0, 4.0]])
        assert_allclose(safe_inverse(a) @ a, np.eye(2), atol=1e-12)
