"""Tests for :mod:`sheafscope.core.lanczos` -- the iterative eigensolvers.

The dense branch is checked against a full ``np.linalg.eigh``; the Lanczos
branch is checked on an ``n = 600`` matrix whose *low* spectrum is simple and
well separated, which is the regime the solver's residual gate is designed for.
"""

from __future__ import annotations

import numpy as np
import pytest
from numpy.testing import assert_allclose

from sheafscope.core.lanczos import eigen_summary, lanczos_smallest, power_iteration


def _well_separated_psd(n: int = 600, seed: int = 0) -> np.ndarray:
    """Symmetric PSD ``n x n`` matrix with a designed, non-degenerate low spectrum.

    A generic graph Laplacian is PSD but its low spectrum is a dense cluster at
    the bulk edge (the gap between the third and fourth eigenvalue is ~1e-2 of
    the spectral radius), so the library's strict ``1e-8`` residual gate becomes
    seed-dependent there.  Here the spectrum is ``{0, 1, 2}`` followed by a gap
    to ``[10, 14]``, with an isolated ``lambda_max = 20`` so that power
    iteration also converges: the three smallest eigenpairs are simple and
    separated, which is exactly what makes a Lanczos test deterministic.
    """
    rng = np.random.default_rng(seed)
    q, _ = np.linalg.qr(rng.standard_normal((n, n)))
    lam = np.empty(n)
    lam[0], lam[1], lam[2] = 0.0, 1.0, 2.0
    lam[3:-1] = 10.0 + 4.0 * np.linspace(0.0, 1.0, n - 4)
    lam[-1] = 20.0
    a = (q * lam) @ q.T
    return 0.5 * (a + a.T)


class TestDenseSummary:
    def test_smallest_eigenpairs_and_lambda_max_match_dense(self):
        rng = np.random.default_rng(0)
        b = rng.standard_normal((40, 40))
        a = b.T @ b  # random symmetric PSD, size 40 (< dense threshold)
        summary = eigen_summary(lambda v: a @ v, 40, k=3)
        evals = np.asarray(summary["eigenvalues"])
        evecs = np.asarray(summary["eigenvectors"])
        dense = np.linalg.eigvalsh(a)
        assert evals.shape == (3,)
        assert_allclose(evals, dense[:3], atol=1e-10)
        assert_allclose(evecs.T @ evecs, np.eye(3), atol=1e-10)
        for i in range(3):
            v = evecs[:, i]
            assert np.linalg.norm(a @ v - evals[i] * v) < 1e-8
        assert_allclose(summary["lambda_max"], dense[-1], atol=1e-10)

    def test_default_k_is_one(self):
        rng = np.random.default_rng(1)
        b = rng.standard_normal((20, 20))
        a = b.T @ b
        summary = eigen_summary(lambda v: a @ v, 20)
        assert np.asarray(summary["eigenvalues"]).shape == (1,)
        assert_allclose(summary["eigenvalues"][0], np.linalg.eigvalsh(a)[0], atol=1e-10)


class TestLanczosLarge:
    def test_three_smallest_eigenpairs_on_n600(self):
        n = 600
        a = _well_separated_psd(n)
        evals, evecs = lanczos_smallest(lambda x: a @ x, n, k=3)
        dense = np.linalg.eigvalsh(a)
        assert evals.shape == (3,)
        assert evecs.shape == (n, 3)
        assert_allclose(evals, dense[:3], atol=1e-6)
        # Eigenvector residual, not just eigenvalue accuracy.
        for i in range(3):
            assert np.linalg.norm(a @ evecs[:, i] - evals[i] * evecs[:, i]) < 1e-8
        assert_allclose(evecs.T @ evecs, np.eye(3), atol=1e-10)

    def test_eigen_summary_takes_the_krylov_branch_above_threshold(self):
        n = 600
        a = _well_separated_psd(n)
        dense = np.linalg.eigvalsh(a)
        summary = eigen_summary(lambda v: a @ v, n, k=3, dense_threshold=512)
        assert_allclose(np.asarray(summary["eigenvalues"]), dense[:3], atol=1e-6)
        assert_allclose(summary["lambda_max"], dense[-1], atol=1e-6)

    def test_k_out_of_range_raises(self):
        a = np.eye(10)
        with pytest.raises(ValueError):
            lanczos_smallest(lambda v: a @ v, 10, k=0)
        with pytest.raises(ValueError):
            lanczos_smallest(lambda v: a @ v, 10, k=11)
        with pytest.raises(ValueError):
            lanczos_smallest(lambda v: a @ v, 0, k=1)


class TestPowerIteration:
    def test_matches_largest_eigenvalue(self):
        n = 200
        rng = np.random.default_rng(2)
        q, _ = np.linalg.qr(rng.standard_normal((n, n)))
        # Largest eigenvalue 100, the rest in [1, 10]: a clear spectral gap makes
        # power iteration converge deterministically.
        lam = np.empty(n)
        lam[0] = 100.0
        lam[1:] = np.linspace(1.0, 10.0, n - 1)
        a = (q * lam) @ q.T
        a = 0.5 * (a + a.T)
        found = power_iteration(lambda v: a @ v, n, seed=1)
        assert_allclose(found, np.linalg.eigvalsh(a)[-1], atol=1e-8)

    def test_zero_operator_returns_zero(self):
        assert power_iteration(lambda v: np.zeros_like(v), 8) == 0.0
