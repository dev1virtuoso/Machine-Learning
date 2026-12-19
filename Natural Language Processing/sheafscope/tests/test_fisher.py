"""Tests for :mod:`sheafscope.geometry.fisher` -- Fisher--Rao information geometry.

The Hellinger embedding ``p -> 2 sqrt(p)`` is the key differential-geometric fact:
it is an isometry from the simplex (with the Fisher--Rao metric) into a sphere of
radius 2, so the exact geodesic distance and the linear (chordal) sheaf energy are
related by ``d_FR = 2 arccos(BC)`` and ``chordal_energy = 8 (1 - BC)``.
"""

from __future__ import annotations

import numpy as np
import pytest
from numpy.testing import assert_allclose

from sheafscope.core.errors import NumericalError
from sheafscope.geometry.fisher import (
    SparseDistribution,
    bhattacharyya_coefficient,
    chordal_energy,
    embed_distributions,
    fisher_information_categorical,
    fisher_information_gaussian,
    fisher_rao_distance,
    fisher_rao_distance_sq,
    fisher_rao_gaussian,
    hellinger_embedding,
)


def _simplex_points(n: int, dim: int, *, seed: int = 0, alpha: float = 0.8) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.dirichlet(np.full(dim, alpha), size=n)


class TestFisherRaoDistance:
    def test_symmetry_and_identity_of_indiscernibles(self):
        rng = np.random.default_rng(0)
        for _ in range(20):
            p = rng.dirichlet(np.ones(9))
            q = rng.dirichlet(np.ones(9))
            assert_allclose(fisher_rao_distance(p, q), fisher_rao_distance(q, p), atol=1e-15)
            # d(p, p) = 0: arccos(1) is evaluated to ~1e-8 accuracy near BC=1.
            assert fisher_rao_distance(p, p) < 1e-6
            assert fisher_rao_distance(p, q) > 1e-6

    def test_triangle_inequality_on_200_random_triples(self):
        points = _simplex_points(600, 10, seed=1)
        max_violation = 0.0
        for k in range(200):
            p, q, r = points[3 * k], points[3 * k + 1], points[3 * k + 2]
            violation = fisher_rao_distance(p, r) - (
                fisher_rao_distance(p, q) + fisher_rao_distance(q, r)
            )
            max_violation = max(max_violation, violation)
        assert max_violation <= 1e-9

    def test_distance_is_bounded_by_pi(self):
        # The simplex embeds in a sphere of radius 2; the maximal geodesic
        # distance (disjoint support) is 2 * arccos(0) = pi.
        p = np.array([1.0, 0.0])
        q = np.array([0.0, 1.0])
        assert_allclose(fisher_rao_distance(p, q), np.pi, atol=1e-12)


class TestHellingerRelations:
    def test_chordal_energy_equals_eight_one_minus_bc_and_hellinger_distance_sq(self):
        p = np.array([0.2, 0.3, 0.1, 0.4])
        q = np.array([0.1, 0.2, 0.4, 0.3])
        bc = bhattacharyya_coefficient(p, q)
        chord = chordal_energy(p, q)
        direct = float(np.sum((hellinger_embedding(p) - hellinger_embedding(q)) ** 2))
        assert_allclose(chord, 8.0 * (1.0 - bc), rtol=1e-13)
        assert_allclose(chord, direct, rtol=1e-13)

    def test_small_perturbation_fr_squared_is_the_chordal_energy(self):
        rng = np.random.default_rng(2)
        p = rng.dirichlet(np.full(8, 1.0))
        q = p + 1e-3 * rng.standard_normal(p.size)
        q = np.clip(q, 0.0, None)
        q /= q.sum()
        d2 = fisher_rao_distance_sq(p, q)
        chord = chordal_energy(p, q)
        # d_FR^2 = 4 theta^2 and chordal = 8(1 - cos theta) = 4 theta^2 - theta^4/3...
        # so the relative difference is theta^2 / 12 ~ 1e-6 for eps = 1e-3.
        assert chord > 0.0
        assert abs(d2 - chord) / chord < 5e-3


class TestSparseDistribution:
    def test_renormalises_on_construction(self):
        d = SparseDistribution(np.array([0, 1, 2]), np.array([2.0, 1.0, 1.0]))
        assert_allclose(d.probs, [0.5, 0.25, 0.25], atol=1e-15)
        assert d.probs.sum() == pytest.approx(1.0)

    def test_merges_duplicate_ids(self):
        d = SparseDistribution(np.array([0, 1, 1]), np.array([0.5, 0.3, 0.2]))
        assert d.ids.tolist() == [0, 1]
        assert_allclose(d.probs, [0.5, 0.5], atol=1e-15)
        assert d.probs.sum() == pytest.approx(1.0)

    def test_from_dense_top_k_reports_tail_mass(self):
        dense = np.array([0.6, 0.25, 0.1, 0.05])
        d = SparseDistribution.from_dense(dense, top_k=2)
        assert d.support_size == 2
        assert_allclose(d.ids, [0, 1])
        assert_allclose(d.probs, [0.6 / 0.85, 0.25 / 0.85], atol=1e-15)
        assert_allclose(d.tail_mass, 0.15, atol=1e-15)

    def test_fr_distance_agrees_with_dense_when_support_is_complete(self):
        rng = np.random.default_rng(3)
        for _ in range(10):
            p = rng.dirichlet(np.ones(12))
            q = rng.dirichlet(np.ones(12))
            sp = SparseDistribution.from_dense(p)
            sq = SparseDistribution.from_dense(q)
            assert_allclose(sp.fr_distance(sq), fisher_rao_distance(p, q), atol=1e-6)

    def test_kl_non_negative_and_js_symmetric_bounded(self):
        rng = np.random.default_rng(4)
        for _ in range(10):
            p = rng.dirichlet(np.ones(9))
            q = rng.dirichlet(np.ones(9))
            sp = SparseDistribution.from_dense(p)
            sq = SparseDistribution.from_dense(q)
            assert sp.kl(sq) >= 0.0
            assert sq.kl(sp) >= 0.0
            js_pq = sp.js(sq)
            js_qp = sq.js(sp)
            assert_allclose(js_pq, js_qp, atol=1e-12)
            assert 0.0 <= js_pq <= np.log(2) + 1e-12

    def test_disjoint_support_js_is_ln2_and_merged_renormalises(self):
        p = SparseDistribution(np.array([0, 1]), np.array([0.6, 0.4]))
        q = SparseDistribution(np.array([2, 3]), np.array([0.8, 0.2]))
        support, pp, qq = p.merged(q)
        assert support.tolist() == [0, 1, 2, 3]
        assert pp.sum() == pytest.approx(1.0)
        assert qq.sum() == pytest.approx(1.0)
        assert_allclose(pp[:2], [0.6, 0.4], atol=1e-15)
        assert_allclose(qq[2:], [0.8, 0.2], atol=1e-15)
        assert_allclose(p.js(q), np.log(2), atol=1e-9)

    def test_invalid_input_is_rejected(self):
        with pytest.raises(ValueError):
            SparseDistribution(np.array([]), np.array([]))
        with pytest.raises(NumericalError):
            SparseDistribution(np.array([0, 1]), np.array([-0.1, 1.1]))
        with pytest.raises(NumericalError):
            SparseDistribution(np.array([0, 1]), np.array([0.0, 0.0]))
        with pytest.raises(NumericalError):
            SparseDistribution(np.array([0, 1]), np.array([np.nan, 1.0]))


class TestFisherInformation:
    def test_categorical_fisher_information_is_diag_one_over_p(self):
        p = np.array([0.2, 0.3, 0.5])
        assert_allclose(fisher_information_categorical(p), np.diag(1.0 / p), rtol=1e-13)
        # Unnormalised input is normalised first, so the identity is in
        # probability coordinates.
        assert_allclose(fisher_information_categorical(2.0 * p), np.diag(1.0 / p), rtol=1e-13)

    def test_gaussian_fisher_information(self):
        assert_allclose(fisher_information_gaussian(1.0, 2.0), [[0.25, 0.0], [0.0, 0.5]], atol=1e-15)
        with pytest.raises(ValueError):
            fisher_information_gaussian(0.0, 0.0)

    def test_fisher_rao_gaussian_zero_symmetric_and_linearisation(self):
        assert fisher_rao_gaussian(0.3, 1.2, 0.3, 1.2) == 0.0
        d_forward = fisher_rao_gaussian(0.1, 1.0, 0.5, 2.0)
        d_backward = fisher_rao_gaussian(0.5, 2.0, 0.1, 1.0)
        assert_allclose(d_forward, d_backward, atol=1e-15)
        # Linearisation around (mu, sigma): for small perturbations
        #   arccosh(1 + z) ~ sqrt(2z), so with z = num/den,
        #   d_FR^2 ~ 4 * num / den = 2 (dmu^2 + 2 dsigma^2) / (sigma1 sigma2).
        dmu, dsigma = 1e-4, 1e-4
        d = fisher_rao_gaussian(0.0, 1.0, dmu, 1.0 + dsigma)
        expected_sq = 2.0 * (dmu**2 + 2.0 * dsigma**2) / (1.0 * (1.0 + dsigma))
        assert_allclose(d**2, expected_sq, rtol=1e-5)
        with pytest.raises(ValueError):
            fisher_rao_gaussian(0.0, 0.0, 0.0, 1.0)
        with pytest.raises(ValueError):
            fisher_rao_gaussian(0.0, 1.0, 0.0, -1.0)


class TestEmbedDistributions:
    def test_returns_n_by_dim_and_preserves_distance_ordering_exactly(self):
        # With dim == union support the Hellinger embedding is applied verbatim,
        # so the embedded Euclidean distances are the chordal energies and their
        # correlation with the exact FR distances is essentially 1.
        rng = np.random.default_rng(5)
        vocab = 10
        dists = [SparseDistribution.from_dense(rng.dirichlet(np.full(vocab, 1.0))) for _ in range(8)]
        coords = embed_distributions(dists, vocab)
        assert coords.shape == (8, vocab)
        fr, eu = [], []
        for i in range(8):
            for j in range(i + 1, 8):
                fr.append(dists[i].fr_distance(dists[j]))
                eu.append(float(np.linalg.norm(coords[i] - coords[j])))
        assert np.corrcoef(fr, eu)[0, 1] > 0.99
        # And the embedded Euclidean distances are the chordal energies exactly.
        for i, j in ((0, 1), (2, 7)):
            embedded = float(np.linalg.norm(coords[i] - coords[j]))
            assert_allclose(embedded, np.sqrt(dists[i].chordal_distance_sq(dists[j])), rtol=1e-12)

    def test_projection_preserves_ordering_approximately(self):
        # dim < union support: a seeded Johnson--Lindenstrauss projection is used.
        rng = np.random.default_rng(5)
        vocab = 14
        dists = [SparseDistribution.from_dense(rng.dirichlet(np.full(vocab, 1.2))) for _ in range(10)]
        dim = 10
        coords = embed_distributions(dists, dim)
        assert coords.shape == (10, dim)
        fr, eu = [], []
        for i in range(10):
            for j in range(i + 1, 10):
                fr.append(dists[i].fr_distance(dists[j]))
                eu.append(float(np.linalg.norm(coords[i] - coords[j])))
        # JL is only approximate: the ordering is preserved but not exactly.
        assert np.corrcoef(fr, eu)[0, 1] > 0.5
        ratios = np.asarray(eu) / np.asarray(fr)
        assert 0.3 < float(np.mean(ratios)) < 3.0
