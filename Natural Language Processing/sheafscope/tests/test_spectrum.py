"""Tests for :mod:`sheafscope.sheaf.spectrum` -- Hodge theory of the sheaf Laplacian.

The central closed forms are derived in comments next to the assertions: for the
constant sheaf on the complete graph the harmonics fractions have an exact
expression in terms of the mean stalk vector.
"""

from __future__ import annotations

import numpy as np
import pytest
from numpy.testing import assert_allclose

from conftest import make_complete_graph, make_cycle_graph, make_path_graph, random_unit_vectors

from sheafscope.core.types import Edge, SheafGraph
from sheafscope.sheaf.cellular import CellularSheaf
from sheafscope.sheaf.spectrum import compute_spectrum, spectral_bisection


class TestCompleteGraphClosedForm:
    def test_h1_fraction_and_residual_ratio_equal_one_minus_mean_norm_sq(self):
        # Constant sheaf on K_n with stalk dimension d:
        #   (L x)_i = sum_{j != i} (v_i - v_j) = n v_i - sum_j v_j,
        # so L = n*I - (1 1^T) (x) I_d with eigenvalues 0 (multiplicity d, the
        # global sections) and n (multiplicity (n-1)d).  Hence lambda_max = n,
        # and   sum_{i<j} ||v_i - v_j||^2 = n^2 (1 - ||mean||^2)  for unit
        # vectors.  With ||x||^2 = n this gives
        #   h0_fraction     = ||P_harm x||^2 / ||x||^2 = ||mean||^2,
        #   residual_ratio  = energy / (||x||^2 lambda_max) = 1 - ||mean||^2.
        n, dim = 6, 4
        graph = make_complete_graph(n)
        sheaf = CellularSheaf.identity(graph, dim)
        vectors = random_unit_vectors(n, dim, seed=0)
        x = sheaf.pack(list(vectors))
        spectrum = compute_spectrum(sheaf, x)
        expected = 1.0 - float(np.sum(vectors.mean(axis=0) ** 2))
        assert 0.0 < expected < 1.0
        assert_allclose(spectrum.h1_fraction, expected, atol=1e-9)
        assert_allclose(spectrum.residual_ratio, expected, atol=1e-9)
        assert spectrum.h0_dim == dim
        assert_allclose(spectrum.lambda_max, n, atol=1e-9)

    def test_harmonic_section_is_the_mean(self):
        n, dim = 5, 3
        sheaf = CellularSheaf.identity(make_complete_graph(n), dim)
        vectors = random_unit_vectors(n, dim, seed=1)
        spectrum = compute_spectrum(sheaf, sheaf.pack(list(vectors)))
        mean = vectors.mean(axis=0)
        harmonic = np.asarray(spectrum.harmonic_section)
        for block in sheaf.unpack(harmonic):
            assert_allclose(block, mean, atol=1e-10)


class TestTwoNodeObstruction:
    def test_identical_nodes_have_zero_obstruction(self):
        sheaf = CellularSheaf.identity(make_path_graph(2), 3)
        v = np.array([1.0, -2.0, 0.5])
        spectrum = compute_spectrum(sheaf, sheaf.pack([v, v]))
        assert spectrum.h1_fraction <= 1e-12
        assert spectrum.residual_energy < 1e-24
        assert spectrum.h1_dim == 0  # tree => b_1 = 0

    def test_orthogonal_nodes_have_half_obstruction(self):
        # x = (u, v) with u perp v and ||u|| = ||v|| = 1.  kernel = {(w, w)},
        # nearest global section w = (u+v)/2 has ||w||^2 = 1/2, so
        # h0_fraction = 2 * (1/2) / 2 = 1/2 and h1_fraction = 1/2.
        dim = 5
        u = np.zeros(dim)
        u[0] = 1.0
        v = np.zeros(dim)
        v[1] = 1.0
        sheaf = CellularSheaf.identity(make_path_graph(2), dim)
        spectrum = compute_spectrum(sheaf, sheaf.pack([u, v]))
        assert_allclose(spectrum.h1_fraction, 0.5, atol=1e-12)
        assert_allclose(spectrum.h0_fraction, 0.5, atol=1e-12)


class TestSpectrumInvariants:
    def test_fraction_decomposition_h0_dim_and_dense_spectrum(self):
        graph = make_path_graph(7)
        sheaf = CellularSheaf.identity(graph, 3)
        x = np.random.default_rng(1).standard_normal(sheaf.c0_dim)
        spectrum = compute_spectrum(sheaf, x)
        assert_allclose(spectrum.h0_fraction + spectrum.h1_fraction, 1.0, atol=1e-12)
        # A connected graph has only the constant global sections: dim H^0 = 3.
        assert spectrum.h0_dim == 3
        assert spectrum.n_zero_modes == 3
        assert spectrum.spectral_gap > 0.0
        L = sheaf.laplacian_dense()
        dense = np.linalg.eigvalsh(0.5 * (L + L.T))
        assert np.all(dense >= -1e-12)
        assert_allclose(spectrum.smallest_eigenvalues, dense[: spectrum.smallest_eigenvalues.size], atol=1e-10)
        assert_allclose(spectrum.lambda_max, dense[-1], atol=1e-10)

    def test_residual_energy_matches_quadratic_form(self):
        # Unweighted here: ``laplacian_matvec(weighted=True)`` currently applies
        # sqrt(w) instead of w (see tests/test_sheaf_algebra.py), so a weighted
        # spectrum's ``residual_energy`` is not yet the quadratic form x^T L x.
        rng = np.random.default_rng(2)
        sheaf = CellularSheaf.identity(make_cycle_graph(8), 2)
        x = rng.standard_normal(sheaf.c0_dim)
        spectrum = compute_spectrum(sheaf, x)
        assert_allclose(spectrum.residual_energy, x @ sheaf.laplacian_dense() @ x, atol=1e-12)
        assert spectrum.residual_energy > 0.0


class TestKrylovPath:
    def test_forced_krylov_matches_dense_on_small_graph(self):
        # ``method="krylov"`` forces the operator path even below the dense
        # threshold, so a small graph can exercise the full Lanczos/summary code.
        sheaf = CellularSheaf.identity(make_path_graph(8), 1)
        x = np.random.default_rng(3).standard_normal(sheaf.c0_dim)
        dense = compute_spectrum(sheaf, x, method="dense", max_modes=8)
        krylov = compute_spectrum(sheaf, x, method="krylov", max_modes=8)
        assert krylov.method == "krylov"
        assert krylov.c0_dim == dense.c0_dim
        assert krylov.h0_dim == dense.h0_dim
        assert_allclose(krylov.h1_fraction, dense.h1_fraction, atol=1e-6)

    def test_krylov_matches_dense_above_512(self):
        # Star graph with c0 just above the dense threshold (512).  Its
        # Laplacian has spectrum {0, 1 (multiplicity n-2), n}; the Krylov space
        # is finite, so Lanczos recovers the exact low spectrum and this is a
        # deterministic cross-check of the operator path against dense eigh.
        n = 520
        graph = SheafGraph(n_nodes=n, edges=[Edge(0, i) for i in range(1, n)], name="star")
        sheaf = CellularSheaf.identity(graph, 1)
        assert sheaf.c0_dim > 512
        x = np.random.default_rng(4).standard_normal(sheaf.c0_dim)
        dense = compute_spectrum(sheaf, x, method="dense", max_modes=8)
        krylov = compute_spectrum(sheaf, x, method="krylov", max_modes=8)
        assert dense.h0_dim == krylov.h0_dim == 1
        assert krylov.method == "krylov"
        assert_allclose(krylov.h1_fraction, dense.h1_fraction, atol=1e-6)
        assert_allclose(krylov.lambda_max, dense.lambda_max, rtol=1e-6)
        # The auto method uses the exact closed form for a uniform identity
        # sheaf (L = L_G (x) I_d), which is cheaper and exact.
        auto = compute_spectrum(sheaf, x, max_modes=8)
        assert auto.method == "closed_form"
        assert_allclose(auto.h1_fraction, dense.h1_fraction, atol=1e-9)


class TestClosedFormFastPath:
    def test_closed_form_matches_dense_for_uniform_identity(self):
        # The closed-form path uses L = L_G (x) I_d: the graph-Laplacian
        # spectrum tiled d times and the per-component mean as the harmonic
        # projection.  It must reproduce the explicit dense computation.
        rng = np.random.default_rng(5)
        sheaf = CellularSheaf.identity(make_cycle_graph(9), 4, weights=rng.uniform(0.5, 2.0, 9))
        assert sheaf.is_uniform_identity
        x = rng.standard_normal(sheaf.c0_dim)
        dense = compute_spectrum(sheaf, x, method="dense")
        closed = compute_spectrum(sheaf, x, method="closed_form")
        auto = compute_spectrum(sheaf, x)  # auto takes the fast path
        for spectrum in (closed, auto):
            assert spectrum.method == "closed_form"
            assert spectrum.h0_dim == dense.h0_dim
            assert spectrum.h1_dim == dense.h1_dim
            assert spectrum.betti_1 == dense.betti_1
            assert spectrum.n_zero_modes == dense.n_zero_modes
            assert_allclose(spectrum.h0_fraction, dense.h0_fraction, atol=1e-9)
            assert_allclose(spectrum.h1_fraction, dense.h1_fraction, atol=1e-9)
            assert_allclose(spectrum.residual_energy, dense.residual_energy, atol=1e-9)
            assert_allclose(spectrum.residual_ratio, dense.residual_ratio, atol=1e-9)
            assert_allclose(spectrum.lambda_max, dense.lambda_max, atol=1e-12)
            assert_allclose(spectrum.spectral_gap, dense.spectral_gap, atol=1e-12)
            assert_allclose(spectrum.harmonic_section, dense.harmonic_section, atol=1e-9)
            assert_allclose(spectrum.node_obstruction, dense.node_obstruction, atol=1e-9)
        assert closed.extra.get("closed_form") is True

    def test_non_identity_sheaf_does_not_use_closed_form(self):
        graph = make_path_graph(4)
        dim = 3
        rotation = np.linalg.qr(np.random.default_rng(0).standard_normal((dim, dim)))[0]
        maps = [(np.eye(dim), np.eye(dim)) for _ in range(graph.n_edges)]
        maps[1] = (rotation, np.eye(dim))
        sheaf = CellularSheaf(graph, [dim] * graph.n_nodes, maps, name="sheaf")
        assert sheaf.is_uniform_identity is False
        x = np.random.default_rng(6).standard_normal(sheaf.c0_dim)
        assert compute_spectrum(sheaf, x).method == "dense"


class TestSpectralBisection:
    def test_labels_and_cut_ratio_range(self):
        sheaf = CellularSheaf.identity(make_cycle_graph(8), 2)
        assignment, cut_ratio = spectral_bisection(sheaf)
        assert assignment.shape == (8,)
        assert set(np.unique(assignment).tolist()).issubset({-1, 1})
        assert 0.0 <= cut_ratio <= 1.0
        assert np.sum(assignment == 1) >= 1
        assert np.sum(assignment == -1) >= 1

    def test_two_cliques_connected_by_a_bridge_are_split(self):
        # Barbell: two triangles {0,1,2} and {3,4,5} joined by the bridge (2,3).
        edges = [
            Edge(0, 1), Edge(1, 2), Edge(0, 2),
            Edge(3, 4), Edge(4, 5), Edge(3, 5),
            Edge(2, 3),
        ]
        graph = SheafGraph(n_nodes=6, edges=edges, name="barbell")
        sheaf = CellularSheaf.identity(graph, 1)
        assignment, cut_ratio = spectral_bisection(sheaf)
        left = set(assignment[:3].tolist())
        right = set(assignment[3:].tolist())
        assert len(left) == 1 and len(right) == 1
        assert left != right
        # Only the bridge crosses the cut: 1 of 7 unit-weight edges.
        assert_allclose(cut_ratio, 1.0 / 7.0, atol=1e-12)
