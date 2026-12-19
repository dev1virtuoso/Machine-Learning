"""Algebraic invariants of the cellular-sheaf core.

These are the identities the whole method rests on: the cochain dimensions, the
Hodge energy ``x^T L x``, the block structure of the coboundary, the meaning of
``H^0``/``H^1`` for the constant sheaf, and the gauge-covariant transport used to
build global sections.
"""

from __future__ import annotations

import numpy as np
import pytest
from numpy.testing import assert_allclose

from conftest import make_cycle_graph, make_path_graph

from sheafscope.core.types import Edge, SheafGraph
from sheafscope.sheaf.cellular import (
    CellularSheaf,
    betti_1,
    connected_components,
    sections_from_vectors,
)
from sheafscope.sheaf.spectrum import compute_spectrum


class TestConstantSheafTopology:
    def test_path4_dim3_cochains_and_h1(self):
        graph = make_path_graph(4)
        sheaf = CellularSheaf.identity(graph, 3)
        assert sheaf.c0_dim == 4 * 3
        assert sheaf.c1_dim == 3 * 3
        assert betti_1(graph) == 0
        x = np.random.default_rng(0).standard_normal(sheaf.c0_dim)
        spectrum = compute_spectrum(sheaf, x)
        assert spectrum.betti_1 == 0
        # H^1 of the constant sheaf is R^{dim * b_1(G)}; a tree has b_1 = 0.
        assert spectrum.h1_dim == 3 * spectrum.betti_1 == 0
        assert spectrum.h0_dim == 3

    def test_cycle5_dim3_has_exactly_one_obstruction(self):
        graph = make_cycle_graph(5)
        sheaf = CellularSheaf.identity(graph, 3)
        assert betti_1(graph) == 1
        x = np.random.default_rng(1).standard_normal(sheaf.c0_dim)
        spectrum = compute_spectrum(sheaf, x)
        assert spectrum.betti_1 == 1
        assert spectrum.h0_dim == 3
        # dim H^1 = dim * b_1 = 3: one independent obstruction, in each galaxy
        # direction.
        assert spectrum.h1_dim == 3 == 3 * spectrum.betti_1

    def test_connected_components_and_betti_for_disconnected_graph(self):
        graph = SheafGraph(n_nodes=5, edges=[Edge(0, 1), Edge(1, 2), Edge(3, 4)], name="split")
        assert connected_components(graph) == [[0, 1, 2], [3, 4]]
        assert betti_1(graph) == 3 - 5 + 2 == 0


class TestGlobalSections:
    def test_transported_global_section_has_zero_energy(self):
        graph = make_path_graph(6)
        sheaf = CellularSheaf.identity(graph, 3)
        v = np.array([0.3, -1.2, 2.0])
        x = sheaf.pack([v.copy() for _ in range(graph.n_nodes)])
        energy = sheaf.energy(x, normalize=False)
        assert energy.total < 1e-18
        assert_allclose(energy.per_edge, 0.0, atol=1e-18)
        spectrum = compute_spectrum(sheaf, x)
        # The section lies exactly in ker(delta) = H^0.
        assert spectrum.h0_fraction > 1.0 - 1e-12
        assert spectrum.residual_energy < 1e-15

    def test_energy_equals_quadratic_form_unweighted(self):
        rng = np.random.default_rng(2)
        graph = make_path_graph(5)
        sheaf = CellularSheaf.identity(graph, 2)
        x = rng.standard_normal(sheaf.c0_dim)
        L = sheaf.laplacian_dense(weighted=False)
        # Materialised and matrix-free operators agree ...
        assert_allclose(sheaf.laplacian_matvec(x, weighted=False), L @ x, atol=1e-13)
        # ... and the energy is exactly the quadratic form x^T L x.
        assert_allclose(sheaf.energy(x, normalize=False).total, x @ L @ x, atol=1e-13)
        # L is symmetric PSD by construction.
        assert_allclose(L, L.T, atol=1e-15)
        assert np.all(np.linalg.eigvalsh(L) >= -1e-12)

    def test_energy_equals_quadratic_form_weighted(self):
        rng = np.random.default_rng(2)
        graph = make_path_graph(5)
        weights = rng.uniform(0.2, 3.0, graph.n_edges)
        sheaf = CellularSheaf.identity(graph, 2, weights=weights)
        x = rng.standard_normal(sheaf.c0_dim)
        L = sheaf.laplacian_dense(weighted=True)
        assert_allclose(sheaf.laplacian_matvec(x, weighted=True), L @ x, atol=1e-13)
        assert_allclose(sheaf.energy(x, normalize=False).total, x @ L @ x, atol=1e-13)
        assert np.all(np.linalg.eigvalsh(L) >= -1e-12)

    def test_weighted_matvec_regression_single_edge(self):
        # Regression for a fixed bug: for a single edge of weight w the sheaf
        # Laplacian is w * [[1, -1], [-1, 1]], so matvec must agree with the
        # dense operator (scaling by w, not sqrt(w)).
        graph = SheafGraph(n_nodes=2, edges=[Edge(0, 1)], name="edge")
        for w in (0.25, 4.0):
            sheaf = CellularSheaf.identity(graph, 1, weights=[w])
            x = np.array([1.0, 0.0])
            assert_allclose(sheaf.laplacian_dense() @ x, [w, -w], atol=1e-15)
            assert_allclose(sheaf.laplacian_matvec(x), [w, -w], atol=1e-15)
            assert_allclose(sheaf.energy(x, normalize=False).total, w, atol=1e-15)

    def test_weighted_matvec_regression_random_weights(self):
        rng = np.random.default_rng(11)
        graph = make_path_graph(7)
        sheaf = CellularSheaf.identity(graph, 2, weights=rng.uniform(0.1, 5.0, graph.n_edges))
        x = rng.standard_normal(sheaf.c0_dim)
        assert_allclose(sheaf.laplacian_matvec(x), sheaf.laplacian_dense() @ x, atol=1e-12)

    def test_energy_breakdown_attribution_is_consistent(self):
        rng = np.random.default_rng(3)
        graph = make_path_graph(6)
        sheaf = CellularSheaf.identity(graph, 3, weights=rng.uniform(0.5, 2.0, graph.n_edges))
        x = rng.standard_normal(sheaf.c0_dim)
        energy = sheaf.energy(x, normalize=False)
        # Each edge is split evenly between its two endpoints.
        assert_allclose(energy.per_node.sum(), energy.total, atol=1e-13)
        assert_allclose(energy.edge_share.sum(), 1.0, atol=1e-13)

    def test_doubling_all_weights_doubles_the_energy(self):
        rng = np.random.default_rng(4)
        graph = make_path_graph(5)
        w = rng.uniform(0.5, 2.0, graph.n_edges)
        sheaf_1 = CellularSheaf.identity(graph, 2, weights=w)
        sheaf_2 = CellularSheaf.identity(graph, 2, weights=2.0 * w)
        x = rng.standard_normal(sheaf_1.c0_dim)
        e1 = sheaf_1.energy(x, normalize=False).total
        e2 = sheaf_2.energy(x, normalize=False).total
        assert e1 > 0.0
        assert_allclose(e2, 2.0 * e1, rtol=1e-12)
        assert_allclose(sheaf_2.laplacian_dense(), 2.0 * sheaf_1.laplacian_dense(), atol=1e-13)


class TestCoboundary:
    def test_single_edge_identity_delta_is_I_minus_I(self):
        graph = SheafGraph(n_nodes=2, edges=[Edge(0, 1)], name="one-edge")
        sheaf = CellularSheaf.identity(graph, 3)
        delta = sheaf.coboundary()
        assert delta.row_dims.tolist() == [3]
        assert delta.col_dims.tolist() == [3, 3]
        dense = delta.to_dense()
        assert dense.shape == (3, 6)
        assert_allclose(dense, np.block([np.eye(3), -np.eye(3)]), atol=1e-15)
        u = np.array([1.0, 2.0, 3.0])
        v = np.array([0.5, -1.0, 2.0])
        stacked = np.concatenate([u, v])
        assert_allclose(delta.matvec(stacked), u - v, atol=1e-15)
        assert_allclose(delta.rmatvec(u - v), np.concatenate([u - v, -(u - v)]), atol=1e-15)

    def test_path_block_signs_match_edge_residuals(self):
        graph = make_path_graph(4)
        sheaf = CellularSheaf.identity(graph, 2)
        delta = sheaf.coboundary()
        assert delta.to_dense().shape == (sheaf.c1_dim, sheaf.c0_dim)
        x = np.arange(sheaf.c0_dim, dtype=float)
        parts = sheaf.unpack(x)
        expected = np.concatenate([parts[e.u] - parts[e.v] for e in graph.edges])
        assert_allclose(sheaf.residues(x), expected, atol=1e-15)
        assert_allclose(sheaf.residues(x), delta.to_dense() @ x, atol=1e-15)


def _rotation(seed: int, dim: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    q, r = np.linalg.qr(rng.standard_normal((dim, dim)))
    return q @ np.diag(np.sign(np.diag(r)))


class TestTransport:
    def test_identity_sheaf_transport_is_identity(self):
        sheaf = CellularSheaf.identity(make_path_graph(5), 3)
        v = np.array([0.5, -2.0, 1.0])
        for dst in (0, 1, 4):
            assert_allclose(sheaf.transport(0, dst, v), v, atol=1e-14)

    def test_disconnected_nodes_raise_keyerror(self):
        graph = SheafGraph(n_nodes=4, edges=[Edge(0, 1)], name="two-parts")
        sheaf = CellularSheaf.identity(graph, 2)
        with pytest.raises(KeyError):
            sheaf.transport(0, 3, np.ones(2))
        with pytest.raises(KeyError):
            sheaf.transport(2, 3, np.ones(2))


class TestAlignmentBuilder:
    def test_known_rotation_is_recovered_and_energy_zeroes(self):
        dim = 4
        rng = np.random.default_rng(7)
        r0 = _rotation(10, dim)
        r1 = _rotation(11, dim)
        a0 = rng.standard_normal((12, dim))
        a1 = rng.standard_normal((12, dim))
        graph = make_path_graph(3)
        sheaf = CellularSheaf.from_sections_alignment(
            graph,
            anchor_u={0: a0, 1: a1},
            anchor_v={1: a0 @ r0, 2: a1 @ r1},
            dims=dim,
            name="alignment",
        )
        # Procrustes on full-column-rank anchors recovers R_hat such that
        # A R_hat == A R exactly (up to numerical precision).
        assert np.linalg.norm(a0 @ sheaf.restriction(0)[0] - a0 @ r0) < 1e-8
        assert np.linalg.norm(a1 @ sheaf.restriction(1)[0] - a1 @ r1) < 1e-8
        # The section family transported by the known rotations is a global
        # section: delta x = 0.
        v = rng.standard_normal(dim)
        s1 = r0 @ v
        s2 = r1 @ s1
        x = sheaf.pack([v, s1, s2])
        assert sheaf.energy(x, normalize=False).total < 1e-12
        # Transport along the path composes the two recovered maps.
        assert_allclose(sheaf.transport(0, 2, v), s2, atol=1e-9)


class TestPackUnpack:
    def test_round_trip(self):
        sheaf = CellularSheaf.identity(make_path_graph(4), 3)
        rng = np.random.default_rng(8)
        sections = [rng.standard_normal(3) for _ in range(4)]
        packed = sheaf.pack(sections)
        assert packed.shape == (12,)
        for original, recovered in zip(sections, sheaf.unpack(packed)):
            assert_allclose(original, recovered, atol=1e-15)
        # Section dataclasses are accepted as well.
        packed2 = sheaf.pack(sections_from_vectors(sections))
        assert_allclose(packed2, packed, atol=1e-15)

    def test_wrong_section_dimension_raises(self):
        sheaf = CellularSheaf.identity(make_path_graph(4), 3)
        good = [np.zeros(3) for _ in range(4)]
        with pytest.raises(ValueError):
            sheaf.pack(good[:3])  # wrong number of sections
        bad = [np.zeros(2)] + good[1:]
        with pytest.raises(ValueError):
            sheaf.pack(bad)  # wrong stalk dimension
        with pytest.raises(ValueError):
            sheaf.unpack(np.zeros(sheaf.c0_dim - 1))
