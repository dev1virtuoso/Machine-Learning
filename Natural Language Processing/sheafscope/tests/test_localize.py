"""Tests for :mod:`sheafscope.sheaf.localize` -- attributing obstruction to edges/nodes."""

from __future__ import annotations

import numpy as np
import pytest
from numpy.testing import assert_allclose

from conftest import make_path_graph

from sheafscope.core.types import SheafGraph
from sheafscope.sheaf.cellular import CellularSheaf
from sheafscope.sheaf.localize import (
    edge_table,
    greedy_min_inconsistent_set,
    localize,
    node_ranking,
)
from sheafscope.sheaf.spectrum import compute_spectrum


def _concentrated_case():
    """Path of 7 nodes, stalk dim 3; sections are v on {0,1,2} and w on {3,4,5,6}.

    Therefore only edge (2, 3) -- index 2 -- carries any gluing energy.  The
    asymmetric split (3 vs 4 nodes) also makes the per-node Hodge obstruction
    strictly ordered instead of tied.
    """
    graph = make_path_graph(7)
    sheaf = CellularSheaf.identity(graph, 3)
    v = np.array([1.0, 0.0, -1.0])
    w = np.array([0.0, 2.0, 1.0])
    x = sheaf.pack([v, v, v, w, w, w, w])
    return sheaf, x


def _reduced_sheaf(sheaf: CellularSheaf, removed: list[int]) -> CellularSheaf:
    """Identity sheaf on the same nodes with the ``removed`` edges deleted."""
    removed_set = set(removed)
    edges = [edge for i, edge in enumerate(sheaf.graph.edges) if i not in removed_set]
    graph = SheafGraph(n_nodes=sheaf.graph.n_nodes, edges=edges, name="reduced")
    return CellularSheaf.identity(graph, [int(d) for d in sheaf.node_dims], name="reduced")


class TestEnergyConcentration:
    def test_edge_table_ranks_the_mismatched_edge_first(self):
        sheaf, x = _concentrated_case()
        table = edge_table(sheaf, x, top_k=3)
        assert table[0]["edge"] == 2
        assert (table[0]["u"], table[0]["v"]) == (2, 3)
        total = sheaf.energy(x, normalize=False).total
        assert_allclose(table[0]["energy"], total, rtol=1e-12)
        assert_allclose(table[0]["share"], 1.0, atol=1e-12)
        # Every other edge is exactly compatible.
        assert table[1]["energy"] == 0.0

    def test_localize_concentrates_on_the_mismatched_edge(self):
        sheaf, x = _concentrated_case()
        spectrum = compute_spectrum(sheaf, x)
        # quantile=0.9 puts the hot-edge threshold strictly above the zero-energy
        # edges, so the failure cluster is exactly the obstructed edge.
        result = localize(sheaf, x, spectrum, quantile=0.9)
        assert result.edge_rank[0] == 2
        assert_allclose(result.support_size, 1.0, atol=1e-12)
        assert len(result.clusters) == 1
        cluster = result.clusters[0]
        assert cluster.edges == [2]
        assert cluster.nodes == [2, 3]
        assert_allclose(cluster.share, 1.0, atol=1e-12)
        assert cluster.severity == "critical"

    def test_default_localize_contains_the_endpoints(self):
        sheaf, x = _concentrated_case()
        spectrum = compute_spectrum(sheaf, x)
        result = localize(sheaf, x, spectrum)
        assert any(2 in c.nodes and 3 in c.nodes for c in result.clusters)
        assert_allclose(result.support_size, 1.0, atol=1e-12)
        assert result.edge_rank[0] == 2

    def test_zero_energy_support_is_finite(self):
        sheaf = CellularSheaf.identity(make_path_graph(4), 2)
        x = sheaf.pack([np.ones(2)] * 4)
        spectrum = compute_spectrum(sheaf, x)
        result = localize(sheaf, x, spectrum)
        assert np.isfinite(result.support_size)
        assert result.support_size == 1.0


class TestNodeRanking:
    def test_nodes_are_sorted_by_obstruction_with_bounded_shares(self):
        sheaf, x = _concentrated_case()
        spectrum = compute_spectrum(sheaf, x)
        ranking = node_ranking(sheaf, x, spectrum, top_k=4)
        obstructions = [row["obstruction"] for row in ranking]
        assert obstructions == sorted(obstructions, reverse=True)
        assert sum(row["share"] for row in ranking) <= 1.0 + 1e-12
        # Harmonic section = mean = (3v + 4w)/7, so the Hodge residual norm is
        # 4/7 ||v-w|| on the "v" side and 3/7 ||v-w|| on the "w" side: the three
        # "v" nodes rank strictly above every "w" node.
        assert {row["node"] for row in ranking[:3]} == {0, 1, 2}
        assert ranking[0]["obstruction"] > ranking[-1]["obstruction"]

    def test_full_ranking_shares_sum_to_one(self):
        sheaf, x = _concentrated_case()
        spectrum = compute_spectrum(sheaf, x)
        ranking = node_ranking(sheaf, x, spectrum, top_k=7)
        assert len(ranking) == 7
        assert_allclose(sum(row["share"] for row in ranking), 1.0, atol=1e-12)


class TestGreedyMinInconsistentSet:
    def test_removing_the_reported_edges_reduces_energy(self):
        sheaf, x = _concentrated_case()
        removed = greedy_min_inconsistent_set(sheaf, x)
        assert 2 in removed
        reduced = _reduced_sheaf(sheaf, removed)
        # The same section is still a valid C^0 cochain on the reduced graph.
        before = sheaf.energy(x, normalize=False).total
        after = reduced.energy(x, normalize=False).total
        assert before > 0.0
        assert after < before
        assert after <= 1e-12  # deleting edge (2, 3) makes the family global

    def test_no_edges_returns_empty(self):
        graph = SheafGraph(n_nodes=3, edges=[], name="empty")
        sheaf = CellularSheaf.identity(graph, 1)
        assert greedy_min_inconsistent_set(sheaf, np.zeros(3, dtype=float)) == []
