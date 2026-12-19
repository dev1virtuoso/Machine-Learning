"""Tests for :mod:`sheafscope.sheaf.axioms` -- executable versions of the axioms.

The checks are run on a concrete analysis, exactly as the CLI does, and the tests
verify both directions: coherent analyses pass, and deliberately broken
restriction maps are caught.
"""

from __future__ import annotations

import json

import numpy as np
import pytest

from numpy.testing import assert_allclose

from conftest import make_path_graph

from sheafscope.core.types import Edge, SheafGraph
from sheafscope.sheaf.axioms import AxiomCheck, check_axioms, compare_reports
from sheafscope.sheaf.cellular import CellularSheaf
from sheafscope.sheaf.spectrum import compute_spectrum


def _coherent_setup():
    """Identity sheaf on a path with a genuine global section (constant stalk)."""
    graph = make_path_graph(5)
    sheaf = CellularSheaf.identity(graph, 3)
    v = np.array([0.4, -1.0, 2.0])
    x = sheaf.pack([v.copy() for _ in range(graph.n_nodes)])
    spectrum = compute_spectrum(sheaf, x)
    return sheaf, x, spectrum


class TestCoherentIdentitySheaf:
    def test_a1_through_a5_all_pass(self):
        sheaf, x, _ = _coherent_setup()
        report = check_axioms(sheaf, x)
        for axiom_id in ("A1", "A2", "A3", "A4", "A5"):
            check = report.by_id(axiom_id)
            assert check is not None, f"missing axiom {axiom_id}"
            assert check.passed is True, f"{axiom_id} failed: {check.detail}"
            assert check.status == "PASS"
        assert report.passed is True
        assert report.n_failed == 0
        assert report.n_nodes == 5
        assert report.n_edges == 4

    def test_a3_gluing_residual_is_numerically_zero(self):
        sheaf, x, _ = _coherent_setup()
        report = check_axioms(sheaf, x)
        a3 = report.by_id("A3")
        assert a3 is not None and a3.value is not None
        assert a3.value < 1e-8

    def test_a6_is_informational_when_an_obstructed_spectrum_is_passed(self):
        sheaf, _, _ = _coherent_setup()
        x = np.random.default_rng(0).standard_normal(sheaf.c0_dim)  # incoherent
        spectrum = compute_spectrum(sheaf, x)
        report = check_axioms(sheaf, x, spectrum=spectrum)
        a6 = report.by_id("A6")
        assert a6 is not None
        assert a6.passed is None
        assert a6.status == "INFO"
        assert a6.value is not None and a6.value > 0.0
        assert not np.isinf(a6.value)

    def test_coherent_section_with_spectrum_reports_full_coherence(self):
        # Regression for a fixed bug: a perfectly coherent analysis has zero
        # edge energy, so A6's participation ratio must be guarded (support = 1)
        # instead of dividing by sum(share^2) == 0.
        sheaf, x, spectrum = _coherent_setup()
        report = check_axioms(sheaf, x, spectrum=spectrum)
        a6 = report.by_id("A6")
        assert a6 is not None
        assert a6.passed is None
        assert_allclose(a6.value, 1.0, atol=1e-12)
        assert report.passed

    def test_a7_added_only_when_timing_is_supplied(self):
        sheaf, x, _ = _coherent_setup()
        before = check_axioms(sheaf, x)
        assert before.by_id("A7") is None
        after = check_axioms(sheaf, x, elapsed_ms=3.0, time_budget_ms=10.0)
        a7 = after.by_id("A7")
        assert a7 is not None and a7.passed is True
        over = check_axioms(sheaf, x, elapsed_ms=30.0, time_budget_ms=10.0)
        assert over.by_id("A7").passed is False

    def test_summary_contains_pass_lines(self):
        sheaf, x, _ = _coherent_setup()
        report = check_axioms(sheaf, x)
        summary = report.summary()
        assert "PASS" in summary
        assert "ALL CHECKS PASSED" in summary
        for axiom_id in ("A1", "A2", "A3", "A4", "A5"):
            assert axiom_id in summary

    def test_to_dict_is_json_serialisable(self):
        sheaf, x, _ = _coherent_setup()
        report = check_axioms(sheaf, x)
        payload = json.dumps(report.to_dict())
        decoded = json.loads(payload)
        assert decoded["passed"] is True
        assert decoded["n_failed"] == 0
        assert len(decoded["checks"]) == len(report.checks)
        # Individual checks are JSON-safe too (the HTTP API returns them).
        for check in report.checks:
            json.dumps(check.to_dict())


class TestBrokenMapsAreDetected:
    def test_scaled_restriction_map_fails_metric_compatibility(self):
        # Identity maps except edge 1 whose u-side map is scaled by 2: it expands
        # squared norms by 4, so it is not metric-nonexpansive (axiom A4).
        graph = make_path_graph(4)
        dim = 2
        maps = [(np.eye(dim), np.eye(dim)) for _ in range(graph.n_edges)]
        maps[1] = (2.0 * np.eye(dim), np.eye(dim))
        sheaf = CellularSheaf(graph, [dim] * graph.n_nodes, maps, name="sheaf")
        report = check_axioms(sheaf, np.zeros(sheaf.c0_dim))
        a4 = report.by_id("A4")
        assert a4 is not None
        assert a4.passed is False
        assert a4.value is not None and a4.value >= 4.0 - 1e-9
        assert "FAIL" in report.summary()
        assert report.passed is False

    def test_non_identity_maps_declared_as_identity_fail_a2(self):
        # A2 is the functoriality/identity-block check for sheaves declared in
        # the identity family.  A rotation is an isometry (A4 passes) but it is
        # not the identity map, so A2 must catch it.
        graph = make_path_graph(3)
        dim = 2
        rotation = np.array([[0.0, -1.0], [1.0, 0.0]])  # 90 degrees
        maps = [(rotation, np.eye(dim)) for _ in range(graph.n_edges)]
        sheaf = CellularSheaf(graph, [dim] * graph.n_nodes, maps, name="identity")
        report = check_axioms(sheaf, np.zeros(sheaf.c0_dim))
        a2 = report.by_id("A2")
        assert a2 is not None
        assert a2.passed is False
        assert a2.value is not None and a2.value > 1e-9
        # The rotation is orthogonal, so metric compatibility is not violated.
        assert report.by_id("A4").passed is True


class TestReportHelpers:
    def test_by_id_and_compare_reports(self):
        sheaf, x, _ = _coherent_setup()
        left = check_axioms(sheaf, x)
        right = check_axioms(sheaf, x)
        assert left.by_id("A1") is not None
        assert left.by_id("Z9") is None
        diff = compare_reports(left, right)
        assert set(diff) >= {"A1", "A2", "A3", "A4", "A5"}
        assert all(row["agree"] for row in diff.values())

    def test_axiom_check_status_property(self):
        assert AxiomCheck("X", "n", "s", True, "").status == "PASS"
        assert AxiomCheck("X", "n", "s", False, "").status == "FAIL"
        assert AxiomCheck("X", "n", "s", None, "").status == "INFO"
