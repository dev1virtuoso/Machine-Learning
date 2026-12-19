"""Tests for :mod:`sheafscope.analysis.report` -- the JSON wire contract."""

from __future__ import annotations

import json

import pytest

from sheafscope.analysis.report import SCHEMA_VERSION, CoherenceReport, Failure, LayerReport
from sheafscope.core.types import Span


def _report() -> CoherenceReport:
    answer_layer = LayerReport(
        name="linear_answer",
        h1_fraction=0.2,
        residual_ratio=0.25,
        weight=0.3,
        active=True,
        n_nodes=6,
        n_edges=5,
        h0_dim=3,
        h1_dim=0,
        spectral_gap=0.4,
        lambda_max=2.0,
        coherence=0.8,
        fr_distance_mean=0.12,
        projection={"method": "pca", "quality": 0.9},
        localization={"clusters": 1},
        axioms_passed=True,
        extra={"note": "ok"},
    )
    claim_layer = LayerReport(
        name="claim",
        h1_fraction=0.0,
        residual_ratio=0.0,
        weight=0.2,
        active=False,
        n_nodes=4,
        n_edges=0,
    )
    failure = Failure(
        kind="answer_inconsistency",
        energy=1.5,
        share=0.6,
        severity="high",
        span=Span(10, 20, "contradicts"),
        text="contradicts",
        source="response",
        nodes=[2, 3],
        detail={"edge": 2},
    )
    return CoherenceReport(
        score=0.42,
        raw_score=0.2,
        level="watch",
        severity="medium",
        layers={"linear_answer": answer_layer, "claim": claim_layer},
        failures=[failure],
        features={"linear_answer.h1_fraction": 0.2},
        timing_ms={"probe": 3.0, "sheaf": 9.5},
        backend={"name": "synthetic"},
        model={"model": "test-model", "backend": "synthetic", "device": "cpu"},
        text={"prompt": "q", "response": "a"},
        config={"mode": "fast"},
        calibration={"method": "conformal"},
        axioms={"passed": True},
        warnings=["small sample"],
        p_value=0.2,
    )


class TestSerialisation:
    def test_to_dict_json_round_trip(self):
        report = _report()
        payload = report.to_dict()
        assert payload["schema_version"] == SCHEMA_VERSION
        # json.dumps must accept the full contract (HTTP/JSON boundary).
        encoded = json.dumps(payload)
        assert json.loads(encoded) == payload

    def test_to_json_is_valid_json_and_matches_to_dict(self):
        report = _report()
        decoded = json.loads(report.to_json(indent=2))
        assert decoded == report.to_dict()

    def test_layer_and_failure_dict_shapes(self):
        report = _report()
        payload = report.to_dict()
        layer = payload["layers"]["linear_answer"]
        assert set(layer) == {
            "name", "h1_fraction", "residual_ratio", "weight", "active", "n_nodes",
            "n_edges", "h0_dim", "h1_dim", "spectral_gap", "lambda_max", "coherence",
            "fr_distance_mean", "projection", "localization", "axioms_passed", "extra",
        }
        failure = payload["failures"][0]
        assert set(failure) == {
            "kind", "energy", "share", "severity", "span", "text", "source", "nodes", "detail",
        }
        assert failure["span"] == {"start": 10, "end": 20, "text": "contradicts", "unit": "char"}
        assert payload["layers"]["claim"]["active"] is False

    def test_spanless_failure_serialises_none(self):
        failure = Failure(kind="x", energy=1.0, share=0.1)
        assert failure.to_dict()["span"] is None


class TestRendering:
    def test_explain_contains_level_and_score(self):
        report = _report()
        text = report.explain()
        assert "SheafScope coherence report" in text
        assert report.level in text
        assert f"{report.score:.4f}" in text
        assert "linear_answer" in text
        assert "contradicts" in text
        assert "small sample" in text

    def test_to_markdown_renders_a_table(self):
        report = _report()
        markdown = report.to_markdown()
        assert "| layer | nodes | edges | h1 fraction | gap / λmax | active |" in markdown
        assert "| --- | ---: | ---: | ---: | ---: | :---: |" in markdown
        assert "linear_answer" in markdown
        # Inactive layers still appear as rows, marked inactive.
        assert "| claim |" in markdown
        assert "Localised failures" in markdown

    def test_headline_and_summary_line(self):
        report = _report()
        assert "score=0.420" in report.summary_line()
        assert "level=watch" in report.summary_line()
        assert "WATCH" in report.headline()
        assert report.total_ms == pytest.approx(12.5)
        assert report.is_incoherent is False
        assert [layer.name for layer in report.active_layers()] == ["linear_answer"]
