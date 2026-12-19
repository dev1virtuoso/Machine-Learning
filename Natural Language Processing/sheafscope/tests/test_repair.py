"""Integration tests for :mod:`sheafscope.analysis.repair` on the synthetic backend."""

from __future__ import annotations

import json

import pytest

from sheafscope.analysis.analyzer import AnalysisConfig, CoherenceAnalyzer
from sheafscope.analysis.repair import CoherenceRepairer, RepairConfig, RepairResult
from sheafscope.analysis.report import CoherenceReport
from sheafscope.backends import load_backend

PROMPT = "What is X?"
CONTRADICTORY = "X is 100. X is 200."


@pytest.fixture(scope="module")
def repairer() -> CoherenceRepairer:
    analyzer = CoherenceAnalyzer(load_backend("synthetic"), AnalysisConfig(mode="fast"))
    return CoherenceRepairer(analyzer, RepairConfig(rounds=1, candidates=2))


class TestRepair:
    def test_repair_returns_before_after_reports_and_serialises(self, repairer: CoherenceRepairer):
        result = repairer.repair(PROMPT, CONTRADICTORY)
        assert isinstance(result, RepairResult)
        assert isinstance(result.before, CoherenceReport)
        assert isinstance(result.after, CoherenceReport)
        assert result.before.score >= 0.0
        assert result.after.score >= 0.0
        assert isinstance(result.accepted, bool)
        assert isinstance(result.repaired, str) and result.repaired.strip()
        assert isinstance(result.original, str) and result.original == CONTRADICTORY
        assert result.attempts, "at least one candidate should have been evaluated"
        for attempt in result.attempts:
            json.dumps(attempt.to_dict())
        payload = result.to_dict()
        assert json.loads(json.dumps(payload))["original"] == CONTRADICTORY
        assert payload["before"]["schema_version"] == payload["after"]["schema_version"]
        assert payload["score_delta"] == pytest.approx(result.after.score - result.before.score)
        assert isinstance(result.summary(), str) and result.summary()

    def test_already_coherent_response_short_circuits(self, repairer: CoherenceRepairer, monkeypatch):
        # The short-circuit is a decision-level behaviour; test it independently
        # of the heuristic score bands by forcing a coherent report.
        from dataclasses import replace

        analyzer = repairer.analyzer
        coherent = replace(analyzer.analyze(PROMPT, "X is 100. X is also 100."),
                           level="coherent", score=0.05, raw_score=0.05)
        monkeypatch.setattr(analyzer, "analyze", lambda *a, **k: coherent)
        result = repairer.repair(PROMPT, "X is 100. X is also 100.")
        assert result.accepted is True
        assert result.reason == "already_coherent"
        assert result.repaired == result.original
        assert result.attempts == []

    def test_best_of_returns_a_report(self, repairer: CoherenceRepairer):
        best_text, best_report, reports = repairer.best_of(PROMPT, n=2)
        assert isinstance(best_text, str) and best_text.strip()
        assert isinstance(best_report, CoherenceReport)
        assert len(reports) >= 1
        assert best_report.score == min(report.score for report in reports)
        assert 0.0 <= best_report.score <= 1.0
        json.dumps({"best": best_report.to_dict(), "n": len(reports)})
