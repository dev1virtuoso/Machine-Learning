"""Integration tests: the analyzer pipeline end to end on the synthetic backend.

The synthetic backend is a deterministic stand-in (it carries no semantics), so
these tests pin the *contract* of the pipeline -- score ranges, JSON shape,
capability degradation -- rather than any empirical claim.
"""

from __future__ import annotations

import hashlib
import json

import numpy as np
import pytest

from sheafscope.analysis.analyzer import AnalysisConfig, CoherenceAnalyzer
from sheafscope.backends import Backend, BackendInfo, load_backend
from sheafscope.core.errors import ConfigurationError
from sheafscope.core.types import Generation
from sheafscope.geometry.fisher import SparseDistribution

LEVELS = {"coherent", "watch", "incoherent"}

#: Same prompt, one self-consistent answer and one self-contradictory answer.
PROMPT = "What is X?"
COHERENT = "X is 100. X is also 100."
CONTRADICTORY = "X is 100. X is 200."


@pytest.fixture(scope="module")
def analyzer() -> CoherenceAnalyzer:
    backend = load_backend("synthetic")
    return CoherenceAnalyzer(backend, AnalysisConfig(mode="fast"))


class _DistributionOnlyBackend(Backend):
    """OpenAI-compatible-like stub: distributions + embeddings, no hidden states."""

    def __init__(self) -> None:
        self.info = BackendInfo(
            name="stub-openai",
            model="stub:distribution-only",
            device="cpu",
            dtype="float32",
            hidden_dim=32,
            n_layers=4,
            vocab_size=64,
            max_context=512,
            capabilities=frozenset({"generate", "distribution", "embed"}),
        )

    def _rng(self, text: str) -> np.random.Generator:
        digest = hashlib.sha256(text.encode("utf-8")).digest()
        return np.random.default_rng(int.from_bytes(digest[:8], "little"))

    def generate(
        self,
        prompt: str,
        *,
        max_new_tokens: int = 256,
        temperature: float = 0.0,
        n: int = 1,
        stop=None,
        seed: int | None = None,
        system: str | None = None,
    ) -> list[Generation]:
        return [
            Generation(text=CONTRADICTORY, token_ids=[1, 2, 3], finish_reason="stop", prompt_tokens=4)
            for _ in range(n)
        ]

    def next_token_distribution(self, prompt: str, *, top_k: int = 64, system: str | None = None):
        rng = self._rng(prompt)
        logits = rng.standard_normal(max(2, top_k))
        probs = np.exp(logits - logits.max())
        probs /= probs.sum()
        ids = np.arange(probs.size, dtype=np.int64)
        return SparseDistribution(ids, probs)

    def embed(self, texts):
        return np.stack(
            [
                np.array([float(len(text) % 7), float(text.count(" ") + 1), 1.0])
                for text in texts
            ]
        )


class TestAnalyzerContract:
    def test_report_contract_and_json_round_trip(self, analyzer: CoherenceAnalyzer):
        report = analyzer.analyze(PROMPT, COHERENT)
        assert 0.0 <= report.score <= 1.0
        assert 0.0 <= report.raw_score <= 1.0
        assert report.level in LEVELS
        assert report.severity in {"low", "medium", "high", "critical"}
        assert report.timing_ms, "timing breakdown must not be empty"
        assert report.total_ms >= 0.0
        assert report.layers, "at least one sheaf layer should be active"
        assert "statistical" in report.layers
        assert isinstance(report.explain(), str) and report.explain().strip()
        payload = report.to_dict()
        assert json.loads(json.dumps(payload)) == payload
        assert payload["schema_version"]

    def test_analysis_is_deterministic(self, analyzer: CoherenceAnalyzer):
        first = analyzer.analyze(PROMPT, CONTRADICTORY)
        second = analyzer.analyze(PROMPT, CONTRADICTORY)
        assert first.score == second.score
        assert first.level == second.level

    def test_contradictory_response_scores_higher_than_coherent_one(self, analyzer: CoherenceAnalyzer):
        coherent = analyzer.analyze(PROMPT, COHERENT)
        contradictory = analyzer.analyze(PROMPT, CONTRADICTORY)
        assert 0.0 <= coherent.score <= 1.0
        assert 0.0 <= contradictory.score <= 1.0
        # The synthetic backend is deterministic, so a strict ordering is a
        # meaningful regression assertion (the lead asked for >=; we can do
        # better because nothing here is sampled at test time).
        assert contradictory.score > coherent.score
        assert contradictory.level in LEVELS


class TestCapabilityDegradation:
    def test_backend_without_hidden_states_still_yields_a_report(self):
        analyzer = CoherenceAnalyzer(_DistributionOnlyBackend(), AnalysisConfig(mode="fast"))
        assert analyzer.capabilities["linear"] is False
        assert analyzer.capabilities["claim"] is False
        assert analyzer.capabilities["statistical"] is True
        report = analyzer.analyze(PROMPT, CONTRADICTORY)
        assert 0.0 <= report.score <= 1.0
        assert report.level in LEVELS
        # Only the statistical layer can be active without hidden states.
        assert report.layers["statistical"].active is True
        assert "linear_answer" not in report.layers
        assert "linear_question" not in report.layers
        assert report.warnings, "degradation should be surfaced as a warning"
        assert json.loads(json.dumps(report.to_dict()))["score"] == report.score

    def test_backend_with_no_usable_capability_is_rejected(self):
        class _GenerateOnly(Backend):
            def __init__(self):
                self.info = BackendInfo(name="gen-only", model="gen-only", capabilities=frozenset({"generate"}))

            def generate(self, prompt, *, max_new_tokens=256, temperature=0.0, n=1, stop=None, seed=None, system=None):
                return [Generation(text="ok") for _ in range(n)]

        with pytest.raises(ConfigurationError):
            CoherenceAnalyzer(_GenerateOnly(), AnalysisConfig(mode="fast"))
