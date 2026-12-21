"""End-to-end grounding verdicts."""

from __future__ import annotations

import json

import pytest

from mtg.grounding import Grounder, GroundingConfig


@pytest.fixture()
def grounder(tiny_bundle, lexicon):
    return Grounder(
        lexicon,
        backend=tiny_bundle["backend"],
        bundle=tiny_bundle["bundle"],
        config=GroundingConfig(),
    )


@pytest.mark.parametrize(
    "claim,status",
    [
        ("Anna runs.", "supported"),
        ("Anna does not run.", "contradicted"),
        ("Every man runs.", "supported"),
        ("No man sleeps.", "supported"),
        ("The doctor runs.", "unverifiable"),
        ("Anna likes runs.", "unverifiable"),
    ],
)
def test_grounding_status(grounder, fixed_world, claim, status):
    result = grounder.ground(claim, fixed_world)
    assert result.status == status, (claim, result.reason)
    assert result.reason


def test_scores_are_probabilities(grounder, fixed_world):
    result = grounder.ground("Anna runs.", fixed_world)
    for key in ("symbolic_error", "neural_error", "combined_error"):
        assert 0.0 <= result.scores[key] <= 1.0
    assert result.confidence >= 0.0


def test_symbolic_check_is_exact(grounder, fixed_world):
    result = grounder.ground("Anna likes Ben.", fixed_world)
    assert result.symbolic.status == "true"
    assert result.lf == "like(anna, ben)"


def test_undefined_reason_mentions_presupposition(grounder, fixed_world):
    result = grounder.ground("The doctor runs.", fixed_world)
    assert "presupposition" in result.reason


def test_type_probe_annotates_constituents(grounder, fixed_world):
    result = grounder.ground("Every man runs.", fixed_world)
    assert result.spans
    noun = next(span for span in result.spans if span.text == "man")
    assert noun.type_class == "e>t"
    assert noun.predicted_class is not None
    assert noun.type_confidence is not None


def test_disagreement_policies(tiny_bundle, lexicon, fixed_world):
    base = GroundingConfig(verity_threshold=0.999)
    trust = Grounder(lexicon, tiny_bundle["backend"], tiny_bundle["bundle"], base)
    result = trust.ground("Anna runs.", fixed_world)
    assert result.status == "supported"
    assert result.reason == "symbolic_probe_disagreement"
    abstain = Grounder(
        lexicon,
        tiny_bundle["backend"],
        tiny_bundle["bundle"],
        GroundingConfig(verity_threshold=0.999, disagreement_policy="abstain"),
    )
    assert abstain.ground("Anna runs.", fixed_world).status == "unverifiable"


def test_result_is_json_serialisable(grounder, fixed_world):
    result = grounder.ground("Every man who runs sleeps.", fixed_world)
    payload = json.dumps(result.to_json())
    assert "supported" in payload or "contradicted" in payload


def test_no_parse_reason(grounder, fixed_world):
    result = grounder.ground("Anna zorps loudly.", fixed_world)
    assert result.status == "unverifiable"
    assert result.reason.startswith("no_parse")
