"""Tests for :mod:`sheafscope.analysis.score` -- layered aggregation and decisions."""

from __future__ import annotations

import numpy as np
import pytest
from numpy.testing import assert_allclose

from conftest import make_path_graph

from sheafscope.analysis.score import (
    DEFAULT_BANDS,
    DEFAULT_WEIGHTS,
    LayerScore,
    combine,
    feature_vector,
    layer_score_from_spectrum,
    level_from_p_value,
    severity_from_score,
)
from sheafscope.sheaf.cellular import CellularSheaf
from sheafscope.sheaf.spectrum import compute_spectrum


def _layers() -> list[LayerScore]:
    return [
        LayerScore("linear_question", h1_fraction=0.1, residual_ratio=0.2, n_nodes=5, n_edges=4, weight=0.2),
        LayerScore("linear_answer", h1_fraction=0.2, residual_ratio=0.3, n_nodes=6, n_edges=5, weight=0.3),
        LayerScore("statistical", h1_fraction=0.3, residual_ratio=0.4, n_nodes=7, n_edges=6, weight=0.3),
        LayerScore("claim", h1_fraction=0.4, residual_ratio=0.5, n_nodes=5, n_edges=4, weight=0.2),
    ]


class TestCombine:
    def test_all_layers_active_with_unit_weights_is_the_weighted_mean(self):
        layers = _layers()
        assert_allclose(sum(DEFAULT_WEIGHTS.values()), 1.0)
        score, info = combine(layers)
        expected = sum(DEFAULT_WEIGHTS[layer.name] * layer.h1_fraction for layer in layers)
        assert_allclose(score, expected, atol=1e-12)
        assert info["total_weight"] == pytest.approx(1.0)
        assert set(info["active_layers"]) == {layer.name for layer in layers}
        assert_allclose(sum(info["weights"].values()), 1.0, atol=1e-12)

    def test_explicit_weights_are_used(self):
        layers = _layers()
        weights = {"linear_question": 0.4, "linear_answer": 0.1, "statistical": 0.4, "claim": 0.1}
        score, _ = combine(layers, weights=weights)
        expected = sum(weights[layer.name] * layer.h1_fraction for layer in layers)
        assert_allclose(score, expected, atol=1e-12)

    def test_inactive_layers_are_renormalised_away(self):
        layers = _layers()
        layers[2].active = False  # statistical
        score, info = combine(layers)
        active_weight = DEFAULT_WEIGHTS["linear_question"] + DEFAULT_WEIGHTS["linear_answer"] + DEFAULT_WEIGHTS["claim"]
        expected = (
            DEFAULT_WEIGHTS["linear_question"] * 0.1
            + DEFAULT_WEIGHTS["linear_answer"] * 0.2
            + DEFAULT_WEIGHTS["claim"] * 0.4
        ) / active_weight
        assert_allclose(score, expected, atol=1e-12)
        assert info["total_weight"] == pytest.approx(active_weight)
        assert "statistical" not in info["active_layers"]
        assert_allclose(sum(info["weights"].values()), 1.0, atol=1e-12)

    def test_empty_and_all_inactive_return_zero(self):
        score, info = combine([])
        assert score == 0.0
        assert info["total_weight"] == 0.0
        assert info["active_layers"] == []
        inactive = [LayerScore("claim", 0.9, 0.0, 3, 0, 0.2, active=False)]
        score, info = combine(inactive)
        assert score == 0.0
        assert info["total_weight"] == 0.0

    def test_conflict_signal_raises_claim_contribution_to_max(self):
        layers = _layers()
        weights = dict(DEFAULT_WEIGHTS)
        base, _ = combine(layers, weights=weights)
        conflict, _ = combine(layers, weights=weights, conflict_signal=0.9)
        # Claim term is max(h1=0.4, conflict=0.9) = 0.9 instead of 0.4.
        expected = base + weights["claim"] * (0.9 - 0.4)
        assert_allclose(conflict, expected, atol=1e-12)
        # A conflict below the claim h1 fraction changes nothing.
        low_conflict, _ = combine(layers, weights=weights, conflict_signal=0.1)
        assert_allclose(low_conflict, base, atol=1e-12)

    def test_score_is_clipped_to_unit_interval(self):
        layers = [LayerScore("claim", 1.0, 1.0, 3, 3, 1.0)]
        score, _ = combine(layers, weights={"claim": 1.0})
        assert 0.0 <= score <= 1.0


class TestDecisions:
    def test_level_from_p_value_thresholds(self):
        assert level_from_p_value(0.01, 0.9) == "incoherent"
        assert level_from_p_value(0.05, 0.9) == "incoherent"  # inclusive boundary
        assert level_from_p_value(0.05001, 0.9) == "watch"
        assert level_from_p_value(0.20, 0.9) == "watch"  # inclusive boundary
        assert level_from_p_value(0.20001, 0.9) == "coherent"

    def test_level_from_score_bands_when_no_p_value(self):
        watch, incoherent = DEFAULT_BANDS
        assert level_from_p_value(None, incoherent) == "incoherent"
        assert level_from_p_value(None, incoherent - 1e-9) == "watch"
        assert level_from_p_value(None, watch) == "watch"
        assert level_from_p_value(None, watch - 1e-9) == "coherent"
        assert level_from_p_value(None, 0.0) == "coherent"

    def test_severity_from_score_is_monotone(self):
        scores = np.linspace(0.0, 1.0, 101)
        ranks = {"low": 0, "medium": 1, "high": 2, "critical": 3}
        severities = [severity_from_score(float(s)) for s in scores]
        assert all(ranks[a] <= ranks[b] for a, b in zip(severities, severities[1:]))
        assert severity_from_score(0.0) == "low"
        assert severity_from_score(0.3) == "medium"
        assert severity_from_score(0.45) == "high"
        assert severity_from_score(0.6) == "critical"
        assert severity_from_score(1.0) == "critical"


class TestFeatureVector:
    def test_keys_and_extra_merge(self):
        layers = _layers()
        layers[0].fr_distance_mean = 0.25
        layers[3].active = False
        feats = feature_vector(layers, extra={"custom": 1.5})
        for layer in layers:
            assert f"{layer.name}.h1_fraction" in feats
            assert f"{layer.name}.residual_ratio" in feats
            assert f"{layer.name}.gap_ratio" in feats
            assert f"{layer.name}.active" in feats
        assert feats["linear_question.fr_distance_mean"] == pytest.approx(0.25)
        assert "linear_answer.fr_distance_mean" not in feats
        assert feats["claim.active"] == 0.0
        assert feats["custom"] == 1.5


class TestLayerScoreFromSpectrum:
    def test_summarises_a_spectrum(self):
        sheaf = CellularSheaf.identity(make_path_graph(5), 2)
        x = np.random.default_rng(0).standard_normal(sheaf.c0_dim)
        spectrum = compute_spectrum(sheaf, x)
        layer = layer_score_from_spectrum(
            "linear_answer", spectrum, weight=0.42, n_nodes=5, n_edges=4, fr_distance_mean=0.3
        )
        assert layer.name == "linear_answer"
        assert layer.active is True
        assert layer.weight == pytest.approx(0.42)
        assert 0.0 <= layer.h1_fraction <= 1.0
        assert layer.spectral_gap_ratio > 0.0
        assert_allclose(layer.spectral_gap_ratio, spectrum.spectral_gap / spectrum.lambda_max)
        assert_allclose(layer.contribution, 0.42 * layer.h1_fraction, atol=1e-15)
        assert layer.to_dict()["fr_distance_mean"] == pytest.approx(0.3)

    def test_a_layer_without_edges_is_inactive(self):
        sheaf = CellularSheaf.identity(make_path_graph(5), 2)
        x = np.random.default_rng(1).standard_normal(sheaf.c0_dim)
        spectrum = compute_spectrum(sheaf, x)
        layer = layer_score_from_spectrum("claim", spectrum, weight=0.2, n_nodes=5, n_edges=0)
        assert layer.active is False
        assert layer.contribution == 0.0
