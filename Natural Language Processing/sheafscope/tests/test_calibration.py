"""Tests for :mod:`sheafscope.analysis.calibration` -- conformal and isotonic calibration.

The conformal p-value is ``p = (1 + #{i : s_i >= s_new}) / (n + 1)``, the standard
split-conformal convention (conservative by one).  The exact values below are
derived from that formula, not from memory.
"""

from __future__ import annotations

import json

import numpy as np
import pytest
from numpy.testing import assert_allclose

from sheafscope.analysis.calibration import (
    SCHEMA_VERSION,
    Calibration,
    auroc,
    corpus_fingerprint,
    tpr_at_fpr,
)
from sheafscope.core.errors import CalibrationError


def _reference(n: int = 100, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return np.sort(rng.uniform(0.05, 0.6, size=n))


class TestConformal:
    def test_requires_at_least_20_reference_points(self):
        with pytest.raises(CalibrationError):
            Calibration.conformal(np.linspace(0.1, 0.2, 19))
        fitted = Calibration.conformal(np.linspace(0.1, 0.2, 20))
        assert fitted.method == "conformal"
        assert fitted.is_fitted

    def test_non_finite_reference_values_are_rejected(self):
        scores = np.linspace(0.1, 0.2, 20)
        scores[3] = np.nan
        with pytest.raises(CalibrationError):
            Calibration.conformal(scores)

    def test_p_value_at_reference_extremes(self):
        ref = _reference(100)  # distinct, so the max occurs once
        n = ref.size
        cal = Calibration.conformal(ref)
        # p = (1 + #{s_i >= s_new}) / (n+1).  At s_new = max(reference) exactly
        # one reference score is >= it, so p = 2/(n+1).  The minimum attainable
        # p = 1/(n+1) needs a score strictly above every reference.
        assert_allclose(cal.p_value(float(ref[-1])), 2.0 / (n + 1), atol=1e-15)
        assert_allclose(cal.p_value(float(ref[-1]) + 1.0), 1.0 / (n + 1), atol=1e-15)
        # Below every reference every reference counts: p = (1 + n)/(n + 1) = 1.
        assert_allclose(cal.p_value(0.0), 1.0, atol=1e-15)

    def test_p_value_is_monotone_decreasing_in_score(self):
        cal = Calibration.conformal(_reference(60))
        grid = np.linspace(-0.5, 1.5, 41)
        p_values = np.array([cal.p_value(float(s)) for s in grid])
        assert np.all(np.diff(p_values) <= 0.0)

    def test_transform_is_one_minus_p_and_in_unit_interval(self):
        cal = Calibration.conformal(_reference(80))
        for score in (0.0, 0.2, 0.4, 0.7, 1.0):
            expected = 1.0 - cal.p_value(score)
            assert_allclose(cal.transform(score), expected, atol=1e-15)
            assert 0.0 <= cal.transform(score) <= 1.0

    def test_threshold_for_controls_empirical_false_positive_rate(self):
        ref = _reference(100)
        cal = Calibration.conformal(ref)
        threshold = cal.threshold_for(0.05)
        empirical_fpr = float(np.mean(ref > threshold))
        assert 0.0 <= empirical_fpr <= 0.06
        # The threshold is one of the reference scores (no interpolation).
        assert threshold in set(ref.tolist())

    def test_unfitted_artefacts_refuse_to_be_used(self):
        empty = Calibration()
        assert not empty.is_fitted
        with pytest.raises(CalibrationError):
            empty.transform(0.3)
        with pytest.raises(CalibrationError):
            empty.threshold_for(0.05)


class TestIsotonic:
    @staticmethod
    def _fit(n: int = 200, seed: int = 0) -> Calibration:
        rng = np.random.default_rng(seed)
        scores = rng.uniform(0.0, 1.0, n)
        labels = (scores + 0.25 * rng.standard_normal(n) > 0.5).astype(int)
        return Calibration.isotonic(scores, labels)

    def test_requires_20_labelled_points(self):
        with pytest.raises(CalibrationError):
            Calibration.isotonic(np.linspace(0.0, 1.0, 19), np.zeros(19))
        with pytest.raises(ValueError):
            Calibration.isotonic(np.linspace(0.0, 1.0, 20), np.zeros(19))

    def test_fitted_map_is_monotone_in_unit_interval(self):
        cal = self._fit()
        assert cal.method == "isotonic"
        assert np.all(np.diff(cal.knots_y) >= -1e-15)
        grid = np.linspace(-0.1, 1.1, 200)
        values = np.array([cal.transform(float(s)) for s in grid])
        assert np.all(np.diff(values) >= -1e-12)
        assert np.all((values >= 0.0) & (values <= 1.0))

    def test_save_load_round_trip_preserves_predictions_exactly(self, tmp_path):
        cal = self._fit()
        path = tmp_path / "isotonic.json"
        cal.save(path)
        loaded = Calibration.load(path)
        assert loaded.method == "isotonic"
        for score in np.linspace(-0.1, 1.1, 101):
            s = float(score)
            assert loaded.transform(s) == cal.transform(s)
        # f(x) == f(x) after a save/load cycle is not enough: the serialised form
        # itself must be stable and re-readable.
        assert loaded.to_json() == cal.to_json()
        payload = json.loads(cal.to_json())
        assert payload["schema_version"] == SCHEMA_VERSION
        assert Calibration.from_dict(cal.to_dict()).to_json() == cal.to_json()

    def test_wrong_schema_version_raises(self, tmp_path):
        cal = self._fit()
        payload = cal.to_dict()
        payload["schema_version"] = "2.0"
        path = tmp_path / "bad.json"
        path.write_text(json.dumps(payload), encoding="utf-8")
        with pytest.raises(CalibrationError):
            Calibration.load(path)
        with pytest.raises(CalibrationError):
            Calibration.from_dict(payload)

    def test_tmp_calibration_fixture_loads(self, tmp_calibration):
        cal = Calibration.load(tmp_calibration)
        assert cal.method == "conformal"
        assert cal.is_fitted
        assert 0.0 <= cal.transform(0.3) <= 1.0


class TestMetrics:
    def test_perfect_and_reversed_auc(self):
        labels = np.array([0, 0, 0, 1, 1, 1])
        assert auroc([0.1, 0.2, 0.3, 0.4, 0.5, 0.6], labels) == 1.0
        assert auroc([0.6, 0.5, 0.4, 0.3, 0.2, 0.1], labels) == 0.0

    def test_constant_scores_give_half_auc(self):
        labels = np.array([0, 1, 0, 1, 1])
        assert_allclose(auroc(np.full(5, 0.42), labels), 0.5, atol=1e-15)

    def test_random_labels_give_auc_near_half(self):
        rng = np.random.default_rng(0)
        scores = rng.standard_normal(400)
        labels = rng.integers(0, 2, 400)
        assert abs(auroc(scores, labels) - 0.5) < 0.15

    def test_tpr_at_fpr_is_monotone_in_the_target(self):
        rng = np.random.default_rng(1)
        scores = rng.standard_normal(200)
        labels = (scores + rng.standard_normal(200) > 0.0).astype(int)
        rates = [tpr_at_fpr(scores, labels, f) for f in (0.01, 0.05, 0.1, 0.2, 0.5)]
        assert all(a <= b + 1e-12 for a, b in zip(rates, rates[1:]))


class TestCorpusFingerprint:
    def test_stable_and_order_sensitive(self):
        texts = ["alpha", "beta", "gamma"]
        assert corpus_fingerprint(texts) == corpus_fingerprint(list(texts))
        assert corpus_fingerprint(texts) != corpus_fingerprint(list(reversed(texts)))
        assert corpus_fingerprint(texts) != corpus_fingerprint(["alpha", "beta", "delta"])
        # The NUL delimiter prevents concatenation collisions.
        assert corpus_fingerprint(["ab", "c"]) != corpus_fingerprint(["a", "bc"])
        assert len(corpus_fingerprint(texts)) == 16
