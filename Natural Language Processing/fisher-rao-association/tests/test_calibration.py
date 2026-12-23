"""Tests for temperature-scaling calibration.

The key statistical property is recoverability: if labels are drawn from
``softmax(z)`` and the head emits over-confident logits ``T_true * z``, the
NLL-optimal temperature is ``T_true``.  We generate exactly that process with a
seeded generator, so the 15% recovery tolerance is a real test of the fitter and
not a numerical accident.
"""

from __future__ import annotations

import numpy as np
import pytest

from frad.errors import CalibrationError
from frad.models.calibration import (
    TemperatureCalibrator,
    expected_calibration_error,
    negative_log_likelihood,
)

N_SAMPLES = 5000
N_CLASSES = 5
TRUE_TEMPERATURE = 2.0


def _softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - logits.max(axis=1, keepdims=True)
    weights = np.exp(shifted)
    return weights / weights.sum(axis=1, keepdims=True)


def _sample_categorical(rng: np.random.Generator, probabilities: np.ndarray) -> np.ndarray:
    cumulative = np.cumsum(probabilities, axis=1)
    draws = rng.random((probabilities.shape[0], 1))
    labels = (draws > cumulative).sum(axis=1)
    return np.clip(labels, 0, probabilities.shape[1] - 1)


@pytest.fixture(scope="module")
def overconfident_data():
    """Labels from softmax(z), observed over-confident logits T_true * z."""
    rng = np.random.default_rng(11)
    latent = rng.normal(size=(N_SAMPLES, N_CLASSES))
    probabilities = _softmax(latent)
    labels = _sample_categorical(rng, probabilities)
    logits = TRUE_TEMPERATURE * latent
    return logits, labels, probabilities


def test_recovers_known_temperature(overconfident_data) -> None:
    logits, labels, _ = overconfident_data
    calibrator = TemperatureCalibrator()
    report = calibrator.fit(logits, labels)

    assert report.temperature == pytest.approx(TRUE_TEMPERATURE, rel=0.15)
    assert calibrator.temperature == pytest.approx(TRUE_TEMPERATURE, rel=0.15)
    assert report.n_samples == len(labels)
    assert report.n_classes == N_CLASSES
    assert report.method == "temperature"
    # The fitted temperature must be the NLL optimum: it improves on T = 1.
    assert report.nll_after < report.nll_before
    assert report.nll_improvement > 0.0
    # Over-confident logits are badly calibrated; scaling must reduce ECE a lot.
    assert report.ece_after < report.ece_before
    assert report.ece_improvement > 0.05
    assert report.ece_after < 0.05
    assert report.usable
    assert report.to_dict()["temperature"] == pytest.approx(report.temperature)


def test_transform_applies_the_fitted_temperature(overconfident_data) -> None:
    logits, labels, _ = overconfident_data
    calibrator = TemperatureCalibrator()
    calibrator.fit(logits, labels)

    probabilities = calibrator.transform(logits)
    assert probabilities.shape == logits.shape
    assert np.allclose(probabilities.sum(axis=1), 1.0, atol=1e-12)
    assert np.allclose(probabilities, _softmax(logits / calibrator.temperature), atol=1e-12)

    log_probabilities = calibrator.log_transform(logits)
    assert np.allclose(np.exp(log_probabilities), probabilities, atol=1e-12)
    # log-softmax rows sum to one in probability space, i.e. logsumexp == 0.
    assert np.allclose(np.log(np.exp(log_probabilities).sum(axis=1)), 0.0, atol=1e-12)


def test_fit_rejects_too_few_samples(overconfident_data) -> None:
    logits, labels, _ = overconfident_data
    calibrator = TemperatureCalibrator()

    with pytest.raises(CalibrationError, match="at least 10 samples"):
        calibrator.fit(logits[:5], labels[:5])
    with pytest.raises(CalibrationError, match="at least 100 samples"):
        calibrator.fit(logits[:20], labels[:20], min_samples=100)


def test_fit_rejects_degenerate_labels(overconfident_data) -> None:
    logits, labels, _ = overconfident_data

    with pytest.raises(CalibrationError, match="two distinct classes"):
        TemperatureCalibrator().fit(logits[:50], np.zeros(50, dtype=np.int64))


def test_fit_rejects_malformed_inputs(overconfident_data) -> None:
    logits, labels, _ = overconfident_data

    with pytest.raises(CalibrationError, match="2-D"):
        TemperatureCalibrator().fit(logits[0], labels[:1])
    with pytest.raises(CalibrationError, match="different lengths"):
        TemperatureCalibrator().fit(logits, labels[:-1])
    with pytest.raises(CalibrationError, match="out of range"):
        TemperatureCalibrator().fit(logits, labels + N_CLASSES)
    with pytest.raises(CalibrationError, match="out of range"):
        TemperatureCalibrator().fit(logits, labels - N_CLASSES - 1)


def test_unfitted_calibrator_reports_a_clear_error() -> None:
    calibrator = TemperatureCalibrator()
    with pytest.raises(CalibrationError, match="not been fitted"):
        _ = calibrator.temperature
    with pytest.raises(CalibrationError, match="not been fitted"):
        calibrator.transform(np.zeros((2, 3)))


def test_ece_orders_overconfident_above_calibrated(overconfident_data) -> None:
    logits, labels, probabilities = overconfident_data

    calibrated_ece = expected_calibration_error(probabilities, labels)
    overconfident_ece = expected_calibration_error(_softmax(logits), labels)
    assert 0.0 <= calibrated_ece < overconfident_ece
    assert expected_calibration_error(probabilities, labels, n_bins=5) < 0.05


def test_negative_log_likelihood_is_the_mean_cross_entropy(overconfident_data) -> None:
    logits, labels, _ = overconfident_data
    expected = -np.mean(np.log(_softmax(logits)[np.arange(len(labels)), labels]))
    assert negative_log_likelihood(logits, labels) == pytest.approx(expected, rel=1e-12)

    # Temperature > 1 flattens the distribution, which helps here.
    assert negative_log_likelihood(logits, labels, temperature=TRUE_TEMPERATURE) < negative_log_likelihood(
        logits, labels, temperature=1.0
    )
    with pytest.raises(ValueError, match="temperature"):
        negative_log_likelihood(logits, labels, temperature=0.0)
