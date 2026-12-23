"""Calibration of the conditional concept distribution.

Why this module exists
----------------------
The Fisher-Rao construction takes the predictive distribution ``p(c | audio)``
at face value.  If the head is over-confident, the induced geometry is
degenerate (all mass on one vertex); if it is under-confident, all points
collapse near the uniform distribution.  Both distort *association strength*.

We therefore treat calibration as a first-class, reported quantity:

* temperature scaling (single scalar, fitted by NLL on held-out clips),
* expected calibration error (ECE) and negative log-likelihood before/after,
* a hard diagnostic that refuses to claim geometric results on an
  uncalibrated or degenerate head (``is_usable``).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import minimize_scalar

from ..errors import CalibrationError
from ..utils import log_softmax, softmax

__all__ = ["CalibrationReport", "TemperatureCalibrator", "expected_calibration_error", "negative_log_likelihood"]


@dataclass
class CalibrationReport:
    """Everything a reader needs to judge whether calibration succeeded."""

    method: str
    temperature: float
    n_samples: int
    n_classes: int
    accuracy: float
    nll_before: float
    nll_after: float
    ece_before: float
    ece_after: float
    mean_confidence: float
    mean_entropy: float
    usable: bool
    notes: list[str] = field(default_factory=list)

    @property
    def nll_improvement(self) -> float:
        return float(self.nll_before - self.nll_after)

    @property
    def ece_improvement(self) -> float:
        return float(self.ece_before - self.ece_after)

    def to_dict(self) -> dict:
        return {
            "method": self.method,
            "temperature": self.temperature,
            "n_samples": self.n_samples,
            "n_classes": self.n_classes,
            "accuracy": self.accuracy,
            "nll_before": self.nll_before,
            "nll_after": self.nll_after,
            "nll_improvement": self.nll_improvement,
            "ece_before": self.ece_before,
            "ece_after": self.ece_after,
            "ece_improvement": self.ece_improvement,
            "mean_confidence": self.mean_confidence,
            "mean_entropy": self.mean_entropy,
            "usable": self.usable,
            "notes": self.notes,
        }


def negative_log_likelihood(logits: np.ndarray, labels: np.ndarray, temperature: float = 1.0) -> float:
    log_probs = log_softmax(logits, temperature=temperature)
    return float(-np.mean(log_probs[np.arange(len(labels)), labels]))


def expected_calibration_error(probabilities: np.ndarray, labels: np.ndarray, n_bins: int = 15) -> float:
    """Standard top-1 ECE with equal-width confidence bins."""
    probabilities = np.asarray(probabilities, dtype=np.float64)
    labels = np.asarray(labels, dtype=np.int64)
    confidence = probabilities.max(axis=1)
    predicted = probabilities.argmax(axis=1)
    correct = (predicted == labels).astype(np.float64)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for lo, hi in zip(bins[:-1], bins[1:], strict=False):
        mask = (confidence > lo) & (confidence <= hi)
        if not np.any(mask):
            continue
        weight = mask.mean()
        ece += weight * abs(correct[mask].mean() - confidence[mask].mean())
    return float(ece)


class TemperatureCalibrator:
    """Single-parameter temperature scaling.

    ``p_T(c | x) = softmax(logits(x) / T)``.  ``T`` is fitted by minimising the
    negative log-likelihood on labelled clips.  Only ~200 examples are needed;
    the scalar cannot overfit in any meaningful way (Guo et al., 2017).
    """

    def __init__(self, nll_tolerance: float = 1e-6, ece_bins: int = 15) -> None:
        self.nll_tolerance = float(nll_tolerance)
        self.ece_bins = int(ece_bins)
        self.report: CalibrationReport | None = None
        self._temperature: float | None = None

    @property
    def temperature(self) -> float:
        if self._temperature is None:
            raise CalibrationError("calibrator has not been fitted; call fit() first")
        return self._temperature

    def fit(
        self,
        logits: np.ndarray,
        labels: np.ndarray,
        min_samples: int = 10,
        min_classes: int = 2,
    ) -> CalibrationReport:
        logits = np.asarray(logits, dtype=np.float64)
        labels = np.asarray(labels, dtype=np.int64)
        if logits.ndim != 2:
            raise CalibrationError(f"logits must be 2-D (n, C), got {logits.shape}")
        if len(labels) != logits.shape[0]:
            raise CalibrationError("labels and logits have different lengths")
        if len(labels) < min_samples:
            raise CalibrationError(f"calibration needs at least {min_samples} samples, got {len(labels)}")
        n_classes_present = len(np.unique(labels))
        if n_classes_present < min_classes:
            raise CalibrationError("calibration needs at least two distinct classes")
        if np.any(labels < 0) or np.any(labels >= logits.shape[1]):
            raise CalibrationError("labels out of range for the logit matrix")

        # Optimise in log-temperature space for scale invariance.
        def objective(log_t: float) -> float:
            return negative_log_likelihood(logits, labels, temperature=float(np.exp(log_t)))

        base = negative_log_likelihood(logits, labels, temperature=1.0)
        result = minimize_scalar(
            objective,
            bounds=(-3.0, 3.0),
            method="bounded",
            options={"xatol": 1e-8},
        )
        candidates = [(1.0, base)]
        if result.success:
            candidates.append((float(np.exp(result.x)), float(result.fun)))
        temperature, nll_after = min(candidates, key=lambda item: item[1])
        temperature = float(np.clip(temperature, 0.05, 20.0))
        nll_after = negative_log_likelihood(logits, labels, temperature=temperature)

        probs_before = softmax(logits, temperature=1.0)
        probs_after = softmax(logits, temperature=temperature)
        predicted = probs_before.argmax(axis=1)
        accuracy = float(np.mean(predicted == labels))
        confidence = probs_after.max(axis=1)
        entropy = float(np.mean(-np.sum(probs_after * np.log(np.clip(probs_after, 1e-12, None)), axis=1)))
        ece_before = expected_calibration_error(probs_before, labels, n_bins=self.ece_bins)
        ece_after = expected_calibration_error(probs_after, labels, n_bins=self.ece_bins)

        notes: list[str] = []
        usable = True
        if nll_after > base + 1e-9:
            notes.append("temperature scaling did not improve NLL; kept T=1")
        if accuracy < 1.0 / logits.shape[1]:
            notes.append("accuracy is below chance level; the head may be uninformative")
            usable = False
        if confidence.mean() > 0.995:
            notes.append("mean confidence > 0.995: distribution is nearly degenerate")
            usable = False
        if temperature > 10.0 or temperature < 0.1:
            notes.append("extreme temperature; inspect head scaling before trusting geometry")
        if ece_after > 0.2:
            notes.append("ECE > 0.2 after calibration: geometry may be distorted")
            usable = False

        self._temperature = temperature
        self.report = CalibrationReport(
            method="temperature",
            temperature=temperature,
            n_samples=int(len(labels)),
            n_classes=int(logits.shape[1]),
            accuracy=accuracy,
            nll_before=float(base),
            nll_after=float(nll_after),
            ece_before=float(ece_before),
            ece_after=float(ece_after),
            mean_confidence=float(confidence.mean()),
            mean_entropy=entropy,
            usable=usable,
            notes=notes,
        )
        return self.report

    def transform(self, logits: np.ndarray) -> np.ndarray:
        return softmax(logits, temperature=self.temperature)

    def log_transform(self, logits: np.ndarray) -> np.ndarray:
        return log_softmax(logits, temperature=self.temperature)
