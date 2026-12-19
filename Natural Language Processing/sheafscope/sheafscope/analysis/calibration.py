"""Calibration: turning a raw energy into a statistically valid decision.

Two calibrators are provided.

Conformal (default)
    Split-conformal anomaly detection.  Given ``n`` raw scores from known-good
    ("coherent") traces, the p-value of a new trace is

        p = (1 + #{i : s_i >= s_new}) / (n + 1)

    which satisfies ``P(p <= alpha) <= alpha`` for exchangeable data, for any
    ``n`` and *without distributional assumptions*.  ``score = 1 - p`` is
    therefore a finite-sample-valid incoherence score.  This is the calibrator
    to use in production: the only assumption is that the calibration corpus is
    drawn from the same distribution as the traffic (same model, same prompt
    family, same decoding settings).

Isotonic
    Monotone regression (pool-adjacent-violators) mapping raw score to an
    empirical incoherence probability.  Use when labelled *positive* and
    negative examples are both available; it is more sensitive but has no
    finite-sample guarantee.

Artefacts are plain JSON so they can be versioned, shipped with a deployment
and audited.  Every artefact records the model, layer configuration and corpus
hash it was fitted on; :meth:`Calibration.check_compatible` refuses to silently
apply a stale calibrator to a different model.
"""

from __future__ import annotations

import hashlib
import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np

from sheafscope.core.errors import CalibrationError
from sheafscope.core.linalg import pava

SCHEMA_VERSION = "1.0"


@dataclass
class Calibration:
    """A fitted score calibrator."""

    method: str = "conformal"
    reference_scores: np.ndarray = field(default_factory=lambda: np.array([]))
    knots_x: np.ndarray = field(default_factory=lambda: np.array([]))
    knots_y: np.ndarray = field(default_factory=lambda: np.array([]))
    metadata: dict[str, Any] = field(default_factory=dict)

    # ------------------------------------------------------------------ fitting
    @classmethod
    def conformal(
        cls,
        reference_scores: Sequence[float],
        *,
        metadata: Mapping[str, Any] | None = None,
    ) -> "Calibration":
        s = np.sort(np.asarray(reference_scores, dtype=np.float64).ravel())
        if s.size < 20:
            raise CalibrationError(
                f"conformal calibration needs at least 20 reference traces, got {s.size}"
            )
        if not np.all(np.isfinite(s)):
            raise CalibrationError("reference scores contain non-finite values")
        meta = dict(metadata or {})
        meta.setdefault("created_at", time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
        meta.setdefault("n_reference", int(s.size))
        return cls(method="conformal", reference_scores=s, metadata=meta)

    @classmethod
    def isotonic(
        cls,
        scores: Sequence[float],
        labels: Sequence[int],
        *,
        metadata: Mapping[str, Any] | None = None,
    ) -> "Calibration":
        x = np.asarray(scores, dtype=np.float64).ravel()
        y = np.asarray(labels, dtype=np.float64).ravel()
        if x.size != y.size:
            raise ValueError("scores and labels must have the same length")
        if x.size < 20:
            raise CalibrationError(
                f"isotonic calibration needs at least 20 labelled traces, got {x.size}"
            )
        order = np.argsort(x)
        xs = x[order]
        ys = y[order]
        fitted = pava(ys)
        # Compact into knots (start of each constant run).
        knots_x: list[float] = [float(xs[0])]
        knots_y: list[float] = [float(fitted[0])]
        for i in range(1, xs.size):
            if fitted[i] != fitted[i - 1]:
                knots_x.append(float(xs[i]))
                knots_y.append(float(fitted[i]))
        if knots_x[-1] != float(xs[-1]):
            knots_x.append(float(xs[-1]))
            knots_y.append(float(fitted[-1]))
        meta = dict(metadata or {})
        meta.setdefault("created_at", time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
        meta.setdefault("n_reference", int(x.size))
        meta.setdefault("positive_rate", float(np.mean(y)))
        return cls(
            method="isotonic",
            reference_scores=np.sort(x),
            knots_x=np.asarray(knots_x),
            knots_y=np.asarray(knots_y),
            metadata=meta,
        )

    # ------------------------------------------------------------------- apply
    @property
    def is_fitted(self) -> bool:
        if self.method == "conformal":
            return self.reference_scores.size > 0
        return self.knots_x.size > 1

    def p_value(self, raw_score: float) -> float | None:
        """Conformal p-value: high means the trace looks coherent."""
        if self.method != "conformal" or self.reference_scores.size == 0:
            return None
        s = np.asarray(self.reference_scores)
        return float((1.0 + np.sum(s >= float(raw_score))) / (s.size + 1.0))

    def transform(self, raw_score: float) -> float:
        """Map a raw score to a calibrated incoherence score in ``[0, 1]``."""
        if not self.is_fitted:
            raise CalibrationError("calibrator is not fitted")
        if self.method == "conformal":
            p = self.p_value(raw_score)
            assert p is not None
            return float(np.clip(1.0 - p, 0.0, 1.0))
        # Isotonic: piecewise-linear interpolation between knots, flat outside.
        return float(
            np.clip(np.interp(float(raw_score), self.knots_x, self.knots_y), 0.0, 1.0)
        )

    def threshold_for(self, alpha: float = 0.05) -> float:
        """Raw-score threshold with conformal false-positive rate ``alpha``."""
        if self.method != "conformal" or self.reference_scores.size == 0:
            raise CalibrationError("thresholds require conformal calibration")
        s = np.sort(np.asarray(self.reference_scores))
        # p = (1 + #{ref >= s_new}) / (n + 1) <= alpha  =>  count <= alpha(n+1) - 1
        k = int(np.floor(alpha * (s.size + 1) - 1))
        k = max(0, min(k, s.size - 1))
        return float(s[s.size - 1 - k]) if k > 0 else float(s[-1])

    def check_compatible(self, model: str, *, strict: bool = False) -> tuple[bool, str]:
        """Check that this calibrator was fitted for ``model``."""
        fitted_model = str(self.metadata.get("model", ""))
        if not fitted_model:
            msg = "calibration artefact has no model metadata"
            return (not strict), msg
        ok = fitted_model == model
        return ok, ("" if ok else f"calibrator fitted for {fitted_model!r}, applied to {model!r}")

    # -------------------------------------------------------------- persistence
    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": SCHEMA_VERSION,
            "method": self.method,
            "reference_scores": self.reference_scores.tolist(),
            "knots_x": self.knots_x.tolist(),
            "knots_y": self.knots_y.tolist(),
            "metadata": dict(self.metadata),
        }

    def to_json(self, *, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent, sort_keys=True)

    def save(self, path: str | Path, *, indent: int = 2) -> Path:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(self.to_json(indent=indent) + "\n", encoding="utf-8")
        return p

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "Calibration":
        version = str(data.get("schema_version", "0"))
        if version.split(".")[0] != SCHEMA_VERSION.split(".")[0]:
            raise CalibrationError(f"unsupported calibration schema version {version!r}")
        method = str(data.get("method", "conformal"))
        if method not in {"conformal", "isotonic"}:
            raise CalibrationError(f"unknown calibration method {method!r}")
        cal = cls(
            method=method,
            reference_scores=np.asarray(data.get("reference_scores", []), dtype=np.float64),
            knots_x=np.asarray(data.get("knots_x", []), dtype=np.float64),
            knots_y=np.asarray(data.get("knots_y", []), dtype=np.float64),
            metadata=dict(data.get("metadata", {})),
        )
        if not cal.is_fitted:
            raise CalibrationError("calibration artefact is empty")
        return cal

    @classmethod
    def load(cls, path: str | Path) -> "Calibration":
        p = Path(path)
        if not p.exists():
            raise CalibrationError(f"calibration file not found: {p}")
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            raise CalibrationError(f"calibration file {p} is not valid JSON: {exc}") from exc
        return cls.from_dict(data)

    @property
    def fingerprint(self) -> str:
        payload = json.dumps(
            {"method": self.method, "ref": self.reference_scores.round(6).tolist()}
        ).encode()
        return hashlib.sha256(payload).hexdigest()[:16]


def corpus_fingerprint(texts: Iterable[str]) -> str:
    """Stable hash of a calibration corpus, recorded in artefact metadata."""
    h = hashlib.sha256()
    for text in texts:
        h.update(text.encode("utf-8", "ignore"))
        h.update(b"\x00")
    return h.hexdigest()[:16]


def evaluate_calibration(
    calibrator: Calibration, scores: Sequence[float], labels: Sequence[int]
) -> dict[str, float]:
    """AUROC and detection rates of a calibrator on a labelled set."""
    s = np.asarray([calibrator.transform(x) for x in scores], dtype=np.float64)
    y = np.asarray(labels, dtype=np.int64)
    return {
        "auroc": auroc(s, y),
        "tpr_at_fpr05": tpr_at_fpr(s, y, 0.05),
        "tpr_at_fpr10": tpr_at_fpr(s, y, 0.10),
        "accuracy_at_0.5": float(np.mean((s >= 0.5) == (y == 1))),
    }


def auroc(scores: Sequence[float], labels: Sequence[int]) -> float:
    """Area under the ROC curve with tie-aware ranking (Mann--Whitney)."""
    s = np.asarray(scores, dtype=np.float64).ravel()
    y = np.asarray(labels, dtype=np.int64).ravel()
    if s.size != y.size:
        raise ValueError("scores and labels must have the same length")
    pos = s[y == 1]
    neg = s[y == 0]
    if pos.size == 0 or neg.size == 0:
        return float("nan")
    # Rank-based formula with average ranks for ties.
    order = np.argsort(np.concatenate([pos, neg]))
    ranks = np.empty(order.size, dtype=np.float64)
    ranks[order] = np.arange(1, order.size + 1)
    # Average ties.
    allv = np.concatenate([pos, neg])
    sorted_v = np.sort(allv)
    # Vectorised tie correction.
    uni, inv, counts = np.unique(sorted_v, return_inverse=True, return_counts=True)
    cum = np.cumsum(counts)
    avg_rank = cum - (counts - 1) / 2.0
    rank_map = dict(zip(uni.tolist(), avg_rank.tolist()))
    ranks = np.array([rank_map[v] for v in allv.tolist()])
    rank_pos = ranks[: pos.size].sum()
    u = rank_pos - pos.size * (pos.size + 1) / 2.0
    return float(u / (pos.size * neg.size))


def tpr_at_fpr(scores: Sequence[float], labels: Sequence[int], fpr_target: float) -> float:
    """True-positive rate at a fixed false-positive rate."""
    s = np.asarray(scores, dtype=np.float64).ravel()
    y = np.asarray(labels, dtype=np.int64).ravel()
    if not np.any(y == 0):
        return float("nan")
    neg_scores = np.sort(s[y == 0])
    # Threshold so that at most fpr_target of negatives exceed it.
    k = int(np.floor(fpr_target * neg_scores.size))
    k = max(0, min(k, neg_scores.size - 1))
    threshold = neg_scores[neg_scores.size - 1 - k]
    tp = float(np.mean(s[y == 1] > threshold)) if np.any(y == 1) else float("nan")
    return tp


def roc_curve(scores: Sequence[float], labels: Sequence[int]) -> dict[str, np.ndarray]:
    """Return FPR/TPR arrays for plotting."""
    s = np.asarray(scores, dtype=np.float64).ravel()
    y = np.asarray(labels, dtype=np.int64).ravel()
    thresholds = np.unique(s)[::-1]
    fpr, tpr = [], []
    n_pos = max(1, int(np.sum(y == 1)))
    n_neg = max(1, int(np.sum(y == 0)))
    for t in thresholds:
        pred = s >= t
        tp = int(np.sum(pred & (y == 1)))
        fp = int(np.sum(pred & (y == 0)))
        fpr.append(fp / n_neg)
        tpr.append(tp / n_pos)
    return {"fpr": np.asarray(fpr), "tpr": np.asarray(tpr), "thresholds": thresholds}
