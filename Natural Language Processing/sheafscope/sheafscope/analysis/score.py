"""Scoring: from sheaf energies to a calibrated, decisions-ready number.

The score is deliberately layered and inspectable:

``raw_score``
    A convex combination of per-layer *harmonics fractions* ``h1_fraction``.
    Each ``h1_fraction`` is dimensionless (it is the share of a layer's meaning
    energy that does not glue globally) and lies in ``[0, 1]``.  The convex
    combination is therefore also in ``[0, 1]`` and has a direct reading: *the
    fraction of the analysed meaning that fails to assemble into one global
    section*, averaged over the layers with configured weights.
``score``
    The calibrated anomaly score: ``1 - conformal p-value`` when a calibration
    artefact is supplied, otherwise the raw score.  Higher means more
    incoherent.
``level``
    A three-way decision (``coherent`` / ``watch`` / ``incoherent``) derived
    from the conformal p-value when available, and from fixed bands otherwise.

Why *not* a single sheaf: the layers answer different questions (is the
question represented stably? is the answer represented stably? do the claims
agree?).  Collapsing them into one Laplacian would hide the failure mode; the
report keeps them separate and exposes the weighted sum for the final decision.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

import numpy as np

from sheafscope.sheaf.spectrum import SheafSpectrum

DEFAULT_WEIGHTS: dict[str, float] = {
    "linear_question": 0.20,
    "linear_answer": 0.30,
    "statistical": 0.30,
    "claim": 0.20,
}

# Heuristic bands used only when no calibration artefact is present.  They are
# derived from the bundled coherent corpus plus the Qwen2.5-0.5B/1.5B case
# studies: coherent traces score ~0.07-0.15, claim conflicts ~0.26-0.28.
# These bands carry **no frequency guarantee** -- conformal calibration is the
# supported path for decisions (see docs/THEORY.md, Proposition 8).
DEFAULT_BANDS: tuple[float, float] = (0.20, 0.32)


@dataclass
class LayerScore:
    """Scalar summary of one sheaf layer."""

    name: str
    h1_fraction: float
    residual_ratio: float
    n_nodes: int
    n_edges: int
    weight: float
    active: bool = True
    spectral_gap_ratio: float = 0.0
    fr_distance_mean: float | None = None
    extra: dict[str, Any] = field(default_factory=dict)

    @property
    def contribution(self) -> float:
        return float(self.weight * self.h1_fraction) if self.active else 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "h1_fraction": self.h1_fraction,
            "residual_ratio": self.residual_ratio,
            "n_nodes": self.n_nodes,
            "n_edges": self.n_edges,
            "weight": self.weight,
            "active": self.active,
            "contribution": self.contribution,
            "spectral_gap_ratio": self.spectral_gap_ratio,
            "fr_distance_mean": self.fr_distance_mean,
            "extra": dict(self.extra),
        }


def layer_score_from_spectrum(
    name: str,
    spectrum: SheafSpectrum,
    *,
    weight: float,
    n_nodes: int,
    n_edges: int,
    fr_distance_mean: float | None = None,
    extra: Mapping[str, Any] | None = None,
) -> LayerScore:
    """Summarise a spectrum as a layer score."""
    gap_ratio = 0.0
    if spectrum.lambda_max > 1e-15 and spectrum.spectral_gap > 0:
        gap_ratio = float(spectrum.spectral_gap / spectrum.lambda_max)
    return LayerScore(
        name=name,
        h1_fraction=float(np.clip(spectrum.h1_fraction, 0.0, 1.0)),
        residual_ratio=float(np.clip(spectrum.residual_ratio, 0.0, 1.0)),
        n_nodes=int(n_nodes),
        n_edges=int(n_edges),
        weight=float(weight),
        active=int(n_edges) > 0,
        spectral_gap_ratio=gap_ratio,
        fr_distance_mean=fr_distance_mean,
        extra=dict(extra or {}),
    )


def combine(
    layers: Sequence[LayerScore],
    *,
    weights: Mapping[str, float] | None = None,
    conflict_signal: float = 0.0,
) -> tuple[float, dict[str, Any]]:
    """Weighted combination of layer scores with inactive-layer renormalisation.

    ``conflict_signal`` is an extra, rule-based hard signal (e.g. two claims in
    the same response asserting different numbers for the same entity).  It is
    folded into the claim layer as ``max(h1, conflict_signal)`` so that a
    definite contradiction is never averaged away.
    """
    weights = dict(weights or DEFAULT_WEIGHTS)
    adjusted: list[LayerScore] = []
    total_weight = 0.0
    for layer in layers:
        w = float(weights.get(layer.name, layer.weight))
        if layer.name == "claim" and conflict_signal > 0:
            base = max(layer.h1_fraction, float(np.clip(conflict_signal, 0.0, 1.0)))
            layer = LayerScore(
                name=layer.name,
                h1_fraction=base,
                residual_ratio=layer.residual_ratio,
                n_nodes=layer.n_nodes,
                n_edges=layer.n_edges,
                weight=w,
                active=layer.active,
                spectral_gap_ratio=layer.spectral_gap_ratio,
                fr_distance_mean=layer.fr_distance_mean,
                extra={**layer.extra, "conflict_signal": float(conflict_signal)},
            )
        adjusted.append(layer)
        if layer.active:
            total_weight += w
    if total_weight <= 0:
        return 0.0, {"weights": {}, "total_weight": 0.0, "active_layers": []}
    raw = sum(float(w) * layer.h1_fraction for layer, w in zip(adjusted, (weights.get(l.name, l.weight) for l in adjusted)) if layer.active) / total_weight
    used = {
        layer.name: float(weights.get(layer.name, layer.weight)) / total_weight
        for layer in adjusted
        if layer.active
    }
    return float(np.clip(raw, 0.0, 1.0)), {
        "weights": used,
        "total_weight": total_weight,
        "active_layers": [l.name for l in adjusted if l.active],
    }


def level_from_p_value(p_value: float | None, score: float, *, bands: tuple[float, float] = DEFAULT_BANDS) -> str:
    """Three-way decision."""
    if p_value is not None:
        if p_value <= 0.05:
            return "incoherent"
        if p_value <= 0.20:
            return "watch"
        return "coherent"
    watch, incoherent = bands
    if score >= incoherent:
        return "incoherent"
    if score >= watch:
        return "watch"
    return "coherent"


def severity_from_decision(level: str, score: float, p_value: float | None = None) -> str:
    """Human-facing severity consistent with the *decision*, not the raw score.

    With a conformal calibrator, ``score = 1 - p`` is an anomaly score rather
    than a probability, so severity must follow the level (and p-value) or the
    report contradicts itself.
    """
    if level == "coherent":
        return "low"
    if level == "watch":
        return "medium" if score < 0.7 else "high"
    if p_value is not None:
        return "critical" if p_value <= 0.01 else "high"
    return "critical" if score >= 0.6 else "high"


def severity_from_score(score: float) -> str:
    """Human-facing severity bucket, consistent with the report's failure list."""
    if score >= 0.6:
        return "critical"
    if score >= 0.45:
        return "high"
    if score >= 0.3:
        return "medium"
    return "low"


def feature_vector(layers: Sequence[LayerScore], *, extra: Mapping[str, float] | None = None) -> dict[str, float]:
    """Flatten the layer scores into a model-readable feature dict."""
    feats: dict[str, float] = {}
    for layer in layers:
        feats[f"{layer.name}.h1_fraction"] = float(layer.h1_fraction)
        feats[f"{layer.name}.residual_ratio"] = float(layer.residual_ratio)
        feats[f"{layer.name}.gap_ratio"] = float(layer.spectral_gap_ratio)
        feats[f"{layer.name}.active"] = 1.0 if layer.active else 0.0
        if layer.fr_distance_mean is not None:
            feats[f"{layer.name}.fr_distance_mean"] = float(layer.fr_distance_mean)
    for key, value in (extra or {}).items():
        feats[key] = float(value)
    return feats
