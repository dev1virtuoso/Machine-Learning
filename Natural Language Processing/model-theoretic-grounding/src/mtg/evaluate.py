"""Evaluation: probe quality, grounding quality, and report generation.

The evaluation answers the three questions the system exists to answer:

1. Can a tiny probe recover the *semantic type* of a constituent from hidden
   states?  (accuracy and macro-F1 against a majority baseline)
2. Can it *denote* -- rank the right model symbol for a constituent given the
   world's candidate symbols?
3. Does the model-theoretic layer actually detect false claims, and how does
   it compare with a purely neural verity probe?

The last one is the deployed question, so it is reported as a decision table
(supported / contradicted / unverifiable) plus AUROC of three detectors.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

from .data import DatasetItem
from .grounding import Grounder
from .metrics import (
    accuracy,
    auroc,
    expected_calibration_error,
    macro_f1,
    per_class_report,
    reciprocal_rank,
    top1,
)
from .probes.bundle import VERITY_LABELS, ProbeBundle
from .probes.extract import FeatureSet
from .worlds import World

logger = logging.getLogger(__name__)

GOLD_TO_STATUS = {
    "true": "supported",
    "false": "contradicted",
    "undefined": "unverifiable",
    "ill_typed": "unverifiable",
}


# ---------------------------------------------------------------------------
# Probe-level evaluation
# ---------------------------------------------------------------------------


def evaluate_probes(
    features: FeatureSet,
    bundle: ProbeBundle,
    worlds: Sequence[World],
    split: str = "test",
) -> Dict[str, Any]:
    """Probe metrics on one split."""
    import torch

    row_split = np.array(features.item_splits)[features.row_item]
    in_split = row_split == split
    other_index = (
        features.type_classes.index("other") if "other" in features.type_classes else -1
    )

    # ---- type probe ------------------------------------------------------
    type_mask = (
        in_split
        & (features.row_kind == 0)
        & (features.row_label >= 0)
        & (features.row_label != other_index)
    )
    x = torch.from_numpy(features.feat[type_mask])
    y = features.row_label[type_mask]
    with torch.inference_mode():
        logits = bundle.type_head(x)
        probs = logits.softmax(dim=-1).numpy()
    preds = probs.argmax(axis=1)
    labels = [c for c in features.type_classes if c != "other"]
    majority = int(np.bincount(y, minlength=len(features.type_classes)).argmax()) if len(y) else 0
    type_metrics = {
        "n": int(type_mask.sum()),
        "accuracy": round(accuracy(y, preds), 4),
        "macro_f1": round(macro_f1(y, preds, len(features.type_classes)), 4),
        "majority_baseline": round(accuracy(y, np.full_like(y, majority)), 4),
        "random_baseline": round(1.0 / max(1, len(labels)), 4),
        "ece": round(
            expected_calibration_error(probs.max(axis=1), preds == y), 4
        ),
        "per_class": per_class_report(y, preds, features.type_classes),
    }

    # ---- denotation probe ------------------------------------------------
    den_mask = in_split & (features.row_kind == 0) & (features.row_symbol >= 0)
    world_by_id = {w.world_id: w for w in worlds}
    rankings: List[List[str]] = []
    golds: List[str] = []
    for index in np.nonzero(den_mask)[0]:
        item_world = features.item_worlds[features.row_item[index]]
        world = world_by_id.get(item_world)
        if world is None:
            continue
        class_name = features.type_classes[features.row_label[index]] if features.row_label[index] >= 0 else "other"
        candidates = _candidate_symbols_for_class(class_name, world)
        if not candidates:
            continue
        scored = bundle.score_symbols(features.feat[index][None, :], candidates)
        rankings.append([entry["symbol"] for entry in scored])
        golds.append(features.symbols[features.row_symbol[index]])
    den_metrics = {
        "n": len(golds),
        "top1": round(top1(rankings, golds), 4) if golds else float("nan"),
        "mrr": round(reciprocal_rank(rankings, golds), 4) if golds else float("nan"),
        "mean_candidates": round(
            float(np.mean([len(r) for r in rankings])) if rankings else 0.0, 2
        ),
        "chance_top1": round(
            float(np.mean([1.0 / max(1, len(r)) for r in rankings])) if rankings else 0.0, 4
        ),
    }

    # ---- verity probe ----------------------------------------------------
    ver_mask = in_split & (features.row_kind == 1) & (features.row_label >= 0)
    xv = torch.from_numpy(features.feat[ver_mask])
    yv = features.row_label[ver_mask]
    with torch.inference_mode():
        ver_probs = bundle.verity_head(xv).softmax(dim=-1).numpy()
    ver_preds = ver_probs.argmax(axis=1)
    binary_mask = yv < 2
    p_true = ver_probs[:, 0]
    ver_metrics = {
        "n": int(ver_mask.sum()),
        "accuracy": round(accuracy(yv, ver_preds), 4),
        "macro_f1": round(macro_f1(yv, ver_preds, 3), 4),
        "random_baseline": round(1.0 / 3.0, 4),
        "ece": round(expected_calibration_error(ver_probs.max(axis=1), ver_preds == yv), 4),
        "auroc_true_vs_false": round(
            auroc(p_true[binary_mask], (yv[binary_mask] == 0).astype(int)), 4
        )
        if binary_mask.sum()
        else float("nan"),
        "auroc_undefined": round(
            auroc(1.0 - ver_probs[:, 2], (yv < 2).astype(int)), 4
        )
        if len(yv)
        else float("nan"),
        "per_class": per_class_report(yv, ver_preds, list(VERITY_LABELS)),
    }
    return {
        "split": split,
        "type": type_metrics,
        "denotation": den_metrics,
        "verity": ver_metrics,
        "probe_parameters": bundle.n_params(),
    }


def _candidate_symbols_for_class(class_name: str, world: World) -> List[str]:
    from .types import arity

    model = world.model
    entities = [
        e
        for e in model.entities
        if not e.startswith("place_") and model.types.get(e)
    ]
    if class_name == "e":
        return entities
    candidates: List[str] = []
    for name, type in model.types.items():
        if name in entities:
            continue
        n_args = arity(type)
        if class_name == "e>t" and n_args == 1:
            candidates.append(name)
        elif class_name == "e>e>t" and n_args == 2:
            candidates.append(name)
    return candidates


# ---------------------------------------------------------------------------
# End-to-end grounding evaluation
# ---------------------------------------------------------------------------


@dataclass
class GroundingReport:
    """Metrics for one grounding configuration."""

    name: str
    n: int
    status_accuracy: float
    decision_accuracy: float
    coverage: float
    precision: float
    detection_auroc: float
    mean_confidence: float
    confusion: Dict[str, Dict[str, int]] = field(default_factory=dict)
    per_template: Dict[str, Dict[str, float]] = field(default_factory=dict)

    def to_json(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "n": self.n,
            "status_accuracy": round(self.status_accuracy, 4),
            "decision_accuracy": round(self.decision_accuracy, 4),
            "coverage": round(self.coverage, 4),
            "precision": round(self.precision, 4),
            "detection_auroc": round(self.detection_auroc, 4),
            "mean_confidence": round(self.mean_confidence, 4),
            "confusion": self.confusion,
            "per_template": self.per_template,
        }


def evaluate_grounding(
    items: Sequence[DatasetItem],
    worlds: Sequence[World],
    grounder: Grounder,
    name: str = "combined",
    split: str = "test",
    use_probes: Optional[bool] = None,
    score_key: str = "combined_error",
    decision: str = "combined",
) -> GroundingReport:
    """Run the full pipeline over a split and score the decisions."""
    world_by_id = {w.world_id: w for w in worlds}
    golds: List[str] = []
    preds: List[str] = []
    scores: List[float] = []
    detection_scores: List[float] = []
    detection_labels: List[int] = []
    confidences: List[float] = []
    confusion: Dict[str, Dict[str, int]] = {}
    per_template: Dict[str, List[int]] = {}

    for item in items:
        if item.split != split:
            continue
        world = world_by_id[item.world_id]
        result = grounder.ground(item.claim, world, use_probes=use_probes)
        gold = GOLD_TO_STATUS.get(item.gold_verdict, "unverifiable")
        if decision == "neural":
            # Probe-only baseline: ignore the model check entirely.
            p_true = result.scores.get("p_true", -1.0)
            if p_true < 0:
                predicted = "unverifiable"
            else:
                predicted = "supported" if p_true >= 0.5 else "contradicted"
        else:
            predicted = result.status
        golds.append(gold)
        preds.append(predicted)
        confidences.append(result.confidence)
        confusion.setdefault(gold, {}).setdefault(predicted, 0)
        confusion[gold][predicted] += 1
        stats = per_template.setdefault(item.template, [0, 0])
        stats[0] += 1
        stats[1] += int(predicted == gold)
        # Detector: "this claim is not supported" (false or undefined).
        scores.append(result.scores.get(score_key, 0.5))
        detection_scores.append(result.scores.get(score_key, 0.5))
        detection_labels.append(1 if item.gold_verdict != "true" else 0)

    status_accuracy = accuracy(
        [{"supported": 0, "contradicted": 1, "unverifiable": 2}[g] for g in golds],
        [{"supported": 0, "contradicted": 1, "unverifiable": 2}[p] for p in preds],
    ) if golds else float("nan")
    decided = [(g, p) for g, p in zip(golds, preds, strict=False) if p != "unverifiable"]
    coverage = len(decided) / len(golds) if golds else float("nan")
    precision = (
        sum(1 for g, p in decided if g == p) / len(decided) if decided else float("nan")
    )
    return GroundingReport(
        name=name,
        n=len(golds),
        status_accuracy=status_accuracy,
        decision_accuracy=precision if decided else float("nan"),
        coverage=coverage,
        precision=precision,
        detection_auroc=auroc(detection_scores, detection_labels) if golds else float("nan"),
        mean_confidence=float(np.mean(confidences)) if confidences else float("nan"),
        confusion=confusion,
        per_template={
            template: {
                "n": values[0],
                "accuracy": round(values[1] / values[0], 4) if values[0] else 0.0,
            }
            for template, values in sorted(per_template.items())
        },
    )


# ---------------------------------------------------------------------------
# Report assembly
# ---------------------------------------------------------------------------


def evaluate_all(
    items: Sequence[DatasetItem],
    worlds: Sequence[World],
    features: FeatureSet,
    bundle: ProbeBundle,
    grounder: Grounder,
    split: str = "test",
) -> Dict[str, Any]:
    """Run every evaluation and return a JSON-serialisable report."""
    if not any(item.split == split for item in items):
        # Tiny corpora may not have a held-out world for the requested split.
        fallback = "val" if any(item.split == "val" for item in items) else "train"
        logger.warning("no items in split %r; evaluating on %r instead", split, fallback)
        split = fallback
    probe_metrics = evaluate_probes(features, bundle, worlds, split=split)
    combined = evaluate_grounding(
        items, worlds, grounder, name="combined", split=split, score_key="combined_error"
    )
    symbolic = evaluate_grounding(
        items,
        worlds,
        grounder,
        name="symbolic_only",
        split=split,
        use_probes=False,
        score_key="symbolic_error",
    )
    neural = evaluate_grounding(
        items,
        worlds,
        grounder,
        name="neural_only",
        split=split,
        score_key="neural_error",
        decision="neural",
    )
    # Strict disagreement policy: abstain whenever probe and checker disagree.
    previous_policy = grounder.config.disagreement_policy
    grounder.config.disagreement_policy = "abstain"
    try:
        strict = evaluate_grounding(
            items, worlds, grounder, name="strict_abstain", split=split,
            score_key="combined_error",
        )
    finally:
        grounder.config.disagreement_policy = previous_policy

    # Parse-selection ablation: same pipeline, type probe disabled for ranking.
    config = grounder.config
    previous = config.use_type_probe_for_parse_selection
    config.use_type_probe_for_parse_selection = False
    try:
        no_selection = evaluate_grounding(
            items, worlds, grounder, name="no_type_selection", split=split,
            score_key="combined_error",
        )
    finally:
        config.use_type_probe_for_parse_selection = previous

    report = {
        "split": split,
        "provenance": {
            "backend": dict(bundle.backend_info or {}),
            "feature_layers": list(features.layers),
            "feature_dim": int(features.feature_dim),
            "probe_parameters": int(bundle.n_params()),
            "lexicon_checksum": str(getattr(bundle, "lexicon_checksum", "")),
            "n_items": len(items),
            "n_worlds": len({item.world_id for item in items}),
            "grounding_config": grounder.config.to_json(),
        },
        "n_items": len([i for i in items if i.split == split]),
        "probes": probe_metrics,
        "grounding": {
            "combined": combined.to_json(),
            "symbolic_only": symbolic.to_json(),
            "neural_only": neural.to_json(),
            "no_type_selection": no_selection.to_json(),
            "strict_abstain": strict.to_json(),
        },
        "verdict_distribution": _verdict_distribution(items, split),
    }
    return report


def _verdict_distribution(items: Sequence[DatasetItem], split: str) -> Dict[str, int]:
    counts: Dict[str, int] = {}
    for item in items:
        if item.split != split:
            continue
        counts[item.gold_verdict] = counts.get(item.gold_verdict, 0) + 1
    return counts


def format_markdown(report: Dict[str, Any], title: str = "Evaluation report") -> str:
    """Render the evaluation report as GitHub-flavoured markdown."""
    lines: List[str] = [f"# {title}", ""]
    lines.append(f"Split: `{report.get('split')}`  ")
    lines.append(f"Items: {report.get('n_items')}")
    lines.append("")
    provenance = report.get("provenance")
    if provenance:
        backend = provenance.get("backend", {})
        lines += [
            "## Provenance",
            "",
            f"- encoder: `{backend.get('kind', 'unknown')}`"
            + (f" (`{backend.get('model_id')}`)" if backend.get("model_id") else ""),
            f"- pooled layers: {provenance.get('feature_layers')}, "
            f"feature dimension {provenance.get('feature_dim')}",
            f"- probe parameters: {provenance.get('probe_parameters'):,}",
            f"- lexicon checksum: `{provenance.get('lexicon_checksum')}`",
            f"- corpus: {provenance.get('n_items')} claims over "
            f"{provenance.get('n_worlds')} worlds",
            "",
        ]
    probes = report.get("probes", {})
    t = probes.get("type", {})
    lines += [
        "## Probe metrics",
        "",
        "| task | metric | value | baseline |",
        "| --- | --- | --- | --- |",
        f"| type | accuracy | {t.get('accuracy')} | majority {t.get('majority_baseline')} |",
        f"| type | macro-F1 | {t.get('macro_f1')} | random {t.get('random_baseline')} |",
        f"| type | ECE | {t.get('ece')} | - |",
    ]
    d = probes.get("denotation", {})
    lines.append(
        f"| denotation | top-1 | {d.get('top1')} | chance {d.get('chance_top1')} |"
    )
    lines.append(f"| denotation | MRR | {d.get('mrr')} | - |")
    v = probes.get("verity", {})
    lines.append(f"| verity | accuracy | {v.get('accuracy')} | random {v.get('random_baseline')} |")
    lines.append(f"| verity | AUROC true/false | {v.get('auroc_true_vs_false')} | - |")
    lines.append(f"| verity | ECE | {v.get('ece')} | - |")
    lines.append("")
    params = probes.get("probe_parameters")
    if params:
        lines.append(f"Total probe parameters: **{params:,}**")
        lines.append("")

    lines += [
        "## Grounding decisions",
        "",
        "| configuration | status acc. | coverage | precision on decided | detection AUROC |",
        "| --- | --- | --- | --- | --- |",
    ]
    for key, label in [
        ("combined", "symbolic + probes"),
        ("symbolic_only", "symbolic only"),
        ("neural_only", "probe only"),
        ("no_type_selection", "no type-based selection"),
        ("strict_abstain", "strict (abstain on disagreement)"),
    ]:
        entry = report.get("grounding", {}).get(key, {})
        lines.append(
            f"| {label} | {entry.get('status_accuracy')} | {entry.get('coverage')} | "
            f"{entry.get('precision')} | {entry.get('detection_auroc')} |"
        )
    lines.append("")
    combined = report.get("grounding", {}).get("combined", {})
    confusion = combined.get("confusion", {})
    if confusion:
        statuses = ["supported", "contradicted", "unverifiable"]
        lines += [
            "### Confusion matrix (gold rows, predicted columns)",
            "",
            "| gold \\ predicted | " + " | ".join(statuses) + " |",
            "| --- | " + " | ".join(["---"] * len(statuses)) + " |",
        ]
        for gold in statuses:
            row = confusion.get(gold, {})
            lines.append(
                f"| {gold} | " + " | ".join(str(row.get(s, 0)) for s in statuses) + " |"
            )
        lines.append("")
    return "\n".join(lines)


def save_report(report: Dict[str, Any], path: str | Path, title: str = "Evaluation report") -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(format_markdown(report, title), encoding="utf-8")
    json_path = path.with_suffix(".json")
    json_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return path
