"""Dependency-free metrics (accuracy, macro-F1, AUROC, MRR, calibration)."""

from __future__ import annotations

from typing import Dict, Iterable, List, Sequence, Tuple

import numpy as np


def accuracy(y_true: Sequence[int], y_pred: Sequence[int]) -> float:
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    if len(y_true) == 0:
        return float("nan")
    return float((y_true == y_pred).mean())


def macro_f1(y_true: Sequence[int], y_pred: Sequence[int], n_classes: int) -> float:
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    scores: List[float] = []
    for label in range(n_classes):
        tp = int(((y_pred == label) & (y_true == label)).sum())
        fp = int(((y_pred == label) & (y_true != label)).sum())
        fn = int(((y_pred != label) & (y_true == label)).sum())
        if tp + fp + fn == 0:
            continue
        precision = tp / max(1, tp + fp)
        recall = tp / max(1, tp + fn)
        scores.append(
            0.0 if precision + recall == 0 else 2 * precision * recall / (precision + recall)
        )
    return float(np.mean(scores)) if scores else float("nan")


def per_class_report(
    y_true: Sequence[int], y_pred: Sequence[int], labels: Sequence[str]
) -> Dict[str, Dict[str, float]]:
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    report: Dict[str, Dict[str, float]] = {}
    for index, name in enumerate(labels):
        tp = int(((y_pred == index) & (y_true == index)).sum())
        fp = int(((y_pred == index) & (y_true != index)).sum())
        fn = int(((y_pred != index) & (y_true == index)).sum())
        precision = tp / max(1, tp + fp)
        recall = tp / max(1, tp + fn)
        f1 = 0.0 if precision + recall == 0 else 2 * precision * recall / (precision + recall)
        report[name] = {
            "support": int((y_true == index).sum()),
            "precision": round(precision, 4),
            "recall": round(recall, 4),
            "f1": round(f1, 4),
        }
    return report


def auroc(scores: Sequence[float], labels: Sequence[int]) -> float:
    """Area under the ROC curve; ``labels`` are 1 for positives.

    Implemented with the rank-sum identity, so ties are handled correctly
    without external dependencies.
    """
    scores = np.asarray(scores, dtype=float)
    labels = np.asarray(labels, dtype=int)
    n_pos = int(labels.sum())
    n_neg = int(len(labels) - n_pos)
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    order = np.argsort(scores, kind="mergesort")
    ranks = np.empty(len(scores), dtype=float)
    sorted_scores = scores[order]
    # average ranks for ties
    i = 0
    while i < len(sorted_scores):
        j = i
        while j + 1 < len(sorted_scores) and sorted_scores[j + 1] == sorted_scores[i]:
            j += 1
        average_rank = (i + j) / 2.0 + 1.0
        ranks[order[i : j + 1]] = average_rank
        i = j + 1
    rank_sum = float(ranks[labels == 1].sum())
    return (rank_sum - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)


def expected_calibration_error(
    confidences: Sequence[float], correct: Sequence[bool], n_bins: int = 10
) -> float:
    confidences = np.asarray(confidences, dtype=float)
    correct = np.asarray(correct, dtype=float)
    if len(confidences) == 0:
        return float("nan")
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    total = 0.0
    for index in range(n_bins):
        low, high = edges[index], edges[index + 1]
        mask = (confidences > low) & (confidences <= high) if index else (
            (confidences >= low) & (confidences <= high)
        )
        count = int(mask.sum())
        if count == 0:
            continue
        confidence = float(confidences[mask].mean())
        accuracy_ = float(correct[mask].mean())
        total += (count / len(confidences)) * abs(confidence - accuracy_)
    return float(total)


def reciprocal_rank(rankings: Iterable[Sequence[str]], golds: Iterable[str]) -> float:
    """Mean reciprocal rank of the gold item in each ranking."""
    values: List[float] = []
    for ranking, gold in zip(rankings, golds, strict=False):
        for position, candidate in enumerate(ranking, start=1):
            if candidate == gold:
                values.append(1.0 / position)
                break
        else:
            values.append(0.0)
    return float(np.mean(values)) if values else float("nan")


def top1(rankings: Iterable[Sequence[str]], golds: Iterable[str]) -> float:
    hits = [1.0 if list(r)[:1] == [g] else 0.0 for r, g in zip(rankings, golds, strict=False)]
    return float(np.mean(hits)) if hits else float("nan")


def bootstrap_ci(
    values: Sequence[float], n_boot: int = 1000, alpha: float = 0.05, seed: int = 0
) -> Tuple[float, float, float]:
    """Mean and percentile bootstrap confidence interval."""
    values = np.asarray(values, dtype=float)
    if len(values) == 0:
        return (float("nan"),) * 3
    rng = np.random.default_rng(seed)
    means = np.array(
        [rng.choice(values, size=len(values), replace=True).mean() for _ in range(n_boot)]
    )
    return (
        float(values.mean()),
        float(np.quantile(means, alpha / 2)),
        float(np.quantile(means, 1 - alpha / 2)),
    )
