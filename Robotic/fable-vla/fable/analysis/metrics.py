"""Metrics for continual learning runs.

The headline numbers are deliberately *not* the final success rate alone.  The
research plan asks for the joint curve of

    average forgetting  x  final success rate  x  peak memory,

so :func:`compute_metrics` returns all three plus a scalar composite
``ACC * (1 - F)`` and the 2-D Pareto helpers used to compare methods.
"""

from __future__ import annotations

from typing import Dict, Iterable, List, Sequence, Tuple

import numpy as np

__all__ = [
    "forgetting_per_task",
    "compute_metrics",
    "pareto_front",
    "hypervolume_2d",
    "aggregate_runs",
]


def forgetting_per_task(acc: np.ndarray) -> np.ndarray:
    """``F_t = max_{s in [t, T-1]} acc[t, s] - acc[t, T-1]`` for every old task."""
    acc = np.asarray(acc, dtype=np.float64)
    T = acc.shape[0]
    if T <= 1:
        return np.zeros(0)
    out = []
    for t in range(T - 1):
        history = acc[t, t : T]
        history = history[~np.isnan(history)]
        if history.size == 0:
            continue
        out.append(float(np.nanmax(history) - history[-1]))
    return np.asarray(out, dtype=np.float64)


def compute_metrics(acc: np.ndarray) -> Dict[str, float]:
    """Continual-learning summary of a ``T x T`` accuracy matrix (NaN above diagonal)."""
    acc = np.asarray(acc, dtype=np.float64)
    T = acc.shape[0]
    final = acc[:, T - 1]
    final = final[~np.isnan(final)]
    diag = np.diag(acc)
    diag = diag[~np.isnan(diag)]

    forgetting = forgetting_per_task(acc)
    avg_acc = float(np.mean(final)) if final.size else 0.0
    avg_forgetting = float(np.mean(forgetting)) if forgetting.size else 0.0
    worst_forgetting = float(np.max(forgetting)) if forgetting.size else 0.0
    learning = float(np.mean(diag)) if diag.size else 0.0
    bwt = (
        float(np.mean([acc[t, T - 1] - acc[t, t] for t in range(T - 1)]))
        if T > 1
        else 0.0
    )
    stability = float(1.0 - avg_forgetting)
    return {
        "avg_accuracy": round(avg_acc, 4),
        "avg_forgetting": round(avg_forgetting, 4),
        "worst_forgetting": round(worst_forgetting, 4),
        "learning_accuracy": round(learning, 4),
        "backward_transfer": round(bwt, 4),
        "stability": round(stability, 4),
        "composite": round(avg_acc * stability, 4),
        "n_tasks": int(T),
    }


# --------------------------------------------------------------------------------------
# Pareto helpers
# --------------------------------------------------------------------------------------
def pareto_front(points: Sequence[Tuple[float, float]]) -> List[Tuple[float, float]]:
    """Non-dominated points maximising both coordinates."""
    pts = sorted(points, key=lambda p: (-p[0], -p[1]))
    front: List[Tuple[float, float]] = []
    best_y = -np.inf
    for x, y in pts:
        if y > best_y:
            front.append((x, y))
            best_y = y
    return front


def hypervolume_2d(points: Sequence[Tuple[float, float]], reference: Tuple[float, float] = (0.0, 0.0)) -> float:
    """Dominated hyper-volume of a 2-D maximisation front (bigger is better)."""
    front = pareto_front(points)
    if not front:
        return 0.0
    front = [p for p in front if p[0] > reference[0] and p[1] > reference[1]]
    if not front:
        return 0.0
    front = sorted(front)
    volume = 0.0
    prev_x = reference[0]
    for x, y in front:
        volume += (x - prev_x) * (y - reference[1])
        prev_x = x
    return float(volume)


def aggregate_runs(rows: Iterable[Dict[str, object]]) -> Dict[str, Dict[str, float]]:
    """Group run rows by method and average the headline metrics."""
    groups: Dict[str, List[Dict[str, float]]] = {}
    for row in rows:
        method = str(row.get("method", row.get("name", "run")))
        groups.setdefault(method, []).append(
            {k: float(v) for k, v in row.items() if isinstance(v, (int, float)) and k in _AGG_KEYS}
        )
    out: Dict[str, Dict[str, float]] = {}
    for method, items in groups.items():
        keys = sorted({k for item in items for k in item})
        out[method] = {
            k: float(np.mean([item[k] for item in items if k in item])) for k in keys
        }
        out[method]["n_runs"] = len(items)
    return out


_AGG_KEYS = {
    "avg_accuracy",
    "avg_forgetting",
    "worst_forgetting",
    "composite",
    "learning_accuracy",
    "peak_memory_mb",
    "final_rank_cap",
    "elapsed_s",
}
