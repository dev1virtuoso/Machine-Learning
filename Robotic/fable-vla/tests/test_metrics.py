"""Tests for the continual-learning metrics."""

import numpy as np
import pytest

from fable.analysis.metrics import (
    compute_metrics,
    forgetting_per_task,
    hypervolume_2d,
    pareto_front,
)


def _matrix():
    # T=3, acc[i, j] = success of task i after checkpoint j
    return np.array(
        [
            [0.90, 0.60, 0.30],
            [np.nan, 0.80, 0.50],
            [np.nan, np.nan, 0.70],
        ]
    )


def test_forgetting_per_task():
    f = forgetting_per_task(_matrix())
    assert f.shape == (2,)
    assert f[0] == pytest.approx(0.60)  # max(0.9, 0.6, 0.3) - 0.3
    assert f[1] == pytest.approx(0.30)  # max(0.8, 0.5) - 0.5


def test_compute_metrics():
    m = compute_metrics(_matrix())
    assert m["avg_accuracy"] == pytest.approx((0.30 + 0.50 + 0.70) / 3, abs=1e-4)
    assert m["avg_forgetting"] == pytest.approx(0.45, abs=1e-4)
    assert m["worst_forgetting"] == pytest.approx(0.60, abs=1e-4)
    assert m["stability"] == pytest.approx(0.55, abs=1e-4)
    assert m["composite"] == pytest.approx(0.5 * 0.55, abs=1e-3)
    assert m["n_tasks"] == 3


def test_single_task_has_no_forgetting():
    m = compute_metrics(np.array([[0.5]]))
    assert m["avg_forgetting"] == 0.0
    assert m["composite"] == pytest.approx(0.5)


def test_perfect_stream():
    acc = np.full((4, 4), np.nan)
    rows, cols = np.tril_indices(4)
    acc[rows, cols] = 1.0
    m = compute_metrics(acc)
    assert m["avg_accuracy"] == pytest.approx(1.0)
    assert m["avg_forgetting"] == pytest.approx(0.0)
    assert m["composite"] == pytest.approx(1.0)


def test_pareto_and_hypervolume():
    points = [(0.2, 0.9), (0.5, 0.6), (0.9, 0.2), (0.3, 0.5)]
    front = pareto_front(points)
    assert front == [(0.9, 0.2), (0.5, 0.6), (0.2, 0.9)]
    hv = hypervolume_2d(points, reference=(0, 0))
    # front sorted by x: (0.2,0.9), (0.5,0.6), (0.9,0.2)
    assert hv == pytest.approx(0.2 * 0.9 + 0.3 * 0.6 + 0.4 * 0.2, abs=1e-9)
