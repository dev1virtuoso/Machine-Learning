"""Metrics for benchmark reporting: exact match, bootstrap confidence intervals."""

from __future__ import annotations

import random
from collections.abc import Sequence

import numpy as np


def accuracy(correct: Sequence[bool]) -> float:
    """Fraction of correct predictions (``0.0`` for an empty sample)."""
    if not correct:
        return 0.0
    return float(sum(bool(c) for c in correct)) / len(correct)


def bootstrap_ci(
    correct: Sequence[bool],
    n_boot: int = 1000,
    alpha: float = 0.05,
    seed: int = 0,
) -> tuple[float, float, float]:
    """Bootstrap confidence interval for a Bernoulli accuracy.

    Returns ``(point, low, high)``.  Deterministic given ``seed``.
    """
    if not correct:
        return 0.0, 0.0, 0.0
    data = np.asarray([1.0 if c else 0.0 for c in correct], dtype=np.float64)
    point = float(data.mean())
    rng = np.random.default_rng(seed)
    n = len(data)
    idx = rng.integers(0, n, size=(n_boot, n))
    means = data[idx].mean(axis=1)
    low = float(np.quantile(means, alpha / 2))
    high = float(np.quantile(means, 1 - alpha / 2))
    return point, max(0.0, low), min(1.0, high)


def summarize(correct: Sequence[bool], seed: int = 0) -> dict[str, float]:
    """Point estimate, CI and sample size in one dictionary."""
    point, low, high = bootstrap_ci(correct, seed=seed)
    return {"accuracy": point, "ci_low": low, "ci_high": high, "n": float(len(correct))}


def wilson_interval(successes: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """Wilson score interval (closed form, useful for tiny benchmark runs)."""
    if n == 0:
        return 0.0, 0.0
    p = successes / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    margin = z * ((p * (1 - p) / n + z * z / (4 * n * n)) ** 0.5) / denom
    return max(0.0, centre - margin), min(1.0, centre + margin)


def paired_bootstrap_delta(
    correct_a: Sequence[bool],
    correct_b: Sequence[bool],
    n_boot: int = 1000,
    seed: int = 0,
) -> tuple[float, float, float]:
    """Bootstrap CI for ``accuracy(a) - accuracy(b)`` on paired samples."""
    if len(correct_a) != len(correct_b) or not correct_a:
        return 0.0, 0.0, 0.0
    a = np.asarray([1.0 if c else 0.0 for c in correct_a])
    b = np.asarray([1.0 if c else 0.0 for c in correct_b])
    delta = a - b
    rng = random.Random(seed)
    n = len(delta)
    means = []
    for _ in range(n_boot):
        idx = [rng.randrange(n) for _ in range(n)]
        means.append(float(delta[idx].mean()))
    means.sort()
    return (
        float(delta.mean()),
        means[int(0.025 * n_boot)],
        means[int(0.975 * n_boot)],
    )
