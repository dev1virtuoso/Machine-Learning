"""Statistics for experiment 1: paired tests, bootstrap intervals, ranking.

No scikit-learn dependency: the few estimators needed are implemented here so
the scientific protocol is explicit and auditable.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import stats

__all__ = [
    "McNemarResult",
    "mcnemar_exact",
    "paired_bootstrap_ci",
    "bootstrap_mean_ci",
    "ranking_metrics",
    "odds_ratio",
    "cohens_h",
]


@dataclass
class McNemarResult:
    """Exact McNemar test on paired binary outcomes."""

    n_discordant: int
    b: int  # method A correct, method B wrong
    c: int  # method A wrong, method B correct
    statistic: float
    pvalue: float
    alpha: float

    @property
    def significant(self) -> bool:
        return bool(self.pvalue < self.alpha)

    @property
    def odds_ratio(self) -> float:
        if self.c == 0:
            return float("inf") if self.b > 0 else 1.0
        return float(self.b / self.c)

    def to_dict(self) -> dict:
        return {
            "n_discordant": self.n_discordant,
            "b_fisher_only": self.b,
            "c_baseline_only": self.c,
            "statistic": self.statistic,
            "pvalue": self.pvalue,
            "alpha": self.alpha,
            "significant": self.significant,
            "odds_ratio": self.odds_ratio,
        }


def mcnemar_exact(correct_a: np.ndarray, correct_b: np.ndarray, alpha: float = 0.05) -> McNemarResult:
    """Two-sided exact McNemar test for paired accuracy (binomial, no chi-square approx)."""
    correct_a = np.asarray(correct_a, dtype=bool)
    correct_b = np.asarray(correct_b, dtype=bool)
    if correct_a.shape != correct_b.shape:
        raise ValueError("the two correctness vectors must have the same shape")
    b = int(np.sum(correct_a & ~correct_b))
    c = int(np.sum(~correct_a & correct_b))
    n = b + c
    if n == 0:
        pvalue = 1.0
        statistic = 0.0
    else:
        result = stats.binomtest(min(b, c), n, 0.5, alternative="two-sided")
        pvalue = float(min(1.0, result.pvalue))
        statistic = float((b - c) ** 2 / n)
    return McNemarResult(n_discordant=n, b=b, c=c, statistic=statistic, pvalue=pvalue, alpha=float(alpha))


def paired_bootstrap_ci(
    values_a: np.ndarray,
    values_b: np.ndarray,
    n_boot: int = 2000,
    alpha: float = 0.05,
    seed: int = 0,
) -> dict:
    """Percentile bootstrap CI for the paired mean difference ``mean(a) - mean(b)``."""
    values_a = np.asarray(values_a, dtype=np.float64)
    values_b = np.asarray(values_b, dtype=np.float64)
    if values_a.shape != values_b.shape:
        raise ValueError("paired arrays must have the same shape")
    differences = values_a - values_b
    n = differences.shape[0]
    rng = np.random.default_rng(seed)
    boot = np.empty(int(n_boot), dtype=np.float64)
    for i in range(int(n_boot)):
        indices = rng.integers(0, n, size=n)
        boot[i] = differences[indices].mean()
    lo, hi = np.quantile(boot, [alpha / 2.0, 1.0 - alpha / 2.0])
    return {
        "mean_difference": float(differences.mean()),
        "ci_low": float(lo),
        "ci_high": float(hi),
        "std_error": float(boot.std(ddof=1)),
        "n_boot": int(n_boot),
        "significant": bool(lo > 0.0 or hi < 0.0),
    }


def bootstrap_mean_ci(
    values: np.ndarray,
    n_boot: int = 2000,
    alpha: float = 0.05,
    seed: int = 0,
) -> dict:
    values = np.asarray(values, dtype=np.float64)
    if values.size == 0:
        return {"mean": float("nan"), "ci_low": float("nan"), "ci_high": float("nan"), "n_boot": 0}
    rng = np.random.default_rng(seed)
    boot = np.array([values[rng.integers(0, values.size, size=values.size)].mean() for _ in range(int(n_boot))])
    lo, hi = np.quantile(boot, [alpha / 2.0, 1.0 - alpha / 2.0])
    return {
        "mean": float(values.mean()),
        "ci_low": float(lo),
        "ci_high": float(hi),
        "std": float(values.std(ddof=1)) if values.size > 1 else 0.0,
        "n_boot": int(n_boot),
    }


def ranking_metrics(distances: np.ndarray, labels: np.ndarray) -> dict:
    """Ranking quality of a distance matrix ``(N, C)`` against true concept indices.

    Lower distance must mean stronger association.  Ranks are 1-based.
    """
    distances = np.asarray(distances, dtype=np.float64)
    labels = np.asarray(labels, dtype=np.int64)
    if distances.ndim != 2:
        raise ValueError("distances must be 2-D (n, C)")
    if len(labels) != distances.shape[0]:
        raise ValueError("labels length does not match distances")
    ranks = np.empty(len(labels), dtype=np.int64)
    for i, label in enumerate(labels):
        ranks[i] = 1 + int(np.sum(distances[i] < distances[i, label]))
    reciprocal = 1.0 / ranks
    return {
        "top1_accuracy": float(np.mean(ranks == 1)),
        "top3_accuracy": float(np.mean(ranks <= 3)),
        "mean_rank": float(ranks.mean()),
        "median_rank": float(np.median(ranks)),
        "mrr": float(reciprocal.mean()),
        "normalised_mrr": float((reciprocal.mean() - 1.0 / distances.shape[1]) / (1.0 - 1.0 / distances.shape[1])),
        "n": int(len(labels)),
    }


def odds_ratio(b: int, c: int) -> float:
    if c == 0:
        return float("inf") if b > 0 else 1.0
    return float(b / c)


def cohens_h(p1: float, p2: float) -> float:
    """Effect size for the difference of two proportions (arcsine transform)."""
    return float(2.0 * np.arcsin(np.sqrt(p1)) - 2.0 * np.arcsin(np.sqrt(p2)))
