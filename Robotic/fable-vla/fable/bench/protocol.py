"""Statistical protocol for the FABLE semantic-conflict benchmark.

This module exists because the v0.1 evaluation was not *resolvable*: twelve
closed-loop episodes with +-0.06--0.08 noise, no confidence intervals, no power
analysis, and a ranking read off point estimates.  A benchmark whose noise band is
wider than the effect it claims to measure cannot distinguish a better method from
a luckier seed.

Every helper here is dependency-free (numpy only; the normal quantile comes from
:mod:`statistics`).  The rules this module enforces are also written down in
``benchmarks/README.md``:

1. **Never emit a number without its episode count and a CI.**  Use
   :func:`wilson_interval` for a single proportion, :func:`bootstrap_ci` /
   :func:`accuracy_ci` for a statistic over episodes, and
   :func:`forgetting_ci` for forgetting.
2. **Never compare methods run under different protocols.**  :func:`compare`
   raises unless the summaries were produced by the same :class:`EvalProtocol`.
3. **Never rank noise.**  :func:`compare` returns a :class:`ComparisonRow` per
   method and marks ``significant=False`` (``verdict="inconclusive"``) whenever
   the paired CI crosses zero after Holm correction.

The two-proportion sample-size helpers (:func:`required_episodes` and
:func:`min_detectable_effect`) are **normal approximations**, not exact tests:
they ignore continuity correction, assume equal episode counts per arm and
independent episodes.  They are planning aids -- they tell you the order of
magnitude of the episode budget, not a guarantee.  The exact statements in a
report always come from the bootstrap CIs.
"""

from __future__ import annotations

import math
import warnings
from dataclasses import asdict, dataclass, field, fields
from statistics import NormalDist
from typing import Callable, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

__all__ = [
    "z_value",
    "wilson_interval",
    "bootstrap_ci",
    "paired_bootstrap_ci",
    "paired_bootstrap_test",
    "accuracy_ci",
    "forgetting_ci",
    "holm_adjust",
    "required_episodes",
    "min_detectable_effect",
    "EvalProtocol",
    "FamilySummary",
    "MethodSummary",
    "ComparisonRow",
    "compare",
    "protocol_signature",
]

_NORMAL = NormalDist()


# --------------------------------------------------------------------------------------
# Quantiles
# --------------------------------------------------------------------------------------
def z_value(alpha: float = 0.05) -> float:
    """Two-sided standard-normal critical value for level ``alpha``."""
    if not 0.0 < alpha < 1.0:
        raise ValueError(f"alpha must be in (0, 1), got {alpha!r}")
    return float(_NORMAL.inv_cdf(1.0 - alpha / 2.0))


# --------------------------------------------------------------------------------------
# Single proportion: Wilson score interval
# --------------------------------------------------------------------------------------
def wilson_interval(successes: float, n: int, alpha: float = 0.05) -> Tuple[float, float]:
    """Wilson score interval for a binomial proportion.

    The Wilson interval is used instead of the Wald interval because it stays
    inside ``[0, 1]`` and behaves sanely at 0 successes / n and n successes / n,
    which is exactly the regime a hard semantic benchmark lives in.  It requires
    only the success count and the number of episodes, so an *aggregate* success
    rate reported by an external method can still be given a CI -- assuming its
    episodes were independent and its protocol matched.

    ``8/10`` gives approximately ``(0.490, 0.943)`` at 95%.
    """
    n = int(n)
    if n < 0:
        raise ValueError(f"n must be non-negative, got {n}")
    if n == 0:
        return (0.0, 1.0)
    k = float(successes)
    if k < 0 or k > n:
        raise ValueError(f"successes must be in [0, {n}], got {successes!r}")
    z = z_value(alpha)
    p = k / n
    denom = 1.0 + z * z / n
    centre = (p + z * z / (2.0 * n)) / denom
    half = (z / denom) * math.sqrt(p * (1.0 - p) / n + z * z / (4.0 * n * n))
    return (max(0.0, centre - half), min(1.0, centre + half))


# --------------------------------------------------------------------------------------
# Bootstrap
# --------------------------------------------------------------------------------------
def _percentile_interval(samples: np.ndarray, alpha: float) -> Tuple[float, float]:
    lo = float(np.quantile(samples, alpha / 2.0))
    hi = float(np.quantile(samples, 1.0 - alpha / 2.0))
    return (lo, hi)


def bootstrap_ci(
    values: Sequence[float],
    statistic: Callable[[np.ndarray], float] = np.mean,
    n_boot: int = 2000,
    alpha: float = 0.05,
    seed: int = 0,
) -> Tuple[float, float]:
    """Percentile bootstrap CI of ``statistic(values)``.

    The RNG is seeded, so the same inputs produce the same interval -- a report
    must be reproducible.  ``values`` are the units of analysis; for closed-loop
    success use one value per *episode* (see :func:`accuracy_ci`).
    """
    arr = np.asarray(values, dtype=np.float64).reshape(-1)
    if arr.size == 0:
        raise ValueError("bootstrap_ci needs at least one value")
    if n_boot < 1:
        raise ValueError(f"n_boot must be >= 1, got {n_boot}")
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, arr.size, size=(int(n_boot), arr.size))
    samples = np.asarray([statistic(arr[i]) for i in idx], dtype=np.float64)
    return _percentile_interval(samples, alpha)


def paired_bootstrap_ci(
    a: Sequence[float],
    b: Sequence[float],
    n_boot: int = 2000,
    alpha: float = 0.05,
    seed: int = 0,
) -> Tuple[float, float]:
    """CI of ``mean(a - b)`` with **per-episode pairing**.

    Pairing is the whole point: both methods are evaluated on the *same* fixed
    episode initial states, so the episode-to-episode difficulty cancels and the
    interval is much tighter than the unpaired one.  ``a`` and ``b`` must have
    equal length and element ``i`` must refer to the same episode for both.
    """
    x = np.asarray(a, dtype=np.float64).reshape(-1)
    y = np.asarray(b, dtype=np.float64).reshape(-1)
    if x.size != y.size:
        raise ValueError(f"paired bootstrap needs equal lengths, got {x.size} and {y.size}")
    if x.size == 0:
        raise ValueError("paired_bootstrap_ci needs at least one pair")
    diff = x - y
    return bootstrap_ci(diff, statistic=np.mean, n_boot=n_boot, alpha=alpha, seed=seed)


def paired_bootstrap_test(
    a: Sequence[float],
    b: Sequence[float],
    n_boot: int = 2000,
    alpha: float = 0.05,
    seed: int = 0,
) -> Dict[str, float]:
    """Paired bootstrap test of ``mean(a - b)``.

    Returns ``delta`` (point estimate), ``ci_lo``/``ci_hi`` (percentile interval)
    and a two-sided bootstrap ``p_value``.  The p-value resolves at
    ``1 / (n_boot + 1)``; it is deliberately *not* smoothed into a parametric
    p-value, so a benchmark with a handful of episodes reports "cannot resolve"
    instead of a spuriously tiny number.
    """
    x = np.asarray(a, dtype=np.float64).reshape(-1)
    y = np.asarray(b, dtype=np.float64).reshape(-1)
    if x.size != y.size:
        raise ValueError(f"paired test needs equal lengths, got {x.size} and {y.size}")
    if x.size == 0:
        raise ValueError("paired_bootstrap_test needs at least one pair")
    diff = x - y
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, diff.size, size=(int(n_boot), diff.size))
    samples = diff[idx].mean(axis=1)
    lo, hi = _percentile_interval(samples, alpha)
    # two-sided bootstrap p-value (add-one smoothing so p is never exactly 0)
    p = 2.0 * min(float(np.mean(samples <= 0.0)), float(np.mean(samples >= 0.0)))
    p = min(1.0, max(1.0 / (int(n_boot) + 1.0), p))
    return {
        "delta": float(diff.mean()),
        "ci_lo": lo,
        "ci_hi": hi,
        "p_value": p,
        "n_pairs": int(diff.size),
        "significant": bool(p < alpha and (lo > 0.0 or hi < 0.0)),
    }


# --------------------------------------------------------------------------------------
# Structured (task / stage) statistics used by the benchmark reports
# --------------------------------------------------------------------------------------
def _stack_task_episodes(per_task_stage: Sequence[np.ndarray]) -> List[np.ndarray]:
    out = []
    for arr in per_task_stage:
        a = np.asarray(arr, dtype=np.float64)
        if a.ndim == 1:
            a = a[None, :]
        if a.ndim != 2:
            raise ValueError(f"per-task stage array must be (stages, episodes), got {a.shape}")
        if a.shape[1] == 0:
            raise ValueError("per-task stage array has zero episodes")
        out.append(a)
    if not out:
        raise ValueError("need at least one task")
    return out


def accuracy_ci(
    per_task_stage: Sequence[np.ndarray],
    n_boot: int = 2000,
    alpha: float = 0.05,
    seed: int = 0,
) -> Tuple[float, float, float]:
    """Accuracy over tasks at their **final** stage, with a stratified CI.

    ``per_task_stage[s]`` is a ``(stages_seen, episodes)`` array of 0/1 successes
    for task ``s`` (stage 0 is the stage at which task ``s`` was learned, so the
    final stage is the last column/row entry).  Episodes are resampled within each
    task and the task means are averaged, which accounts for the (small) task
    structure instead of pretending all episodes are i.i.d. draws of one number.
    """
    tasks = _stack_task_episodes(per_task_stage)
    finals = np.asarray([t[-1].mean() for t in tasks], dtype=np.float64)
    point = float(finals.mean())
    rng = np.random.default_rng(seed)
    samples = np.empty(int(n_boot), dtype=np.float64)
    for b in range(int(n_boot)):
        means = []
        for t in tasks:
            idx = rng.integers(0, t.shape[1], size=t.shape[1])
            means.append(float(t[-1][idx].mean()))
        samples[b] = float(np.mean(means))
    lo, hi = _percentile_interval(samples, alpha)
    return point, lo, hi


def forgetting_ci(
    per_task_stage: Sequence[np.ndarray],
    n_boot: int = 2000,
    alpha: float = 0.05,
    seed: int = 0,
) -> Tuple[float, float, float]:
    """Continual-learning forgetting with a CI.

    Forgetting for task ``s`` follows the standard definition
    ``F_s = max_t acc_s(t) - acc_s(T-1)`` using the stage means; the reported
    number is the mean over tasks.  For the CI the *episodes* are the resampling
    unit: each task's episodes are resampled once and the same resample is used
    for every stage of that task, so the pairing between "best stage" and "final
    stage" is preserved.  Returns ``(point, lo, hi)``.
    """
    tasks = _stack_task_episodes(per_task_stage)

    def statistic(task_arrays: List[np.ndarray]) -> float:
        vals = []
        for arr in task_arrays:
            stage_means = arr.mean(axis=1)
            vals.append(float(stage_means.max() - stage_means[-1]))
        return float(np.mean(vals))

    point = statistic(tasks)
    rng = np.random.default_rng(seed)
    samples = np.empty(int(n_boot), dtype=np.float64)
    for b in range(int(n_boot)):
        resampled = [t[:, rng.integers(0, t.shape[1], size=t.shape[1])] for t in tasks]
        samples[b] = statistic(resampled)
    lo, hi = _percentile_interval(samples, alpha)
    return point, lo, hi


def plasticity_ci(
    per_task_stage: Sequence[np.ndarray],
    n_boot: int = 2000,
    alpha: float = 0.05,
    seed: int = 0,
) -> Tuple[float, float, float]:
    """Plasticity = accuracy on each task at the stage it was just learned.

    This is the diagonal of the accuracy matrix.  Like :func:`accuracy_ci` the CI
    resamples episodes within tasks; returns ``(point, lo, hi)``.
    """
    tasks = _stack_task_episodes(per_task_stage)
    diag = np.asarray([float(t[0].mean()) for t in tasks], dtype=np.float64)
    point = float(diag.mean())
    rng = np.random.default_rng(seed)
    samples = np.empty(int(n_boot), dtype=np.float64)
    for b in range(int(n_boot)):
        means = []
        for t in tasks:
            idx = rng.integers(0, t.shape[1], size=t.shape[1])
            means.append(float(t[0][idx].mean()))
        samples[b] = float(np.mean(means))
    lo, hi = _percentile_interval(samples, alpha)
    return point, lo, hi


# --------------------------------------------------------------------------------------
# Multiple comparisons
# --------------------------------------------------------------------------------------
def holm_adjust(pvalues: Sequence[float]) -> List[float]:
    """Holm--Bonferroni step-down adjusted p-values (same order as input).

    Holm controls the family-wise error rate under arbitrary dependence, which is
    the right guarantee when several methods are each compared against the same
    reference.  Values are clipped to ``[0, 1]`` and remain monotone in the
    adjusted ranking.
    """
    p = np.asarray(pvalues, dtype=np.float64).reshape(-1)
    if p.size == 0:
        return []
    if np.any((p < 0.0) | (p > 1.0)) or not np.all(np.isfinite(p)):
        raise ValueError(f"p-values must be finite and in [0, 1], got {p.tolist()}")
    order = np.argsort(p, kind="mergesort")
    m = p.size
    adjusted = np.empty(m, dtype=np.float64)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (m - rank) * p[i])
        adjusted[i] = min(1.0, running)
    return [float(v) for v in adjusted]


# --------------------------------------------------------------------------------------
# Power / sample size (normal approximation)
# --------------------------------------------------------------------------------------
def required_episodes(
    p0: float,
    p1: float,
    alpha: float = 0.05,
    power: float = 0.8,
) -> int:
    """Episodes **per method** needed to detect ``p1 - p0`` (two-proportion normal approx.).

    ``n = ( z_{1-alpha/2} sqrt(2 pbar (1-pbar)) + z_power sqrt(p0(1-p0)+p1(1-p1)) )^2 / (p1-p0)^2``
    with ``pbar = (p0+p1)/2``.  This is the textbook approximation for equal
    group sizes; it ignores the continuity correction, assumes independent
    episodes, and is optimistic for small ``n`` (where the exact test is more
    conservative).  Use it to plan the *order of magnitude* of the episode
    budget; a report never presents it as a guarantee.
    """
    if not 0.0 <= p0 <= 1.0 or not 0.0 <= p1 <= 1.0:
        raise ValueError(f"p0 and p1 must be in [0, 1], got {p0!r}, {p1!r}")
    delta = abs(float(p1) - float(p0))
    if delta < 1e-12:
        raise ValueError("required_episodes is undefined for p0 == p1 (no effect to detect)")
    if not 0.0 < alpha < 1.0:
        raise ValueError(f"alpha must be in (0, 1), got {alpha!r}")
    if not 0.0 < power < 1.0:
        raise ValueError(f"power must be in (0, 1), got {power!r}")
    z_a = z_value(alpha)
    z_b = float(_NORMAL.inv_cdf(power))
    pbar = 0.5 * (p0 + p1)
    num = (z_a * math.sqrt(2.0 * pbar * (1.0 - pbar)) + z_b * math.sqrt(p0 * (1.0 - p0) + p1 * (1.0 - p1))) ** 2
    return max(1, int(math.ceil(num / (delta * delta))))


def min_detectable_effect(n: int, p: float = 0.5, alpha: float = 0.05) -> float:
    """Smallest absolute difference between two equal-``n`` proportions a CI can resolve.

    Returns ``z_{1-alpha/2} * sqrt(2 p (1-p) / n)``: the separation at which the
    sampling distribution of a difference in success rates stops overlapping with
    zero at level ``alpha`` (one-sided power is *not* included; for 80% power the
    required separation is roughly ``(z_a + z_0.8) / z_a`` times larger -- see
    :func:`required_episodes`).  At the v0.1 budget (12 episodes, p=0.5) this is
    about 0.40 success-rate points, which is why the old ranking was noise.
    """
    n = int(n)
    if n < 1:
        raise ValueError(f"n must be >= 1, got {n}")
    if not 0.0 <= p <= 1.0:
        raise ValueError(f"p must be in [0, 1], got {p!r}")
    return float(z_value(alpha) * math.sqrt(2.0 * p * (1.0 - p) / n))


# --------------------------------------------------------------------------------------
# Protocol
# --------------------------------------------------------------------------------------
@dataclass
class EvalProtocol:
    """Everything a benchmark number depends on, in one validated object.

    Two summaries may only be compared when their protocols agree.  The
    ``rigorous`` flag is the guard against the v0.1 mistake: the rigorous preset
    *refuses* to run with fewer than 10 episodes per task, while a non-rigorous
    (quick / debugging) preset only warns and reports the half-width it can
    actually claim.
    """

    episodes_per_task: int = 24
    seeds: Tuple[int, ...] = (0,)
    horizon: int = 24                 # closed-loop control steps per episode
    success_tolerance: float = 0.08   # sim distance to the goal bin counted as success
    alpha: float = 0.05
    bootstrap: int = 2000             # bootstrap resamples for every CI
    power: float = 0.8                # target power for the episode-budget calculation
    rigorous: bool = True
    gate_min_effect: float = 0.05     # smallest ACC/F effect the report will call real
    name: str = "rigorous"

    def validate(self) -> "EvalProtocol":
        if self.episodes_per_task < 1:
            raise ValueError(f"episodes_per_task must be >= 1, got {self.episodes_per_task}")
        if self.rigorous and self.episodes_per_task < 10:
            raise AssertionError(
                "the rigorous protocol requires episodes_per_task >= 10 "
                f"(got {self.episodes_per_task}); the v0.1 evaluation used 12 episodes with no "
                "CIs -- do not repeat that mistake. Use a non-rigorous protocol for smoke runs."
            )
        if not self.rigorous and self.episodes_per_task < 10:
            warnings.warn(
                f"non-rigorous protocol with {self.episodes_per_task} episodes per task: "
                f"the smallest difference this can resolve is ~"
                f"{min_detectable_effect(self.episodes_per_task):.3f} success-rate points "
                "at p=0.5; results are for pipeline validation only.",
                stacklevel=2,
            )
        if not self.seeds:
            raise ValueError("seeds must contain at least one seed")
        if isinstance(self.seeds, list):
            object.__setattr__(self, "seeds", tuple(int(s) for s in self.seeds))
        if self.horizon < 1:
            raise ValueError(f"horizon must be >= 1, got {self.horizon}")
        if self.success_tolerance <= 0.0:
            raise ValueError(f"success_tolerance must be > 0, got {self.success_tolerance}")
        if not 0.0 < self.alpha < 1.0:
            raise ValueError(f"alpha must be in (0, 1), got {self.alpha}")
        if self.bootstrap < 100:
            raise ValueError(f"bootstrap must be >= 100 resamples, got {self.bootstrap}")
        if not 0.0 < self.power < 1.0:
            raise ValueError(f"power must be in (0, 1), got {self.power}")
        if not 0.0 <= self.gate_min_effect <= 1.0:
            raise ValueError(f"gate_min_effect must be in [0, 1], got {self.gate_min_effect}")
        return self

    # -- derived planning numbers -----------------------------------------------------
    def half_width(self, n_episodes: Optional[int] = None, p: float = 0.5) -> float:
        """Half-width of the 95% CI at ``n_episodes`` (defaults to per-task episodes)."""
        return min_detectable_effect(int(n_episodes or self.episodes_per_task), p=p, alpha=self.alpha)

    def describe(self, n_tasks: Optional[int] = None) -> str:
        """Human-readable protocol card, including the resolution actually claimed."""
        lines = [
            f"protocol '{self.name}': {self.episodes_per_task} episodes/task x "
            f"{len(self.seeds)} seed(s) x {self.horizon} steps, success tol {self.success_tolerance}, "
            f"alpha {self.alpha}, {self.bootstrap} bootstrap resamples",
            f"per-task 95% half-width at p=0.5: +/-{self.half_width():.3f}",
        ]
        if n_tasks:
            lines.append(
                f"overall (pooled {int(n_tasks)} tasks) 95% half-width at p=0.5: "
                f"+/-{self.half_width(int(n_tasks) * int(self.episodes_per_task) * len(self.seeds)):.3f}"
            )
        lines.append(
            f"smallest ACC difference called real: {self.gate_min_effect:.3f} "
            "(Holm-corrected paired bootstrap, CI excluding 0)"
        )
        if not self.rigorous or self.episodes_per_task < 10:
            lines.append(
                "WARNING: non-rigorous / underpowered -- this protocol validates the pipeline, "
                "it does not support a claim about method quality."
            )
        return "\n".join(lines)

    def to_dict(self) -> Dict[str, object]:
        d = asdict(self)
        d["seeds"] = list(self.seeds)
        d["half_width_per_task"] = round(self.half_width(), 4)
        return d

    @classmethod
    def from_dict(cls, raw: Dict[str, object]) -> "EvalProtocol":
        known = {f.name for f in fields(cls)}
        kwargs = {k: v for k, v in (raw or {}).items() if k in known}
        if "seeds" in kwargs:
            kwargs["seeds"] = tuple(int(s) for s in kwargs["seeds"])  # type: ignore[arg-type]
        return cls(**kwargs).validate()

    @classmethod
    def rigorous_preset(cls, episodes_per_task: int = 24) -> "EvalProtocol":
        return cls(episodes_per_task=episodes_per_task, seeds=(0, 1, 2), horizon=24,
                   success_tolerance=0.08, rigorous=True, name="rigorous")

    @classmethod
    def quick_preset(cls, episodes_per_task: int = 4, **kwargs) -> "EvalProtocol":
        return cls(episodes_per_task=episodes_per_task, seeds=(0,), horizon=16,
                   success_tolerance=0.08, bootstrap=500, rigorous=False, name="quick", **kwargs)


def protocol_signature(protocol: EvalProtocol) -> Tuple[object, ...]:
    """Fields that must match for a paired comparison to be legitimate."""
    return (
        int(protocol.episodes_per_task),
        tuple(int(s) for s in protocol.seeds),
        int(protocol.horizon),
        float(protocol.success_tolerance),
    )


# --------------------------------------------------------------------------------------
# Summaries
# --------------------------------------------------------------------------------------
def _round_ci(ci: Tuple[float, float], ndigits: int = 4) -> List[float]:
    return [round(float(ci[0]), ndigits), round(float(ci[1]), ndigits)]


@dataclass
class FamilySummary:
    """Success / forgetting / plasticity for one family, always with a CI."""

    family: str
    n_tasks: int
    n_episodes: int
    accuracy: float
    accuracy_ci: Tuple[float, float]
    forgetting: float
    forgetting_ci: Tuple[float, float]
    plasticity: float
    plasticity_ci: Tuple[float, float]
    composite: float

    def to_dict(self) -> Dict[str, object]:
        d = asdict(self)
        d["accuracy_ci"] = _round_ci(self.accuracy_ci)
        d["forgetting_ci"] = _round_ci(self.forgetting_ci)
        d["plasticity_ci"] = _round_ci(self.plasticity_ci)
        d["accuracy"] = round(float(self.accuracy), 4)
        d["forgetting"] = round(float(self.forgetting), 4)
        d["plasticity"] = round(float(self.plasticity), 4)
        d["composite"] = round(float(self.composite), 4)
        return d

    def to_markdown(self) -> str:
        return (
            f"{self.family} | {self.accuracy:.3f} "
            f"[{self.accuracy_ci[0]:.3f}, {self.accuracy_ci[1]:.3f}] | "
            f"{self.forgetting:.3f} [{self.forgetting_ci[0]:.3f}, {self.forgetting_ci[1]:.3f}]"
        )


@dataclass
class MethodSummary:
    """A method's benchmark result: point estimates, CIs and the episode count.

    ``per_task`` carries one row per evaluated task.  The raw per-episode matrices
    live in ``stage_episodes`` (``task -> (stages_seen, episodes)`` 0/1 array);
    they are kept out of ``to_dict`` (they are the material for paired tests, not
    the report table) and are what :func:`compare` pairs across methods.
    """

    method: str
    suite: str
    protocol: EvalProtocol
    overall_accuracy: float
    overall_accuracy_ci: Tuple[float, float]
    forgetting: float
    forgetting_ci: Tuple[float, float]
    plasticity: float
    plasticity_ci: Tuple[float, float]
    composite: float
    n_tasks: int
    n_episodes: int
    per_family: Dict[str, FamilySummary] = field(default_factory=dict)
    per_task: List[Dict[str, object]] = field(default_factory=list)
    heldout: Optional[FamilySummary] = None
    status: str = "run"              # run | not_run
    reason: str = ""                 # why it was not run, when status == "not_run"
    elapsed_s: float = 0.0
    stage_episodes: Dict[str, np.ndarray] = field(default_factory=dict, repr=False)
    final_episodes: Dict[str, np.ndarray] = field(default_factory=dict, repr=False)

    # -- serialisation ----------------------------------------------------------------
    def to_dict(self) -> Dict[str, object]:
        return {
            "method": self.method,
            "suite": self.suite,
            "status": self.status,
            "reason": self.reason,
            "protocol": self.protocol.to_dict(),
            "overall_accuracy": round(float(self.overall_accuracy), 4),
            "overall_accuracy_ci": _round_ci(self.overall_accuracy_ci),
            "forgetting": round(float(self.forgetting), 4),
            "forgetting_ci": _round_ci(self.forgetting_ci),
            "plasticity": round(float(self.plasticity), 4),
            "plasticity_ci": _round_ci(self.plasticity_ci),
            "composite": round(float(self.composite), 4),
            "n_tasks": int(self.n_tasks),
            "n_episodes": int(self.n_episodes),
            "heldout": self.heldout.to_dict() if self.heldout else None,
            "per_family": {k: v.to_dict() for k, v in self.per_family.items()},
            "per_task": self.per_task,
            "elapsed_s": round(float(self.elapsed_s), 2),
        }

    def to_markdown(self) -> str:
        """One markdown table row, always with episodes and CIs."""
        if self.status != "run":
            return f"| {self.method} | not run | -- | -- | -- | -- | {self.reason} |"
        return (
            f"| {self.method} | {self.overall_accuracy:.3f} "
            f"[{self.overall_accuracy_ci[0]:.3f}, {self.overall_accuracy_ci[1]:.3f}] | "
            f"{self.forgetting:.3f} [{self.forgetting_ci[0]:.3f}, {self.forgetting_ci[1]:.3f}] | "
            f"{self.plasticity:.3f} [{self.plasticity_ci[0]:.3f}, {self.plasticity_ci[1]:.3f}] | "
            f"{self.composite:.3f} | {self.n_tasks} tasks / {self.n_episodes} eps | "
            f"{self.elapsed_s:.1f}s |"
        )


# --------------------------------------------------------------------------------------
# Method comparison
# --------------------------------------------------------------------------------------
@dataclass
class ComparisonRow:
    """One paired method-vs-reference comparison for one metric.

    ``significant`` is the *only* field a reader should use to decide whether the
    difference is real at this protocol; when it is false the row is explicitly
    labelled inconclusive instead of being ranked.
    """

    method: str
    reference: str
    metric: str            # accuracy | forgetting
    delta: Optional[float]
    ci_lo: Optional[float]
    ci_hi: Optional[float]
    p_value: Optional[float]
    p_adjusted: Optional[float]
    significant: bool
    n_pairs: int
    alpha: float
    status: str = "ok"     # ok | not_run | inconclusive
    note: str = ""

    def to_dict(self) -> Dict[str, object]:
        return {
            "method": self.method,
            "reference": self.reference,
            "metric": self.metric,
            "delta": None if self.delta is None else round(float(self.delta), 4),
            "ci_lo": None if self.ci_lo is None else round(float(self.ci_lo), 4),
            "ci_hi": None if self.ci_hi is None else round(float(self.ci_hi), 4),
            "p_value": None if self.p_value is None else round(float(self.p_value), 4),
            "p_adjusted": None if self.p_adjusted is None else round(float(self.p_adjusted), 4),
            "significant": bool(self.significant),
            "n_pairs": int(self.n_pairs),
            "alpha": float(self.alpha),
            "status": self.status,
            "note": self.note,
        }

    def to_markdown(self) -> str:
        if self.status == "not_run":
            return f"| {self.method} | {self.metric} | not run | -- | -- | -- | {self.note} |"
        verdict = "**significant**" if self.significant else "inconclusive"
        delta = "n/a" if self.delta is None else f"{self.delta:+.3f}"
        ci = "n/a" if self.ci_lo is None else f"[{self.ci_lo:+.3f}, {self.ci_hi:+.3f}]"
        p = "n/a" if self.p_adjusted is None else f"{self.p_adjusted:.4f}"
        return (
            f"| {self.method} vs {self.reference} | {self.metric} | {delta} | {ci} | "
            f"{p} | {verdict} | {self.n_pairs} pairs |"
        )


def compare(
    summaries: Sequence[MethodSummary],
    reference: MethodSummary | str,
    alpha: Optional[float] = None,
    metrics: Sequence[str] = ("accuracy", "forgetting"),
    seed: int = 0,
) -> List[ComparisonRow]:
    """Paired comparison of every method against ``reference``, Holm-corrected.

    * All summaries must share the same protocol signature (or a ``ValueError``
      is raised): a paired difference between an 8-episode and a 50-episode run is
      not a comparison.
    * ``accuracy`` is paired at the **episode** level (same task, same episode
      seed), ``forgetting`` at the **task** level (there are only a handful of
      tasks, and that is stated in the row note).
    * Any method with ``status == "not_run"`` produces an explicit ``not_run`` row
      instead of a fabricated number.
    * Differences whose Holm-corrected bootstrap p-value is not below ``alpha`` or
      whose CI contains zero are marked ``significant=False`` with
      ``status="inconclusive"``.  The harness never ranks noise.
    """
    if isinstance(reference, str):
        matches = [s for s in summaries if s.method == reference]
        if not matches:
            raise KeyError(f"reference method {reference!r} not in summaries")
        ref = matches[0]
    else:
        ref = reference
    alpha = float(alpha if alpha is not None else ref.protocol.alpha)
    ref_sig = protocol_signature(ref.protocol)
    for s in summaries:
        if s.status == "run" and protocol_signature(s.protocol) != ref_sig:
            raise ValueError(
                f"refusing to compare {s.method!r} with {ref.method!r}: different protocols "
                f"{protocol_signature(s.protocol)} != {ref_sig}. Never compare methods run under "
                "different protocols; re-run them under one EvalProtocol."
            )

    rows: List[ComparisonRow] = []
    for metric in metrics:
        raw_p: List[float] = []
        draft: List[ComparisonRow] = []
        for s in summaries:
            if s is ref:
                continue
            if s.status != "run":
                draft.append(
                    ComparisonRow(
                        method=s.method, reference=ref.method, metric=metric, delta=None,
                        ci_lo=None, ci_hi=None, p_value=None, p_adjusted=None,
                        significant=False, n_pairs=0, alpha=alpha, status="not_run",
                        note=s.reason or "not run in this environment",
                    )
                )
                continue
            if metric == "accuracy":
                a = np.concatenate([np.asarray(v, dtype=np.float64).reshape(-1) for v in s.final_episodes.values()]) \
                    if s.final_episodes else np.asarray([], dtype=np.float64)
                b = np.concatenate([np.asarray(v, dtype=np.float64).reshape(-1) for v in ref.final_episodes.values()]) \
                    if ref.final_episodes else np.asarray([], dtype=np.float64)
                if a.size == 0 or a.size != b.size:
                    draft.append(
                        ComparisonRow(
                            method=s.method, reference=ref.method, metric=metric, delta=None,
                            ci_lo=None, ci_hi=None, p_value=None, p_adjusted=None,
                            significant=False, n_pairs=0, alpha=alpha, status="inconclusive",
                            note="no per-episode data available for a paired test",
                        )
                    )
                    continue
                test = paired_bootstrap_test(a, b, n_boot=s.protocol.bootstrap, alpha=alpha, seed=seed)
                draft.append(
                    ComparisonRow(
                        method=s.method, reference=ref.method, metric=metric,
                        delta=test["delta"], ci_lo=test["ci_lo"], ci_hi=test["ci_hi"],
                        p_value=test["p_value"], p_adjusted=None,
                        significant=False, n_pairs=int(test["n_pairs"]), alpha=alpha,
                        note="paired over episodes (same task, same episode seed)",
                    )
                )
            elif metric == "forgetting":
                # per-task forgetting point estimates; paired over tasks
                a_map = {row["task"]: float(row["forgetting"]) for row in s.per_task}
                b_map = {row["task"]: float(row["forgetting"]) for row in ref.per_task}
                keys = [k for k in a_map if k in b_map]
                if len(keys) < 2:
                    draft.append(
                        ComparisonRow(
                            method=s.method, reference=ref.method, metric=metric, delta=None,
                            ci_lo=None, ci_hi=None, p_value=None, p_adjusted=None,
                            significant=False, n_pairs=len(keys), alpha=alpha,
                            status="inconclusive", note="fewer than 2 paired tasks",
                        )
                    )
                    continue
                a = np.asarray([a_map[k] for k in keys], dtype=np.float64)
                b = np.asarray([b_map[k] for k in keys], dtype=np.float64)
                test = paired_bootstrap_test(a, b, n_boot=s.protocol.bootstrap, alpha=alpha, seed=seed)
                draft.append(
                    ComparisonRow(
                        method=s.method, reference=ref.method, metric=metric,
                        delta=test["delta"], ci_lo=test["ci_lo"], ci_hi=test["ci_hi"],
                        p_value=test["p_value"], p_adjusted=None,
                        significant=False, n_pairs=int(test["n_pairs"]), alpha=alpha,
                        note=f"paired over {len(keys)} tasks (forgetting is a task-level statistic)",
                    )
                )
            else:
                raise ValueError(f"unknown metric {metric!r}; choose from accuracy, forgetting")
            raw_p.append(float(draft[-1].p_value))

        adjusted = holm_adjust(raw_p) if raw_p else []
        it = iter(adjusted)
        for row in draft:
            if row.status == "not_run" or row.p_value is None:
                continue
            row.p_adjusted = next(it)
            row.significant = bool(
                row.p_adjusted < alpha
                and row.ci_lo is not None
                and row.ci_hi is not None
                and (row.ci_lo > 0.0 or row.ci_hi < 0.0)
            )
            row.status = "ok" if row.significant else "inconclusive"
            if not row.significant:
                row.note += " -- not resolved at this protocol; do not rank."
            else:
                row.note += " -- Holm-corrected paired bootstrap."
        rows.extend(draft)
    return rows
