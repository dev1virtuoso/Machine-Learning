"""Does the gate pay for itself?  An evidence-driven mode decision.

The honest objection to per-step admission control on a large VLA is:

    "A 3B-parameter backbone has so much representational redundancy that plain
     sequential LoRA fine-tuning is already stable.  Why pay for a certificate?"

That objection may well be right in a given deployment, and it cannot be settled by
argument — it has to be measured *on the deployment's own task sequence*.  This
module implements the measurement and the decision rule, so a deployment starts in
``mode: auto`` and *earns* its gating complexity (or drops it) on evidence.

The procedure
-------------
1. Run the task stream twice on a small episode budget: once with
   ``adaptation.mode = "plain"`` (sequential LoRA, no gate) and once with
   ``"gated"`` (FABLE).
2. Compare the *composite* score ``ACC * (1 - F)`` and the forgetting ``F``.
3. Recommend:
   * ``plain`` when the gate does not buy a composite improvement larger than
     ``auto_min_improvement`` **and** plain already keeps forgetting below
     ``auto_max_forgetting`` — i.e. the "free stability" hypothesis holds here;
   * ``gated`` when the gated run wins by that margin, or when plain forgetting is
     too high;
   * ``inconclusive`` when the episode budget cannot resolve the difference, in
     which case we say so and report the number of episodes needed.

The decision is a *policy* decision, not a claim about VLA training in general.  The
report records the measured effect size, the confidence interval, and the episode
budget, so a reader can check the reasoning without trusting the verdict.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Mapping, Optional, Sequence

import numpy as np

from ..config import AdaptationConfig
from ...utils import get_logger

__all__ = [
    "MethodOutcome",
    "GateNecessityVerdict",
    "decide_gate_mode",
    "wilson",
    "required_episodes",
]


# --------------------------------------------------------------------------------------
# Statistics (kept local so this module does not depend on the benchmark package)
# --------------------------------------------------------------------------------------
def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """Wilson score interval for a binomial proportion."""
    if n <= 0:
        return (0.0, 1.0)
    p = k / n
    denom = 1.0 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(max(p * (1 - p) / n + z * z / (4 * n * n), 0.0)) / denom
    return (max(0.0, centre - half), min(1.0, centre + half))


def required_episodes(p0: float, p1: float, alpha: float = 0.05, power: float = 0.8) -> int:
    """Two-proportion sample size (normal approximation, two-sided)."""
    p0 = min(max(p0, 1e-3), 1 - 1e-3)
    p1 = min(max(p1, 1e-3), 1 - 1e-3)
    if abs(p1 - p0) < 1e-6:
        return 10**9
    z_a = 1.959963984540054 if abs(alpha - 0.05) < 1e-9 else _z(1 - alpha / 2)
    z_b = _z(power)
    p_bar = 0.5 * (p0 + p1)
    num = (z_a * math.sqrt(2 * p_bar * (1 - p_bar)) + z_b * math.sqrt(p0 * (1 - p0) + p1 * (1 - p1))) ** 2
    return int(math.ceil(num / (p1 - p0) ** 2))


def _z(p: float) -> float:
    """Inverse normal CDF (Acklam's rational approximation; |error| < 1.2e-9)."""
    p = min(max(p, 1e-9), 1 - 1e-9)
    a = [-3.969683028665376e01, 2.209460984245205e02, -2.759285104469687e02,
         1.383577518672690e02, -3.066479806614716e01, 2.506628277459239e00]
    b = [-5.447609879822406e01, 1.615858368580409e02, -1.556989798598866e02,
         6.680131188771972e01, -1.328068155288572e01]
    c = [-7.784894002430293e-03, -3.223964580411365e-01, -2.400758277161838e00,
         -2.549732539343734e00, 4.374664141464968e00, 2.938163982698783e00]
    d = [7.784695709041462e-03, 3.224671290700398e-01, 2.445134137142996e00, 3.754408661907416e00]
    plow, phigh = 0.02425, 1 - 0.02425
    if p < plow:
        q = math.sqrt(-2 * math.log(p))
        return (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / (
            (((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1
        )
    if p > phigh:
        q = math.sqrt(-2 * math.log(1 - p))
        return -(((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / (
            (((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1
        )
    q = p - 0.5
    r = q * q
    return (((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5]) * q / (
        ((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r + 1
    )


# --------------------------------------------------------------------------------------
# Outcomes and verdict
# --------------------------------------------------------------------------------------
@dataclass
class MethodOutcome:
    """One method's measured result on the deployment task stream."""

    name: str
    acc: float                      # success averaged over all tasks, final model
    forgetting: float               # average forgetting
    learn_acc: float                # average success right after each task
    episodes: int
    composite: Optional[float] = None
    per_task_acc: Sequence[float] = field(default_factory=list)
    wall_s: float = 0.0

    def __post_init__(self) -> None:
        if self.composite is None:
            self.composite = float(self.acc * (1.0 - self.forgetting))
        self.acc = float(self.acc)
        self.forgetting = float(self.forgetting)
        self.learn_acc = float(self.learn_acc)
        self.episodes = int(self.episodes)
        self.composite = float(self.composite)

    def ci(self, z: float = 1.96) -> tuple[float, float]:
        k = int(round(self.acc * max(self.episodes, 1)))
        return wilson(k, max(self.episodes, 1), z=z)

    def to_dict(self) -> Dict[str, Any]:
        lo, hi = self.ci()
        return {
            "name": self.name,
            "acc": round(self.acc, 4),
            "acc_ci95": [round(lo, 4), round(hi, 4)],
            "forgetting": round(self.forgetting, 4),
            "learn_acc": round(self.learn_acc, 4),
            "composite": round(float(self.composite), 4),
            "episodes": self.episodes,
            "per_task_acc": [round(float(v), 4) for v in self.per_task_acc],
            "wall_s": round(float(self.wall_s), 2),
        }


@dataclass
class GateNecessityVerdict:
    """The recommendation, its evidence, and what would change it."""

    recommend: str                      # "plain" | "gated" | "inconclusive"
    confidence: str                     # "high" | "medium" | "low"
    rationale: str
    plain: Optional[MethodOutcome] = None
    gated: Optional[MethodOutcome] = None
    effect_composite: float = 0.0       # gated.composite - plain.composite
    effect_forgetting: float = 0.0      # plain.forgetting - gated.forgetting
    min_improvement: float = 0.05
    max_plain_forgetting: float = 0.10
    episodes_needed: int = 0
    notes: Sequence[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "recommend": self.recommend,
            "confidence": self.confidence,
            "rationale": self.rationale,
            "effect_composite": round(float(self.effect_composite), 4),
            "effect_forgetting": round(float(self.effect_forgetting), 4),
            "min_improvement": float(self.min_improvement),
            "max_plain_forgetting": float(self.max_plain_forgetting),
            "episodes_needed": int(self.episodes_needed),
            "plain": self.plain.to_dict() if self.plain else None,
            "gated": self.gated.to_dict() if self.gated else None,
            "notes": list(self.notes),
        }

    def to_markdown(self) -> str:
        lines = [
            "# Gate-necessity verdict",
            "",
            f"**Recommendation: `adaptation.mode = {self.recommend}`** "
            f"(confidence: {self.confidence}).",
            "",
            self.rationale,
            "",
            "| quantity | plain sequential LoRA | gated FABLE |",
            "|---|---|---|",
        ]
        p, g = self.plain, self.gated
        if p and g:
            lines += [
                f"| ACC (95% CI) | {p.acc:.3f} ({p.ci()[0]:.3f}–{p.ci()[1]:.3f}) | "
                f"{g.acc:.3f} ({g.ci()[0]:.3f}–{g.ci()[1]:.3f}) |",
                f"| forgetting | {p.forgetting:.3f} | {g.forgetting:.3f} |",
                f"| composite | {p.composite:.3f} | {g.composite:.3f} |",
                f"| episodes/task | {p.episodes} | {g.episodes} |",
            ]
        lines += [
            "",
            f"Effect on composite: **{self.effect_composite:+.3f}** "
            f"(decision threshold {self.min_improvement:+.3f}).",
            f"Plain-LoRA forgetting {p.forgetting:.3f} vs allowed {self.max_plain_forgetting:.3f}."
            if p else "",
            f"Episodes per task needed to resolve this effect: {self.episodes_needed}.",
            "",
        ]
        if self.notes:
            lines += ["Notes:", ""] + [f"- {n}" for n in self.notes] + [""]
        return "\n".join(lines)


# --------------------------------------------------------------------------------------
# Decision
# --------------------------------------------------------------------------------------
def decide_gate_mode(
    plain: Optional[MethodOutcome],
    gated: Optional[MethodOutcome],
    cfg: Optional[AdaptationConfig] = None,
    *,
    min_improvement: Optional[float] = None,
    max_plain_forgetting: Optional[float] = None,
) -> GateNecessityVerdict:
    """Turn two measured outcomes into a deployment recommendation."""
    cfg = cfg or AdaptationConfig()
    min_imp = float(cfg.auto_min_improvement if min_improvement is None else min_improvement)
    max_forget = float(cfg.auto_max_forgetting if max_plain_forgetting is None else max_plain_forgetting)
    notes: list[str] = []

    if plain is None or gated is None:
        return GateNecessityVerdict(
            recommend="inconclusive",
            confidence="low",
            rationale="One of the two probes has not produced a result yet; keep the safe default "
            "(`gated`) and finish the probe before changing the deployment mode.",
            plain=plain,
            gated=gated,
            min_improvement=min_imp,
            max_plain_forgetting=max_forget,
            notes=["run both probes on the same task order and episode budget"],
        )

    effect_c = float(gated.composite - plain.composite)
    effect_f = float(plain.forgetting - gated.forgetting)
    n = max(plain.episodes, gated.episodes, 1)

    # How many episodes per method would be needed to resolve the observed effect?
    p0 = min(max(plain.acc, 1e-3), 1 - 1e-3)
    p1 = min(max(gated.acc, 1e-3), 1 - 1e-3)
    needed = required_episodes(p0, p1)

    # Both CIs overlapping the other's point estimate means the probe cannot resolve it.
    plo, phi = plain.ci()
    glo, ghi = gated.ci()
    overlapping = not (phi < glo or ghi < plo)

    if effect_c > min_imp and effect_f > 0:
        verdict = "gated"
        conf = "high" if (effect_c > 2 * min_imp and not overlapping) else "medium"
        rationale = (
            f"Gated adaptation improves the composite score by {effect_c:+.3f} while reducing forgetting "
            f"by {effect_f:+.3f}; the gate earns its complexity on this task stream."
        )
    elif effect_c <= min_imp and plain.forgetting <= max_forget:
        if overlapping and effect_c > -min_imp:
            verdict = "inconclusive"
            conf = "low"
            rationale = (
                f"Plain sequential LoRA is statistically indistinguishable from gated FABLE at {n} episodes "
                f"per task (composite difference {effect_c:+.3f}, overlapping confidence intervals) and its "
                f"forgetting ({plain.forgetting:.3f}) is already inside the {max_forget:.2f} allowance. "
                f"Resolve it with ~{needed} episodes per task, or deploy `plain` and keep the certificate "
                f"probe running offline."
            )
            notes.append("the 'free stability' hypothesis is supported but not proven at this budget")
        else:
            verdict = "plain"
            conf = "high" if effect_c < -min_imp else "medium"
            rationale = (
                f"The gate does not pay for itself here: composite difference {effect_c:+.3f} "
                f"(threshold {min_imp:+.3f}) and plain forgetting {plain.forgetting:.3f} is within the "
                f"{max_forget:.2f} allowance. Recommend `adaptation.mode: plain` and drop the online "
                f"certificate to offline auditing."
            )
    else:
        verdict = "inconclusive"
        conf = "low"
        rationale = (
            f"Mixed evidence (composite {effect_c:+.3f}, forgetting difference {effect_f:+.3f}, plain "
            f"forgetting {plain.forgetting:.3f}). Keep the safe default (`gated`) until ~{needed} episodes "
            f"per task are available."
        )
    return GateNecessityVerdict(
        recommend=verdict,
        confidence=conf,
        rationale=rationale,
        plain=plain,
        gated=gated,
        effect_composite=effect_c,
        effect_forgetting=effect_f,
        min_improvement=min_imp,
        max_plain_forgetting=max_forget,
        episodes_needed=int(min(needed, 10**6)),
        notes=notes,
    )


# --------------------------------------------------------------------------------------
# Probe runner (uses the research stream, so it works without hardware)
# --------------------------------------------------------------------------------------
def run_gate_necessity_probe(
    *,
    experiment_config=None,
    seeds: Sequence[int] = (0, 1),
    methods: Sequence[str] = ("fable_no_gate", "fable"),
    logger=None,
) -> GateNecessityVerdict:
    """Run the two probe streams on the research simulator and decide.

    This is the *simulator* probe: it is fast and hypothesis-generating.  The
    deployment-grade answer comes from ``fable verify --mode auto`` measured on the
    robot's own task order; this function exists so the question can be asked on a
    laptop in minutes, and so CI can check that the decision logic is exercised.
    """
    logger = logger or get_logger("fable.mode")
    try:
        from ...baselines.registry import build_baseline_config
        from ...continual.stream import run_stream
        from ...config import ExperimentConfig
    except Exception as exc:  # pragma: no cover - import environment issue
        raise RuntimeError(f"gate-necessity probe needs the research stream: {exc}") from exc

    base = experiment_config or ExperimentConfig()
    outcomes: Dict[str, MethodOutcome] = {}
    for method in methods:
        accs: list[float] = []
        forgettings: list[float] = []
        learns: list[float] = []
        episodes = 0
        for seed in seeds:
            cfg = build_baseline_config(method, base.clone())
            cfg.seed = int(seed)
            cfg.apply_overrides(["train.epochs=2", "data.train_per_task=96", "data.val_per_task=32", "eval.episodes=4"])
            result = run_stream(cfg)
            accs.append(float(result.metrics["acc"]))
            forgettings.append(float(result.metrics["forgetting"]))
            learns.append(float(result.metrics["learn_acc"]))
            episodes += int(cfg.eval.episodes) * int(cfg.data.n_tasks)
            logger.info("%s seed=%d acc=%.3f F=%.3f", method, seed, accs[-1], forgettings[-1])
        name = "plain" if "no_gate" in method or "seq" in method else "gated"
        outcomes[name] = MethodOutcome(
            name=name,
            acc=float(np.mean(accs)),
            forgetting=float(np.mean(forgettings)),
            learn_acc=float(np.mean(learns)),
            episodes=max(episodes // max(len(seeds), 1) // max(int(base.data.n_tasks), 1), 1),
        )
    return decide_gate_mode(outcomes.get("plain"), outcomes.get("gated"))
