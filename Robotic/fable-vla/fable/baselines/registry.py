"""Baseline registry.

Every method in the paper (and every ablation) is the *same* runner with a different
configuration.  That is a deliberate design choice: the comparison cannot drift
because of implementation differences -- the only thing that changes between
"fixed-rank LoRA", "EWC" and "FABLE" is which gate/regulariser is switched on.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List

from ..config import ExperimentConfig

__all__ = ["BaselineSpec", "BASELINES", "build_baseline_config", "describe_baselines"]


@dataclass(frozen=True)
class BaselineSpec:
    name: str
    overrides: List[str]
    family: str
    description: str


BASELINES: Dict[str, BaselineSpec] = {
    # ------------------------------------------------------------------ FABLE family
    "fable": BaselineSpec(
        name="fable",
        overrides=[],
        family="fable",
        description="Full FABLE: forgetting gate + rank throttling + anchoring.",
    ),
    "fable_no_anchor": BaselineSpec(
        name="fable_no_anchor",
        overrides=["scheduler.anchor.enabled=false"],
        family="fable",
        description="Ablation: gate + rank throttling, no subspace anchoring.",
    ),
    "fable_no_rank": BaselineSpec(
        name="fable_no_rank",
        overrides=["scheduler.allow_rank_reduction=false"],
        family="fable",
        description="Ablation: gate only (accept/skip), never throttle the rank.",
    ),
    "fable_no_gate": BaselineSpec(
        name="fable_no_gate",
        overrides=["scheduler.enabled=false"],
        family="fable",
        description="Ablation: no admission control, no anchoring (= naive adaptation).",
    ),
    "fable_bound_mode": BaselineSpec(
        name="fable_bound_mode",
        overrides=["scheduler.budget_frac=1.0"],
        family="fable",
        description="FABLE with a tighter forgetting budget.",
    ),
    # ------------------------------------------------------------------ fixed-rank LoRA
    "fixed_lora_16": BaselineSpec(
        name="fixed_lora_16",
        overrides=["scheduler.enabled=false", "model.lora_rank=16"],
        family="lora",
        description="Fixed-rank LoRA, r=16, no gate, no regulariser.",
    ),
    "fixed_lora_8": BaselineSpec(
        name="fixed_lora_8",
        overrides=["scheduler.enabled=false", "model.lora_rank=8"],
        family="lora",
        description="Fixed-rank LoRA, r=8.",
    ),
    "fixed_lora_4": BaselineSpec(
        name="fixed_lora_4",
        overrides=["scheduler.enabled=false", "model.lora_rank=4"],
        family="lora",
        description="Fixed-rank LoRA, r=4.",
    ),
    "fixed_lora_2": BaselineSpec(
        name="fixed_lora_2",
        overrides=["scheduler.enabled=false", "model.lora_rank=2"],
        family="lora",
        description="Fixed-rank LoRA, r=2 (stability end of the sweep).",
    ),
    # ------------------------------------------------------------------ regularised
    "ewc": BaselineSpec(
        name="ewc",
        overrides=["scheduler.enabled=false", "train.regularizer=ewc", "model.lora_rank=16"],
        family="regularised",
        description="Online EWC on the adapter parameters (diagonal Fisher quadratic penalty).",
    ),
    "ewc_strong": BaselineSpec(
        name="ewc_strong",
        overrides=[
            "scheduler.enabled=false",
            "train.regularizer=ewc",
            "train.ewc_lambda=500.0",
            "model.lora_rank=16",
        ],
        family="regularised",
        description="Online EWC with a 10x stronger penalty (stability end).",
    ),
}

#: Methods run by ``fable sweep`` when no explicit list is given.
DEFAULT_SWEEP: List[str] = [
    "fixed_lora_16",
    "fixed_lora_8",
    "fixed_lora_4",
    "ewc",
    "fable_no_gate",
    "fable_no_rank",
    "fable_no_anchor",
    "fable",
]


def build_baseline_config(name: str, base: ExperimentConfig) -> ExperimentConfig:
    """Clone ``base`` and apply the baseline's overrides."""
    if name not in BASELINES:
        raise KeyError(f"unknown baseline {name!r}; choose from {sorted(BASELINES)}")
    cfg = base.clone()
    cfg.apply_overrides(BASELINES[name].overrides)
    cfg.baseline = name
    cfg.name = f"{base.name}__{name}" if base.name else name
    return cfg.validate()


def describe_baselines() -> List[Dict[str, str]]:
    return [
        {"name": b.name, "family": b.family, "description": b.description}
        for b in BASELINES.values()
    ]
