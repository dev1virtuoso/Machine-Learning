"""Theory of low-rank action-space linearization and LoRA rank budgets."""

from .allocation import error_surface, minimal_rl, optimal_allocation, predicted_floor
from .bounds import (
    approx_error,
    canonical_operator,
    estimate_ideal_map,
    irreducible_part,
    lora_floor,
    predicted_risk,
    rank_lower_bound,
    spectrum_report,
)

__all__ = [
    "approx_error",
    "canonical_operator",
    "estimate_ideal_map",
    "irreducible_part",
    "lora_floor",
    "predicted_risk",
    "rank_lower_bound",
    "spectrum_report",
    "error_surface",
    "minimal_rl",
    "optimal_allocation",
    "predicted_floor",
]
