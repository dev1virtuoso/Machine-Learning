"""Rank-allocation solver: from a measured spectrum to a predicted frontier.

The theorems give an *approximation* error that decreases with both ranks and a
*generalisation* term that grows with the number of trainable parameters.  Given
the estimated spectra, this module predicts

* the full ``(r_p, r_l) -> error`` surface,
* the minimal LoRA rank ``r_l*(r_p)`` needed to reach a tolerance, and
* the parameter-optimal allocation for a fixed dataset size.

The prediction is *semi-empirical*: the functional form is the theorem's, while
the spectra ``sigma(N)`` and ``sigma(M (I-Q))`` are measured on the target
demonstrations.  ``docs/THEORY.md`` is explicit about this distinction.
"""

from __future__ import annotations

import numpy as np

from .bounds import approx_error, canonical_operator, lora_floor, projection_fit

__all__ = [
    "error_surface",
    "minimal_rl",
    "parameter_cost",
    "optimal_allocation",
    "predicted_floor",
]


def error_surface(M: np.ndarray, Wc: np.ndarray, rp_grid, rl_grid) -> np.ndarray:
    """Matrix ``E[i, j] = approx_error(rp_i, rl_j)``."""
    return np.array(
        [[approx_error(M, Wc, int(rp), int(rl)) for rl in rl_grid] for rp in rp_grid],
        dtype=np.float64,
    )


def predicted_floor(M: np.ndarray, Wc: np.ndarray, rl_grid) -> np.ndarray:
    """``r_p -> inf`` limit of the error for each LoRA rank."""
    return np.array([lora_floor(M, Wc, int(rl)) for rl in rl_grid], dtype=np.float64)


def minimal_rl(error_row: np.ndarray, rl_grid, tol: float) -> int | None:
    """Smallest ``r_l`` whose predicted error is below ``tol`` (``None`` if not met)."""
    for rl, err in zip(rl_grid, error_row):
        if float(err) <= tol:
            return int(rl)
    return None


def parameter_cost(rp: int, rl: int, m: int, n: int, d: int, lora_layers: int = 1) -> int:
    """Trainable parameter count of the adapter (dominant terms)."""
    projection = int(rp) * (m + n)
    lora = int(rl) * (d + n) * max(lora_layers, 1)
    return projection + lora


def optimal_allocation(
    M: np.ndarray,
    Wc: np.ndarray,
    rp_grid,
    rl_grid,
    n_samples: int,
    lora_layers: int = 1,
    gen_scale: float = 0.05,
    delta: float = 0.05,
) -> dict:
    """Pick the ``(r_p, r_l)`` minimizing approximation + a parameter penalty.

    The penalty is the Rademacher scale ``gen_scale * sqrt(params / n)``, which
    is the rank-dependent part of Theorem 3 up to constants.  It is a *model* of
    the estimation cost, not a calibrated prediction; the report always shows
    the measured frontier next to it.
    """
    m = int(Wc.shape[0])
    n = int(M.shape[0])
    d = int(M.shape[1])
    rows = []
    for rp in rp_grid:
        for rl in rl_grid:
            err = approx_error(M, Wc, int(rp), int(rl))
            params = parameter_cost(int(rp), int(rl), m, n, d, lora_layers)
            penalty = gen_scale * np.sqrt(params / max(n_samples, 1))
            rows.append(
                {
                    "rp": int(rp),
                    "rl": int(rl),
                    "approx": float(err),
                    "params": int(params),
                    "risk": float(err + penalty),
                }
            )
    best = min(rows, key=lambda r: r["risk"])
    return {"best": best, "grid": rows}


def rank_budget_collapse(
    M: np.ndarray, Wc: np.ndarray, rp_grid, rl_grid
) -> dict[int, list[float]]:
    """Group ``approximation error`` by the *sum* ``r_p + r_l`` (Theorem 1).

    If the rank budget is the only quantity that matters, all cells with the
    same sum should collapse onto a single value.  The spread within a group is
    exactly the part of the error that the canonical bottleneck explains.
    """
    groups: dict[int, list[float]] = {}
    for rp in rp_grid:
        for rl in rl_grid:
            groups.setdefault(int(rp) + int(rl), []).append(
                float(approx_error(M, Wc, int(rp), int(rl)))
            )
    return groups
