"""Empirical validation of the theory behind FABLE.

Three claims are checked, and the numbers are written to ``theory.json`` so they can
be quoted in the README and re-checked by CI:

1. **Theorem 1 (exact identity).**  For every previously seen task, the ledger's
   predicted change in the task loss must match the change measured on held-out
   data.  We report both the closed-form value on the training features (which must
   match to floating-point precision) and the held-out value (which differs only by
   finite-sample noise).
2. **Theorem 2 (rank / subspace bound).**  For a real update ``D`` and a real task
   covariance, ``sigma_max(D)^2 * sum_{i<=min(k,r)} lambda_i`` must upper-bound the
   interference, and must be monotone in the truncation rank ``r``.
3. **Sketch tightness.**  Truncating the covariance sketch to ``k`` eigenpairs keeps
   the bound valid and the gap shrinks as ``k`` grows.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List

import numpy as np

from ..config import ExperimentConfig
from ..theory.linear_regression import (
    quadratic_forgetting,
    rank_bound,
    rank_bound_geometry,
    sketch_upper_bound,
    truncate_rank,
)
from ..theory.subspace import CovarianceSketch
from ..utils import get_logger, resolve_device, save_json, set_seed

__all__ = ["run_theory_validation"]


def _rank_curve(D: np.ndarray, sigma: CovarianceSketch) -> List[Dict[str, float]]:
    """Bound vs reality for the best rank-r approximation of a real update."""
    out = []
    for r in range(1, min(D.shape[0], 17)):
        D_r = truncate_rank(D, r)
        out.append(
            {
                "rank": r,
                "bound": float(rank_bound(D, sigma, r)),
                "geometry_bound": float(rank_bound_geometry(D, sigma, r)),
                "actual": float(quadratic_forgetting(D_r, sigma)),
            }
        )
    return out


def _sketch_tightness(D: np.ndarray, sigma_full: CovarianceSketch) -> List[Dict[str, float]]:
    exact = quadratic_forgetting(D, sigma_full)
    dim = sigma_full.dim
    out = []
    for k in [2, 4, 8, 16, 32, 64, dim]:
        if k > dim:
            continue
        sketch = CovarianceSketch(
            U=sigma_full.U[:, :k],
            lam=sigma_full.lam[:k],
            trace=sigma_full.trace,
            n=sigma_full.n,
        )
        out.append({"k": int(k), "exact": float(exact), "bound": float(sketch_upper_bound(D, sketch))})
    return out


def run_theory_validation(
    cfg: ExperimentConfig,
    device=None,
    out_dir: str | Path = "results/theory",
    logger=None,
) -> Dict[str, object]:
    from ..continual.stream import run_stream

    logger = logger or get_logger("fable.theory")
    device = device or resolve_device(cfg.train.device)
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    set_seed(cfg.seed)

    # A short stream is enough: the identity is algebraic, not statistical.
    short = cfg.clone()
    short.name = "theory_stream"
    short.data.n_tasks = min(3, cfg.data.n_tasks)
    short.data.train_per_task = max(128, cfg.data.train_per_task // 2)
    short.data.val_per_task = max(64, cfg.data.val_per_task // 2)
    short.train.epochs = max(3, cfg.train.epochs // 3)
    short.eval.episodes = min(8, cfg.eval.episodes)
    short.eval.max_steps = min(16, cfg.eval.max_steps)
    short.scheduler.budget_frac = max(short.scheduler.budget_frac, 5.0)
    short.validate()

    logger.info("running a %d-task calibration stream", short.data.n_tasks)
    stream = run_stream(short, device=device, logger=logger, save=False)

    identity = stream.theory_check
    ledger = stream.ledger
    weights_final = stream.weights_final

    # rank bound + sketch tightness on a real (task, update) pair
    rank_curve: List[Dict[str, float]] = []
    sketch_curve: List[Dict[str, float]] = []
    if ledger is not None and weights_final and 0 in ledger.records:
        rec = ledger.records[0]
        layer = next(iter(rec.layers))
        moments = rec.layers[layer]
        D = weights_final[layer] - rec.weights_ref[layer]
        rank_curve = _rank_curve(D, moments.sigma)
        sketch_curve = _sketch_tightness(D, moments.sigma)

    theory = {
        "identity": identity,
        "rank_bound": rank_curve,
        "sketch_tightness": sketch_curve,
        "budget": [
            {"task": t, "budget": float(rec.budget), "ref_loss": float(rec.ref_loss)}
            for t, rec in (ledger.records.items() if ledger is not None else [])
        ],
    }
    save_json(theory, out_path / "theory.json")

    # figure
    try:
        from .plots import plot_theory

        plot_theory(theory, out_path / "fig_theory.png")
    except Exception as exc:  # pragma: no cover - plotting is best effort
        logger.warning("could not render the theory figure: %s", exc)

    summary = {
        "n_tasks_streamed": int(short.data.n_tasks),
        "identity_points": len(identity),
        "max_abs_identity_error": float(
            max((abs(c["predicted_delta_loss"] - c["measured_delta_loss"]) for c in identity), default=0.0)
        ),
        "mean_abs_identity_error": float(
            np.mean([abs(c["predicted_delta_loss"] - c["measured_delta_loss"]) for c in identity])
        )
        if identity
        else 0.0,
        "rank_bound_is_upper_bound": bool(
            all(rc["bound"] + 1e-9 >= rc["actual"] for rc in rank_curve)
        )
        if rank_curve
        else None,
        "geometry_bound_is_upper_bound": bool(
            all(rc["geometry_bound"] + 1e-9 >= rc["actual"] for rc in rank_curve)
        )
        if rank_curve
        else None,
        "rank_bound_monotone": bool(
            all(
                rank_curve[i]["bound"] <= rank_curve[i + 1]["bound"] + 1e-12
                for i in range(len(rank_curve) - 1)
            )
        )
        if rank_curve
        else None,
        "sketch_bound_valid": bool(
            all(sc["bound"] + 1e-9 >= sc["exact"] for sc in sketch_curve)
        )
        if sketch_curve
        else None,
        "artifacts": str(out_path),
    }
    save_json(summary, out_path / "summary.json")
    logger.info("theory validation: %s", json.dumps(summary))
    return {"summary": summary, "theory": theory}
