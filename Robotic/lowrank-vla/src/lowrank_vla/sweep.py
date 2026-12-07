"""The ``(r_p, r_l)`` grid sweep and its tabular results.

Every cell uses the *same* frozen trunk, the same target demonstrations, the
same optimiser budget and the same evaluation seeds; only the two ranks change.
That is what makes the resulting frontier interpretable as a function of
``(r_p, r_l)`` rather than of the training recipe.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

from .config import Config
from .data import ensure_dir, load_json
from .train import run_adapt

__all__ = ["run_sweep", "load_sweep_csv"]

_FIELDS = [
    "rp",
    "rl",
    "success",
    "reach",
    "dist_mean",
    "dist_median",
    "grip_rate",
    "zero_shot_success",
    "zero_shot_reach",
    "val_rmse",
    "params_trainable",
    "params_projection",
    "params_head_lora",
    "params_block_lora",
    "elapsed_s",
    "scope",
]


def run_sweep(
    cfg: Config,
    ckpt: str | Path,
    out_dir: str | Path,
    rp_list: list[int] | None = None,
    rl_list: list[int] | None = None,
    scope: str | None = None,
    epochs: int | None = None,
    eval_episodes: int | None = None,
    resume: bool = True,
    verbose: bool = True,
) -> list[dict]:
    out = ensure_dir(out_dir)
    rp_list = list(cfg.sweep.rp if rp_list is None else rp_list)
    rl_list = list(cfg.sweep.rl if rl_list is None else rl_list)
    scope = scope or cfg.sweep.scope
    epochs = cfg.sweep.epochs if epochs is None else epochs
    eval_episodes = cfg.data.eval_episodes if eval_episodes is None else eval_episodes

    rows: list[dict] = []
    for rp in rp_list:
        for rl in rl_list:
            cell = out / f"rp{rp}_rl{rl}"
            metrics_file = cell / "metrics.json"
            if resume and metrics_file.exists():
                res = load_json(metrics_file)
                if verbose:
                    print(f"[sweep] reuse rp={rp} rl={rl} success={res['best'].get('success', float('nan')):.3f}")
            else:
                if verbose:
                    print(f"[sweep] run   rp={rp} rl={rl} scope={scope}", flush=True)
                res = run_adapt(
                    cfg,
                    ckpt,
                    rp=rp,
                    rl=rl,
                    out_dir=cell,
                    scope=scope,
                    epochs=epochs,
                    eval_episodes=eval_episodes,
                    tag=f"rp{rp}_rl{rl}",
                    verbose=verbose,
                )
            best = res.get("best", {})
            rows.append(
                {
                    "rp": int(rp),
                    "rl": int(rl),
                    "success": float(best.get("success", float("nan"))),
                    "reach": float(best.get("reach", float("nan"))),
                    "dist_mean": float(best.get("dist_mean", float("nan"))),
                    "dist_median": float(best.get("dist_median", float("nan"))),
                    "grip_rate": float(best.get("grip_rate", float("nan"))),
                    "zero_shot_success": float(res.get("zero_shot", {}).get("success", float("nan"))),
                    "zero_shot_reach": float(res.get("zero_shot", {}).get("reach", float("nan"))),
                    "val_rmse": float(res.get("val_rmse", float("nan"))),
                    "params_trainable": int(res.get("params_trainable", 0)),
                    "params_projection": int(res.get("params_projection", 0)),
                    "params_head_lora": int(res.get("params_head_lora", 0)),
                    "params_block_lora": int(res.get("params_block_lora", 0)),
                    "elapsed_s": float(res.get("elapsed_s", 0.0)),
                    "scope": scope,
                }
            )
            with open(out / "sweep.csv", "w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=_FIELDS)
                writer.writeheader()
                writer.writerows(rows)
            with open(out / "sweep.json", "w", encoding="utf-8") as f:
                json.dump(rows, f, indent=2)
    return rows


def load_sweep_csv(path: str | Path) -> list[dict]:
    with open(path, "r", encoding="utf-8") as f:
        return list(csv.DictReader(f))
