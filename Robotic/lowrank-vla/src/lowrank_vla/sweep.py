"""The diagnostic-driven ``(r_p, r_l)`` frontier.

Every cell uses the *same* frozen trunk, the same target demonstrations, the
same optimiser budget and the same evaluation seeds; only the two ranks change.
That is what makes the resulting frontier interpretable as a function of
``(r_p, r_l)`` rather than of the training recipe.

Cells are selected from the ``rho`` diagnostic (``sweep.cells``) instead of
blindly filling a 9-cell grid: if ``rho`` is large, spend the budget on large
``r_l`` cells that test the irreducible LoRA floor; if ``rho`` is small, spend
it on medium ``r_p`` + small ``r_l`` cells that test parameter efficiency.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

from .config import Config
from .data import ensure_dir, load_json
from .train import run_adapt

__all__ = ["run_sweep", "load_sweep_csv", "planned_cells"]

_FIELDS = [
    "rp", "rl", "seed", "success", "reach", "dist_mean", "dist_median", "grip_rate",
    "zero_shot_success", "zero_shot_reach", "val_rmse", "params_trainable",
    "params_projection", "params_head_lora", "params_block_lora", "elapsed_s",
    "scope", "use_target_pose", "limit_hits", "collision_rate",
]


def planned_cells(cfg: Config, cells: list[list[int]] | None = None) -> list[tuple[int, int]]:
    """Resolve the cell list, falling back to the full ``rp x rl`` grid."""
    if cells:
        return [(int(a), int(b)) for a, b in cells]
    if cfg.sweep.cells:
        return [(int(a), int(b)) for a, b in cfg.sweep.cells]
    return [(int(rp), int(rl)) for rp in cfg.sweep.rp for rl in cfg.sweep.rl]


def run_sweep(
    cfg: Config,
    ckpt: str | Path,
    out_dir: str | Path,
    cells: list[list[int]] | None = None,
    rp_list: list[int] | None = None,
    rl_list: list[int] | None = None,
    scope: str | None = None,
    epochs: int | None = None,
    eval_episodes: int | None = None,
    seeds: list[int] | None = None,
    resume: bool = True,
    verbose: bool = True,
) -> list[dict]:
    out = ensure_dir(out_dir)
    if rp_list is not None or rl_list is not None:
        rp_list = list(cfg.sweep.rp if rp_list is None else rp_list)
        rl_list = list(cfg.sweep.rl if rl_list is None else rl_list)
        pairs = [(int(rp), int(rl)) for rp in rp_list for rl in rl_list]
    else:
        pairs = planned_cells(cfg, cells)
    scope = scope or cfg.sweep.scope
    epochs = cfg.sweep.epochs if epochs is None else epochs
    eval_episodes = cfg.sweep.eval_episodes if eval_episodes is None else eval_episodes
    seeds = list(cfg.sweep.seeds if seeds is None else seeds) or [0]

    rows: list[dict] = []
    for rp, rl in pairs:
        for seed in seeds:
            cell = out / f"rp{rp}_rl{rl}"
            if len(seeds) > 1:
                cell = cell / f"seed{seed}"
            metrics_file = cell / "metrics.json"
            if resume and metrics_file.exists():
                res = load_json(metrics_file)
                if verbose:
                    print(
                        f"[sweep] reuse rp={rp} rl={rl} seed={seed} "
                        f"success={res['best'].get('success', float('nan')):.3f}"
                    )
            else:
                if verbose:
                    print(f"[sweep] run   rp={rp} rl={rl} seed={seed} scope={scope}", flush=True)
                old_seed = cfg.seed
                cfg.seed = old_seed + 1000 * int(seed)
                try:
                    res = run_adapt(
                        cfg,
                        ckpt,
                        rp=rp,
                        rl=rl,
                        out_dir=cell,
                        scope=scope,
                        epochs=epochs,
                        eval_episodes=eval_episodes,
                        tag=f"rp{rp}_rl{rl}_s{seed}",
                        verbose=verbose,
                    )
                finally:
                    cfg.seed = old_seed
            best = res.get("best", {})
            zs = res.get("zero_shot", {})
            rows.append(
                {
                    "rp": int(rp),
                    "rl": int(rl),
                    "seed": int(seed),
                    "success": float(best.get("success", float("nan"))),
                    "reach": float(best.get("reach", float("nan"))),
                    "dist_mean": float(best.get("dist_mean", float("nan"))),
                    "dist_median": float(best.get("dist_median", float("nan"))),
                    "grip_rate": float(best.get("grip_rate", float("nan"))),
                    "zero_shot_success": float(zs.get("success", float("nan"))),
                    "zero_shot_reach": float(zs.get("reach", float("nan"))),
                    "val_rmse": float(res.get("val_rmse", float("nan"))),
                    "params_trainable": int(res.get("params_trainable", 0)),
                    "params_projection": int(res.get("params_projection", 0)),
                    "params_head_lora": int(res.get("params_head_lora", 0)),
                    "params_block_lora": int(res.get("params_block_lora", 0)),
                    "elapsed_s": float(res.get("elapsed_s", 0.0)),
                    "scope": scope,
                    "use_target_pose": bool(res.get("use_target_pose", True)),
                    "limit_hits": float(best.get("limit_hits", float("nan"))),
                    "collision_rate": float(best.get("collision_rate", float("nan"))),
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
    with open(path, encoding="utf-8") as f:
        return list(csv.DictReader(f))
