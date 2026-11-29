"""Reproduce the whole study end to end.

    python scripts/run_pipeline.py [--skip-collect] [--epochs N] [--quick]

Steps: sim-check -> collect -> train (5 variants) -> ablations -> eval -> report.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from pdl_openarm.config import EnvConfig, load_config
from pdl_openarm.pdl.train import train_variant

DATA = ROOT / "artifacts/data/tier1"
RUNS = ROOT / "artifacts/runs"
RESULTS = ROOT / "artifacts/results"


def run_sim_check(cfg) -> None:
    from pdl_openarm.sim.env import PHASE_ID, PressEnv

    env = PressEnv(cfg.env, render=False)
    rows = []
    for force in (4.0, 8.0, 16.0, 31.0, 45.0):
        for off in [(0.0, 0.0), (0.008, -0.006)]:
            env.reset(off, 0.0)
            ep = env.run_episode(force, record_frames=False)
            hold = ep.log["force_n"][ep.log["phase"] == PHASE_ID["hold"]]
            steady = hold[int(0.4 * len(hold)):]
            rows.append({
                "force_sp": force, "pad_offset": list(off),
                "hold_mean": float(steady.mean()), "hold_std": float(steady.std()),
                "rel_err": float(abs(steady.mean() - force) / force),
                "peak": float(abs(ep.log["force_n"]).max()),
                "sea_force": float(ep.log["sea_force"][-1]),
                "compression_mm": float(ep.log["compression"].max() * 1000),
                "valid": bool(ep.valid), "notes": ep.notes,
            })
    out = ROOT / "artifacts/sim/sim_check.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({
        "rows": rows,
        "max_rel_err": max(r["rel_err"] for r in rows),
        "mean_rel_err": float(sum(r["rel_err"] for r in rows) / len(rows)),
        "all_valid": all(r["valid"] for r in rows),
    }, indent=2), encoding="utf-8")
    print("[pipeline] sim-check done")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-collect", action="store_true")
    ap.add_argument("--skip-sim", action="store_true")
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--quick", action="store_true", help="4 epochs, no ablations")
    args = ap.parse_args()

    cfg = load_config(ROOT / "configs/default.yaml")
    if args.quick:
        cfg = cfg.__class__(**{**cfg.__dict__,
                               "train": cfg.train.__class__(**{**cfg.train.__dict__, "epochs": 4})})
    if args.epochs:
        cfg = cfg.__class__(**{**cfg.__dict__,
                               "train": cfg.train.__class__(**{**cfg.train.__dict__, "epochs": args.epochs})})

    if not args.skip_sim:
        run_sim_check(cfg)
    if not args.skip_collect and not (DATA / "manifest.json").exists():
        from pdl_openarm.data.collect import collect_dataset
        collect_dataset(cfg.data, env_cfg=cfg.env, out_dir=str(DATA))

    base = RUNS / "task_only"
    train_variant(cfg, str(DATA), "task_only", out_dir=str(RUNS), tag="task_only")
    train_variant(cfg, str(DATA), "pdl_full", out_dir=str(RUNS), tag="pdl_full")
    train_variant(cfg, str(DATA), "pdl_posthoc", out_dir=str(RUNS), tag="pdl_posthoc",
                  init_from=str(base / "checkpoint.pt"))
    train_variant(cfg, str(DATA), "oracle", out_dir=str(RUNS), tag="oracle")
    train_variant(cfg, str(DATA), "force_inject", out_dir=str(RUNS), tag="force_inject")

    if not args.quick:
        # ablations: loss weight, purity weight, rank-only supervision, two dimensions
        import dataclasses
        for beta in (0.03, 0.3, 1.0):
            c = dataclasses.replace(cfg, pdl=dataclasses.replace(cfg.pdl, beta=beta))
            train_variant(c, str(DATA), "pdl_full", out_dir=str(RUNS), tag=f"pdl_beta_{beta:g}")
        for lam in (0.1, 10.0):
            c = dataclasses.replace(cfg, pdl=dataclasses.replace(cfg.pdl, lam=lam))
            train_variant(c, str(DATA), "pdl_full", out_dir=str(RUNS), tag=f"pdl_lam_{lam:g}")
        c = dataclasses.replace(cfg, pdl=dataclasses.replace(cfg.pdl, loss_kind="rank"))
        train_variant(c, str(DATA), "pdl_full", out_dir=str(RUNS), tag="pdl_full_rank")
        c = dataclasses.replace(cfg, pdl=dataclasses.replace(cfg.pdl, n_dimensions=2))
        train_variant(c, str(DATA), "pdl_full", out_dir=str(RUNS), tag="pdl_dim2")

    from pdl_openarm.eval.runner import evaluate_many
    checkpoints = [str(p) for p in sorted(RUNS.glob("*/checkpoint.pt"))]
    evaluate_many(checkpoints, str(DATA), cfg, str(RESULTS))

    from pdl_openarm.eval.report import build_report
    build_report(RESULTS, ROOT / "docs/RESULTS.md", ROOT / "artifacts/figures")
    print("[pipeline] done")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
