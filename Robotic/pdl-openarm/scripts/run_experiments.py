"""Train every variant (plus ablations) and evaluate them.

Runs sequentially so that a single machine reproduces the whole study:

    python scripts/run_experiments.py [--quick] [--skip-ablations]
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from pdl_openarm.config import load_config
from pdl_openarm.pdl.train import train_variant

DATA = ROOT / "artifacts/data/tier1"
RUNS = ROOT / "artifacts/runs"
RESULTS = ROOT / "artifacts/results"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--skip-ablations", action="store_true")
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--batch-size", type=int, default=None)
    args = ap.parse_args()

    cfg = load_config(ROOT / "configs/default.yaml")
    train_kwargs = {}
    if args.quick:
        train_kwargs["epochs"] = 4
    if args.epochs:
        train_kwargs["epochs"] = args.epochs
    if args.batch_size:
        train_kwargs["batch_size"] = args.batch_size
    cfg = dataclasses.replace(cfg, train=dataclasses.replace(cfg.train, **train_kwargs))
    RUNS.mkdir(parents=True, exist_ok=True)

    runs = [
        ("task_only", {}),
        ("pdl_full", {}),
        ("pdl_posthoc", {"init_from": str(RUNS / "task_only/checkpoint.pt")}),
        ("oracle", {}),
        ("force_inject", {}),
    ]
    if not args.skip_ablations and not args.quick:
        runs += [
            ("pdl_beta_0.03", {"pdl": {"beta": 0.03}}),
            ("pdl_beta_0.3", {"pdl": {"beta": 0.3}}),
            ("pdl_beta_1.0", {"pdl": {"beta": 1.0}}),
            ("pdl_lam_0.1", {"pdl": {"lam": 0.1}}),
            ("pdl_lam_10", {"pdl": {"lam": 10.0}}),
            ("pdl_full_rank", {"pdl": {"loss_kind": "rank"}}),
            ("pdl_dim2", {"pdl": {"n_dimensions": 2}}),
        ]

    summary = {}
    for tag, overrides in runs:
        c = cfg
        for section, values in overrides.items():
            if section == "init_from":
                continue
            c = dataclasses.replace(c, **{section: dataclasses.replace(getattr(c, section), **values)})
        variant = "pdl_full" if tag.startswith("pdl_beta") or tag.startswith("pdl_lam") or tag.startswith("pdl_dim") else tag
        if tag in ("pdl_full_rank",):
            variant = "pdl_full"
        metrics = train_variant(
            c, str(DATA), variant, out_dir=str(RUNS), tag=tag,
            init_from=overrides.get("init_from"),
        )
        summary[tag] = {k: v for k, v in metrics.items() if k != "history"}
        print(f"[experiments] {tag}: val R2 {metrics['best_val_r2']:.3f} "
              f"({metrics['train_seconds']:.0f}s)", flush=True)

    (RUNS / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    from pdl_openarm.eval.runner import evaluate_many
    checkpoints = [str(p) for p in sorted(RUNS.glob("*/checkpoint.pt"))]
    evaluate_many(checkpoints, str(DATA), cfg, str(RESULTS))

    from pdl_openarm.eval.report import build_report
    build_report(RESULTS, ROOT / "docs/RESULTS.md", ROOT / "artifacts/figures")
    print("[experiments] done")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
