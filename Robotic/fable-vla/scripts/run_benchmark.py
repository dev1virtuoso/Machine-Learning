#!/usr/bin/env python
"""Full benchmark: method sweep + forgetting-budget sweep + theory validation + report.

    python scripts/run_benchmark.py --config configs/quickstart.yaml --out results/benchmark

Artifacts land under ``--out``:

    results/benchmark/main__fable/            per-run artifacts (config, results, trace, ...)
    results/benchmark/main__fixed_lora_16/
    ...
    results/benchmark/sweep.json              one row per run
    results/benchmark/REPORT.md               aggregated markdown table + figures
    results/benchmark/theory/                 calibration of Theorems 1 and 2
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fable.analysis.report import build_report  # noqa: E402
from fable.analysis.theory_check import run_theory_validation  # noqa: E402
from fable.baselines.registry import DEFAULT_SWEEP, build_baseline_config  # noqa: E402
from fable.config import ExperimentConfig  # noqa: E402
from fable.continual.pretrain import load_or_pretrain  # noqa: E402
from fable.continual.stream import run_stream  # noqa: E402
from fable.utils import get_logger, resolve_device, save_json, set_seed  # noqa: E402

BUDGETS = [1.0, 2.0, 3.0, 5.0, 10.0, 20.0, 40.0]


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/quickstart.yaml")
    parser.add_argument("--out", default="results/benchmark")
    parser.add_argument("--methods", default=",".join(DEFAULT_SWEEP))
    parser.add_argument("--budgets", default=",".join(str(b) for b in BUDGETS))
    parser.add_argument("--skip-budget", action="store_true")
    parser.add_argument("--skip-theory", action="store_true")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default=None)
    args = parser.parse_args()

    logger = get_logger("fable.benchmark")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    base = ExperimentConfig.load(args.config)
    base.seed = args.seed
    if args.device:
        base.train.device = args.device
    base.output_dir = str(out)
    base.validate()
    device = resolve_device(base.train.device)
    set_seed(base.seed)

    t0 = time.time()
    model = load_or_pretrain(base, device, logger=logger)
    base.model.pretrained = str(out / "checkpoints" / "pretrained.pt")
    del model
    logger.info("backbone ready in %.1fs -> %s", time.time() - t0, base.model.pretrained)

    rows = []
    methods = [m.strip() for m in args.methods.split(",") if m.strip()]
    for method in methods:
        cfg = build_baseline_config(method, base)
        cfg.name = f"{base.name}__{method}"
        t = time.time()
        stream = run_stream(cfg, device=device, logger=logger)
        rows.append(
            {
                "method": method,
                "budget_frac": cfg.scheduler.budget_frac,
                **stream.metrics,
                "run_dir": str(stream.run_dir),
                "wall_s": round(time.time() - t, 1),
            }
        )
        logger.info(
            "[%s] ACC=%.3f F=%.3f composite=%.3f rank=%d peak=%.1fMiB",
            method,
            stream.metrics["avg_accuracy"],
            stream.metrics["avg_forgetting"],
            stream.metrics["composite"],
            stream.metrics["final_rank_cap"],
            stream.metrics["peak_memory_mb"],
        )

    if not args.skip_budget:
        for budget in [float(b) for b in args.budgets.split(",") if b.strip()]:
            cfg = build_baseline_config("fable", base)
            cfg.scheduler.budget_frac = budget
            cfg.name = f"{base.name}__budget{budget:g}"
            t = time.time()
            stream = run_stream(cfg, device=device, logger=logger)
            rows.append(
                {
                    "method": f"fable@budget{budget:g}",
                    "budget_frac": budget,
                    **stream.metrics,
                    "run_dir": str(stream.run_dir),
                    "wall_s": round(time.time() - t, 1),
                }
            )
            logger.info(
                "[budget %.0f] ACC=%.3f F=%.3f composite=%.3f",
                budget,
                stream.metrics["avg_accuracy"],
                stream.metrics["avg_forgetting"],
                stream.metrics["composite"],
            )

    save_json(rows, out / "sweep.json")
    if not args.skip_theory:
        run_theory_validation(base, device=device, out_dir=out / "theory", logger=logger)

    report = build_report(
        [Path(r["run_dir"]) for r in rows],
        out_dir=out / "figures",
        make_figures=True,
        theory_path=out / "theory" / "theory.json",
    )
    (out / "REPORT.md").write_text(report["markdown"], encoding="utf-8")
    print(json.dumps({"rows": len(rows), "hypervolume": report["hypervolume"]}, indent=2))
    logger.info("benchmark complete in %.1fs", time.time() - t0)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
