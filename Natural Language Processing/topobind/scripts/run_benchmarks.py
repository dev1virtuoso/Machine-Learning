#!/usr/bin/env python
"""Run the TopoBind benchmark suite.

Examples
--------
    python scripts/run_benchmarks.py --quick            # laptop / CI
    python scripts/run_benchmarks.py --full             # paper-style run
    python scripts/run_benchmarks.py --full --no-neural  # exact engine only
    python scripts/run_benchmarks.py --million            # 10^6-distractor headline
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from topobind.bench import BenchConfig, run_benchmark


def build_config(args: argparse.Namespace) -> BenchConfig:
    """Translate CLI flags into a :class:`BenchConfig`."""
    if args.million:
        cfg = BenchConfig()
        cfg.distractors = (0, 1024, 32768, 1_000_000)
        cfg.n_eval = 8
        cfg.min_eval = 3
        cfg.statement_budget = 4_000_000
        cfg.systems = ("topobind", "bounded_window")
        cfg.noise_levels = ()
    elif args.quick:
        cfg = BenchConfig.quick()
    else:
        cfg = BenchConfig()
        cfg.distractors = (0, 8, 64, 512, 4096, 32768)
        cfg.n_eval = 120
        cfg.train_size = 2000
        cfg.epochs = 18
        cfg.d_model = 96
        cfg.max_len = 1024
        cfg.noise_levels = (0.0, 0.02, 0.05, 0.1, 0.2, 0.35)
        cfg.noise_distractors = 64
        cfg.seeds = (0,)
    if args.no_neural:
        cfg.systems = tuple(s for s in cfg.systems if s not in ("transformer", "lstm"))
    if args.systems:
        cfg.systems = tuple(args.systems.split(","))
    if args.seed is not None:
        cfg.eval_seed = args.seed
        cfg.seeds = (args.seed,)
    return cfg


def main(argv: list[str] | None = None) -> int:
    """Entry point."""
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--quick", action="store_true", help="small, fast configuration")
    mode.add_argument("--full", action="store_true", help="full configuration")
    mode.add_argument("--million", action="store_true", help="10^6-distractor extrapolation run")
    parser.add_argument("--no-neural", action="store_true", help="skip neural baselines")
    parser.add_argument("--systems", type=str, default="", help="comma-separated system list")
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--out", type=str, default="", help="output stem (results directory)")
    parser.add_argument("--json", action="store_true", help="print raw JSON instead of Markdown")
    args = parser.parse_args(argv)

    cfg = build_config(args)
    print(f"[topobind] running benchmark: systems={cfg.systems} distractors={cfg.distractors}")
    report = run_benchmark(cfg, log=lambda m: print(f"  - {m}"))
    stem = args.out or ("bench_million" if args.million else "bench_quick" if args.quick else "bench")
    paths = report.save(stem=stem)
    for name, path in paths.items():
        print(f"[topobind] wrote {name}: {path}")
    if args.json:
        print(json.dumps(report.to_json(), indent=2))
    else:
        print()
        print(report.to_markdown())
    if report.failures:
        print("[topobind] skipped cells:")
        for key, reason in report.failures.items():
            print(f"  - {key}: {reason}")
    return 0


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
    raise SystemExit(main())
