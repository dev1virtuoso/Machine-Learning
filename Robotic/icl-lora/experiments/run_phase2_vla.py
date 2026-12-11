#!/usr/bin/env python
"""Phase 2: closed-form LoRA initialisation for a small VLA — end-to-end study.

Runs the full pipeline with one command::

    PYTHONPATH=src .venv/bin/python experiments/run_phase2_vla.py --out results/vla

    # fast smoke setting (~2 minutes):
    PYTHONPATH=src .venv/bin/python experiments/run_phase2_vla.py --out results/vla_quick --quick

Artifacts (see ``docs/vla.md``):
    results/vla/dataset.npz
    results/vla/vla_model.pt
    results/vla/pretrain.json
    results/vla/adapt.csv
    results/vla/adapt_curves.json
    results/vla/summary.json
    results/vla/fig_loss_curves.png
    results/vla/fig_sample_efficiency.png
    results/vla/fig_steps_to_threshold.png
    results/vla/fig_ade.png

The script is CPU-only and deterministic: every random draw is seeded, the
thread count is fixed in the config, and float32 is used throughout.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

# Make ``src`` importable when the package has not been installed
# (``pip install -e .`` is optional for this experiment).
ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Phase-2 VLA LoRA-initialisation study (CPU, deterministic)",
    )
    parser.add_argument("--config", default=str(ROOT / "configs" / "vla_tiny.yaml"))
    parser.add_argument("--out", default=str(ROOT / "results" / "vla"))
    parser.add_argument("--quick", action="store_true", help="fast smoke setting (~2 min)")
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args(argv)

    from icl_lora.vla.study import run_study

    summary = run_study(
        args.config,
        args.out,
        quick=args.quick,
        verbose=not args.quiet,
    )
    verification = summary["verification"]
    print(
        f"\nDone. artifacts in {args.out}\n"
        f"  wall clock : {verification['compute']['wall_clock_s']:.1f}s\n"
        f"  model      : {verification['model']['params']['total']:,} params\n"
        f"  runs       : {verification['adaptation']['n_runs']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
