"""FABLE command line interface.

    fable pretrain  --config configs/quickstart.yaml
    fable run       --config configs/quickstart.yaml [--set train.epochs=4]
    fable sweep     --config configs/quickstart.yaml --methods fable,ewc,fixed_lora_8
    fable report    --runs results/quickstart__* --out docs/figures
    fable validate-theory --config configs/quickstart.yaml
    fable smoke     # 60-second end-to-end sanity run (CI)

Every command is a thin wrapper around the library so that anything shown in the
docs can also be reproduced from Python.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Optional, Sequence

from .baselines.registry import BASELINES, DEFAULT_SWEEP, build_baseline_config, describe_baselines
from .config import ExperimentConfig
from .utils import get_logger, save_json


def _add_common(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--config", type=str, default=None, help="YAML experiment config")
    parser.add_argument(
        "--set",
        dest="overrides",
        nargs="*",
        default=[],
        help="dotted config overrides, e.g. train.epochs=4 data.train_per_task=128",
    )
    parser.add_argument("--output-dir", type=str, default=None, help="override output_dir")
    parser.add_argument("--seed", type=int, default=None, help="override seed")
    parser.add_argument("--device", type=str, default=None, help="auto|cuda|mps|cpu")
    parser.add_argument("--quiet", action="store_true", help="less logging")


def _load(args: argparse.Namespace) -> ExperimentConfig:
    if args.config:
        cfg = ExperimentConfig.load(args.config)
    else:
        cfg = ExperimentConfig()
    if args.output_dir:
        cfg.output_dir = args.output_dir
    if args.seed is not None:
        cfg.seed = args.seed
    if args.device:
        cfg.train.device = args.device
    cfg.apply_overrides(args.overrides or [])
    return cfg.validate()


# --------------------------------------------------------------------------------------
# Commands
# --------------------------------------------------------------------------------------
def cmd_pretrain(args: argparse.Namespace) -> int:
    import torch

    from .continual.pretrain import pretrain, save_checkpoint
    from .utils import resolve_device

    cfg = _load(args)
    logger = get_logger("fable.pretrain", level=40 if args.quiet else 20)
    device = resolve_device(cfg.train.device)
    logger.info("pretraining on %s", device)
    model = pretrain(cfg, device, logger=logger)
    path = Path(cfg.output_dir) / "checkpoints" / "pretrained.pt"
    save_checkpoint(model, cfg, path)
    logger.info("checkpoint written to %s", path)
    return 0


def cmd_run(args: argparse.Namespace) -> int:
    from .continual.stream import run_stream
    from .utils import resolve_device

    cfg = _load(args)
    logger = get_logger("fable", level=40 if args.quiet else 20)
    stream = run_stream(cfg, device=resolve_device(cfg.train.device), logger=logger)
    print(json.dumps(stream.metrics, indent=2))
    print(f"\nartifacts: {stream.run_dir}")
    return 0


def cmd_sweep(args: argparse.Namespace) -> int:
    import torch

    from .continual.pretrain import load_or_pretrain
    from .continual.stream import run_stream
    from .utils import resolve_device

    cfg = _load(args)
    logger = get_logger("fable.sweep", level=40 if args.quiet else 20)
    device = resolve_device(cfg.train.device)
    methods = [m.strip() for m in (args.methods or ",".join(DEFAULT_SWEEP)).split(",") if m.strip()]
    unknown = [m for m in methods if m not in BASELINES]
    if unknown:
        raise SystemExit(f"unknown methods: {unknown}; known: {sorted(BASELINES)}")

    # pretrain once, reuse the checkpoint for every method
    load_or_pretrain(cfg, device, logger=logger)
    rows = []
    for method in methods:
        run_cfg = build_baseline_config(method, cfg)
        run_cfg.name = f"{cfg.baseline if args.name_from_base else ''}{cfg.name}_{method}".strip("_")
        # keep the run directory deterministic and independent of the base name
        run_cfg.name = f"{cfg.name}__{method}"
        stream = run_stream(run_cfg, device=device, logger=logger)
        rows.append({"method": method, **stream.metrics, "run_dir": str(stream.run_dir)})
        logger.info("[%s] ACC=%.3f F=%.3f composite=%.3f", method, stream.metrics["avg_accuracy"],
                    stream.metrics["avg_forgetting"], stream.metrics["composite"])
    out = Path(cfg.output_dir) / f"{cfg.name}__sweep.json"
    save_json(rows, out)
    logger.info("sweep summary: %s", out)
    return 0


def cmd_report(args: argparse.Namespace) -> int:
    from .analysis.report import build_report

    runs = [Path(p) for p in args.runs]
    missing = [str(p) for p in runs if not p.exists()]
    if missing:
        raise SystemExit(f"missing run directories: {missing}")
    report = build_report(runs, out_dir=args.out, make_figures=not args.no_figures)
    print(report["markdown"])
    return 0


def cmd_validate_theory(args: argparse.Namespace) -> int:
    from .analysis.theory_check import run_theory_validation
    from .utils import resolve_device

    cfg = _load(args)
    logger = get_logger("fable.theory", level=40 if args.quiet else 20)
    result = run_theory_validation(
        cfg,
        device=resolve_device(cfg.train.device),
        out_dir=args.out or str(Path(cfg.output_dir) / "theory"),
        logger=logger,
    )
    print(json.dumps(result["summary"], indent=2))
    return 0


def cmd_smoke(args: argparse.Namespace) -> int:
    """Tiny end-to-end run used by CI: 2 tasks, 1 epoch, no long pretraining."""
    from .continual.pretrain import load_or_pretrain
    from .continual.stream import run_stream
    from .utils import resolve_device

    cfg = ExperimentConfig()
    cfg.name = "smoke"
    cfg.output_dir = args.out or "results"
    cfg.data.n_tasks = 2
    cfg.data.train_per_task = 48
    cfg.data.val_per_task = 32
    cfg.data.batch_size = 16
    cfg.train.epochs = 1
    cfg.train.pretrain_epochs = 1
    cfg.train.pretrain_samples = 48
    cfg.eval.episodes = 2
    cfg.eval.max_steps = 6
    cfg.scheduler.rank_controller.window = 5
    cfg.scheduler.rank_controller.cooldown = 5
    cfg.model.lora_rank = 4
    cfg.scheduler.rank_controller.max_rank = 4
    cfg.scheduler.rank_ladder = [4, 2, 1]
    cfg.apply_overrides(args.overrides or [])
    cfg.validate()
    device = resolve_device(cfg.train.device)
    logger = get_logger("fable.smoke", level=30)
    load_or_pretrain(cfg, device, logger=logger)
    stream = run_stream(cfg, device=device, logger=logger)
    print(json.dumps(stream.metrics, indent=2))
    return 0


def cmd_baselines(args: argparse.Namespace) -> int:
    print(json.dumps(describe_baselines(), indent=2))
    return 0


# --------------------------------------------------------------------------------------
# Entry point
# --------------------------------------------------------------------------------------
def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="fable",
        description="FABLE: forgetting-aware bound-guided LoRA scheduling for edge VLA adaptation",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("pretrain", help="pretrain the frozen MiniVLA backbone")
    _add_common(p)
    p.set_defaults(func=cmd_pretrain)

    p = sub.add_parser("run", help="run a single continual-adaptation experiment")
    _add_common(p)
    p.set_defaults(func=cmd_run)

    p = sub.add_parser("sweep", help="run several baselines/ablations on one config")
    _add_common(p)
    p.add_argument("--methods", type=str, default=None, help="comma separated baseline names")
    p.add_argument("--name-from-base", action="store_true", help="(unused, kept for compatibility)")
    p.set_defaults(func=cmd_sweep)

    p = sub.add_parser("report", help="aggregate run directories into a markdown report + figures")
    p.add_argument("--runs", nargs="+", required=True, help="run directories")
    p.add_argument("--out", type=str, default="docs/figures")
    p.add_argument("--no-figures", action="store_true")
    p.set_defaults(func=cmd_report)

    p = sub.add_parser("validate-theory", help="empirically validate the forgetting identity and bounds")
    _add_common(p)
    p.add_argument("--out", type=str, default=None)
    p.set_defaults(func=cmd_validate_theory)

    p = sub.add_parser("smoke", help="60-second end-to-end CI smoke run")
    p.add_argument("--out", type=str, default="results")
    p.add_argument("--set", dest="overrides", nargs="*", default=[])
    p.set_defaults(func=cmd_smoke)

    p = sub.add_parser("baselines", help="list available baselines")
    p.set_defaults(func=cmd_baselines)

    # Deployment commands (mock arm, OpenArm, certificates, latency, audits).
    from .deploy.cli import add_deploy_commands

    add_deploy_commands(sub)
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
