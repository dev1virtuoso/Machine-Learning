"""Command line entry point for the Phase-2 VLA LoRA-initialisation study.

Usage
-----
::

    PYTHONPATH=src python -m icl_lora.vla.cli_vla vla pretrain --out results/vla
    PYTHONPATH=src python -m icl_lora.vla.cli_vla vla adapt    --out results/vla --demos 8 --strategy analytic_all
    PYTHONPATH=src python -m icl_lora.vla.cli_vla vla bench    --out results/vla --quick
    PYTHONPATH=src python -m icl_lora.vla.cli_vla vla demo     --out results/vla
    PYTHONPATH=src python -m icl_lora.vla.cli_vla vla eval     --out results/vla --split heldout

``register(subparsers)`` attaches these commands to a parent argparse parser, so
the main project CLI can add them with a single call::

    from icl_lora.vla.cli_vla import register
    register(subparsers)
    # -> python -m icl_lora.cli vla bench ...

For convenience the module also accepts the short form without the ``vla``
prefix (``python -m icl_lora.vla.cli_vla bench ...``).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

VLA_COMMANDS: tuple[str, ...] = ("pretrain", "adapt", "bench", "demo", "eval")


# ---------------------------------------------------------------------------
# Argument plumbing
# ---------------------------------------------------------------------------


def _add_common(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--config", default="configs/vla_tiny.yaml", help="study YAML config")
    parser.add_argument("--out", default="results/vla", help="artifact directory")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--threads", type=int, default=None, help="torch CPU threads")
    parser.add_argument("--device", default="cpu", choices=["cpu"], help="CPU only (determinism)")


def register(subparsers: Any) -> argparse.ArgumentParser:
    """Attach the ``vla`` command tree to ``subparsers`` and return its parser."""
    vla = subparsers.add_parser(
        "vla",
        help="Phase-2 VLA LoRA-initialisation study (pretrain/adapt/bench/demo/eval)",
        description="Closed-form LoRA initialisation study for a small VLA surrogate.",
    )
    nested = vla.add_subparsers(dest="vla_command")

    p = nested.add_parser("pretrain", help="generate the dataset and pretrain the VLA")
    _add_common(p)
    p.add_argument("--steps", type=int, default=None, help="override pretraining steps")
    p.add_argument("--force", action="store_true", help="ignore a cached checkpoint")

    p = nested.add_parser("adapt", help="run one adaptation experiment")
    _add_common(p)
    p.add_argument("--demos", type=int, default=8)
    p.add_argument("--strategy", default="analytic_all")
    p.add_argument("--steps", type=int, default=None)
    p.add_argument("--model", default=None, help="checkpoint path (default <out>/vla_model.pt)")

    p = nested.add_parser("bench", help="run the full Phase-2 study end to end")
    _add_common(p)
    p.add_argument("--quick", action="store_true", help="fast smoke setting")

    p = nested.add_parser("demo", help="render a few episodes / instructions")
    _add_common(p)

    p = nested.add_parser("eval", help="evaluate a pretrained model on a split")
    _add_common(p)
    p.add_argument("--model", default=None)
    p.add_argument("--split", default="heldout", choices=["train", "meta_val", "heldout"])
    p.add_argument("--episodes", type=int, default=24)

    vla.set_defaults(vla_func=_dispatch)
    return vla


def _dispatch(args: argparse.Namespace) -> int:
    command = getattr(args, "vla_command", None)
    if command is None:
        print("usage: vla {pretrain,adapt,bench,demo,eval} ...")
        return 0
    handlers = {
        "pretrain": _cmd_pretrain,
        "adapt": _cmd_adapt,
        "bench": _cmd_bench,
        "demo": _cmd_demo,
        "eval": _cmd_eval,
    }
    return int(handlers[command](args))


# ---------------------------------------------------------------------------
# Commands
# ---------------------------------------------------------------------------


def _load_study_config(args: argparse.Namespace, quick: bool = False):
    from .study import StudyConfig

    cfg = StudyConfig.from_yaml(args.config, quick=quick)
    if args.threads is not None:
        cfg.pretrain.threads = int(args.threads)
        cfg.adapt.threads = int(args.threads)
    return cfg


def _cmd_pretrain(args: argparse.Namespace) -> int:
    import torch

    from ..utils import ensure_dir, json_dump, set_seed
    from ..vla.data import ChunkDataset, build_or_load_dataset
    from ..vla.model import VLAModel, train_flow_matching

    cfg = _load_study_config(args)
    if args.steps is not None:
        cfg.pretrain.steps = int(args.steps)
    set_seed(args.seed)
    torch.set_num_threads(max(1, cfg.pretrain.threads))
    out = ensure_dir(args.out)
    dataset = build_or_load_dataset(out / "dataset.npz", cfg.dataset)
    model_path = out / "vla_model.pt"
    if model_path.exists() and not args.force:
        print(f"checkpoint already exists: {model_path} (use --force to retrain)")
        return 0
    model = VLAModel(cfg.model)
    print(f"model params: {model.parameter_breakdown()}")
    history = train_flow_matching(
        model,
        ChunkDataset(dataset, "train"),
        ChunkDataset(dataset, "meta_val"),
        cfg.pretrain,
        verbose=True,
    )
    model.save(model_path)
    from dataclasses import asdict

    json_dump(
        {
            "params": model.parameter_breakdown(),
            "config": {
                "dataset": asdict(cfg.dataset),
                "model": asdict(cfg.model),
                "pretrain": asdict(cfg.pretrain),
            },
            "history": history,
        },
        out / "pretrain.json",
    )
    print(f"saved {model_path} and {out / 'pretrain.json'}")
    return 0


def _cmd_adapt(args: argparse.Namespace) -> int:
    import torch

    from ..utils import ensure_dir, json_dump, set_seed
    from ..vla.adapt import AdaptConfig, run_adaptation, select_demo_episodes
    from ..vla.data import build_or_load_dataset
    from ..vla.model import VLAModel

    cfg = _load_study_config(args)
    if args.steps is not None:
        cfg.adapt.steps = int(args.steps)
    set_seed(args.seed)
    torch.set_num_threads(max(1, cfg.adapt.threads))
    out = ensure_dir(args.out)
    dataset = build_or_load_dataset(out / "dataset.npz", cfg.dataset)
    model_path = Path(args.model) if args.model else out / "vla_model.pt"
    model = VLAModel.load(model_path)
    print(f"loaded {model_path}")
    if args.strategy not in cfg.adapt.strategies:
        cfg.adapt.strategies = cfg.adapt.strategies + (args.strategy,)
    result = run_adaptation(
        model,
        dataset,
        strategy=args.strategy,
        n_demos=int(args.demos),
        seed=int(args.seed),
        cfg=cfg.adapt,
        demo_episodes=select_demo_episodes(dataset, int(args.demos), int(args.seed)),
    )
    row = result["row"]
    for key in (
        "strategy",
        "n_demos",
        "seed",
        "init_loss",
        "final_loss",
        "ade",
        "success_rate",
        "steps_to_threshold",
        "trainable_params",
        "param_fraction",
        "wall_clock_s",
    ):
        print(f"  {key:20s} {row[key]}")
    json_dump({"row": row, "curve": result["curve"], "init_meta": result["init_meta"]},
              out / f"adapt_{args.strategy}_{args.demos}_{args.seed}.json")
    print(f"saved {out / f'adapt_{args.strategy}_{args.demos}_{args.seed}.json'}")
    return 0


def _cmd_bench(args: argparse.Namespace) -> int:
    from .study import run_study

    run_study(args.config, args.out, quick=bool(args.quick), verbose=True)
    return 0


def _cmd_demo(args: argparse.Namespace) -> int:
    from ..utils import configure_matplotlib, ensure_dir
    from ..vla.data import FAMILIES, Tokenizer, VLADataConfig, generate_dataset, instruction_for

    cfg = _load_study_config(args)
    out = ensure_dir(args.out)
    dataset = generate_dataset(
        VLADataConfig.from_dict(
            {**cfg.raw.get("dataset", {}), "n_train": 12, "n_meta_val": 6, "n_heldout": 12,
             "n_heldout_demo": 6}
        )
    )
    print("dataset summary:", json.dumps(dataset.summary()["splits"], indent=2))
    tokenizer = Tokenizer(max_len=cfg.dataset.max_text_len)
    for split in ("train", "meta_val", "heldout"):
        index = dataset.indices(split)[0]
        episode = dataset.episode(int(index))
        print(
            f"\n[{split}] instruction={episode['instruction']!r}\n"
            f"  token ids={episode['tokens'].tolist()}\n"
            f"  decoded={tokenizer.decode(episode['tokens'])!r}\n"
            f"  expert action[0]={np.round(episode['actions'][0], 3).tolist()}\n"
            f"  target={np.round(episode['target'], 3).tolist()}"
        )
    configure_matplotlib()
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(3, 4, figsize=(9.0, 6.6))
    for row, split in enumerate(("train", "meta_val", "heldout")):
        for col, index in enumerate(dataset.indices(split)[:4]):
            ax = axes[row, col]
            ax.imshow(dataset.obs[index, 0])
            ax.set_title(dataset.instructions[index][:38], fontsize=6.5)
            ax.axis("off")
        axes[row, 0].set_ylabel(split, fontsize=8)
    fig.suptitle("Phase-2 surrogate: rendered observations and instructions", fontsize=9)
    fig.tight_layout()
    fig.savefig(out / "demo.png", dpi=140)
    plt.close(fig)
    print(f"\nsaved {out / 'demo.png'}")
    print("families:", FAMILIES)
    print("examples:", [instruction_for("put", "red", "blue"),
                        instruction_for("push", "green", "left"),
                        instruction_for("move", "yellow", "right")])
    return 0


def _cmd_eval(args: argparse.Namespace) -> int:
    import torch

    from ..utils import ensure_dir, json_dump, set_seed
    from ..vla.adapt import evaluate_model
    from ..vla.data import build_or_load_dataset
    from ..vla.model import VLAModel

    cfg = _load_study_config(args)
    set_seed(args.seed)
    torch.set_num_threads(max(1, cfg.adapt.threads))
    out = ensure_dir(args.out)
    dataset = build_or_load_dataset(out / "dataset.npz", cfg.dataset)
    model_path = Path(args.model) if args.model else out / "vla_model.pt"
    model = VLAModel.load(model_path)
    pool = dataset.indices(args.split)
    episodes = pool[: args.episodes]
    metrics = evaluate_model(model, dataset, episodes, cfg.adapt)
    print(f"{args.split}: {json.dumps(metrics, indent=2)}")
    json_dump(
        {"split": args.split, "n_episodes": int(len(episodes)), "metrics": metrics},
        out / f"eval_{args.split}.json",
    )
    return 0


# ---------------------------------------------------------------------------
# Module-level entry point
# ---------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="icl-lora-vla",
        description="Phase-2 VLA LoRA-initialisation study.",
    )
    parser.add_argument("--version", action="store_true", help="print the torch version and exit")
    sub = parser.add_subparsers(dest="command")
    register(sub)
    return parser


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    # Allow the short form ``python -m ... bench`` in addition to ``... vla bench``.
    if argv and argv[0] in VLA_COMMANDS:
        argv = ["vla", *argv]
    parser = build_parser()
    args = parser.parse_args(argv)
    if getattr(args, "version", False):
        import torch

        print(f"torch {torch.__version__}")
        return 0
    if not hasattr(args, "vla_func"):
        parser.print_help()
        return 0
    return int(args.vla_func(args))


if __name__ == "__main__":
    raise SystemExit(main())
