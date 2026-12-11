"""End-to-end Phase-2 study: pretrain, adapt, aggregate, plot.

Entry points
------------
* ``python experiments/run_phase2_vla.py --out results/vla`` (thin CLI wrappers).
* ``python -m icl_lora.vla.cli_vla vla bench --out results/vla``.
* ``run_study(config_path, out_dir, quick=...)`` from Python.

Artifacts written under ``out_dir``::

    dataset.npz           rendered demonstration suite (deterministic)
    vla_model.pt          pretrained VLA checkpoint
    pretrain.json         pretraining report + configuration signature
    adapt.csv             one row per strategy x n_demos x seed
    adapt_curves.json     full probe-loss curves for the loss-curve figure
    summary.json          aggregates (mean +- std), relative improvements,
                          verification block, compute cost
    fig_loss_curves.png
    fig_sample_efficiency.png
    fig_steps_to_threshold.png
    fig_ade.png
"""

from __future__ import annotations

import csv
import json
import platform
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch

from ..utils import configure_matplotlib, ensure_dir, json_dump, set_seed
from .adapt import (
    AdaptConfig,
    aggregate_rows,
    evaluate_model,
    relative_improvements,
    run_grid,
    select_test_episodes,
)
from .data import ChunkDataset, VLADataConfig, build_or_load_dataset
from .model import (
    PretrainConfig,
    VLAModel,
    VLAModelConfig,
    train_flow_matching,
)

CONFIG_SECTIONS: tuple[str, ...] = ("dataset", "model", "pretrain", "adapt")


@dataclass
class StudyConfig:
    """Parsed study configuration."""

    dataset: VLADataConfig
    model: VLAModelConfig
    pretrain: PretrainConfig
    adapt: AdaptConfig
    raw: dict[str, Any]

    @classmethod
    def from_yaml(cls, path: str | Path, *, quick: bool = False) -> "StudyConfig":
        import yaml

        with open(path, "r", encoding="utf-8") as fh:
            raw = yaml.safe_load(fh) or {}
        return cls.from_dict(raw, quick=quick)

    @classmethod
    def from_dict(cls, raw: dict[str, Any], *, quick: bool = False) -> "StudyConfig":
        raw = {key: dict(value or {}) for key, value in dict(raw or {}).items()}
        unknown = set(raw) - set(CONFIG_SECTIONS)
        if unknown:
            raise KeyError(f"unknown config sections: {sorted(unknown)}")
        if quick:
            raw = _apply_quick_overrides(raw)
        return cls(
            dataset=VLADataConfig.from_dict(raw.get("dataset")),
            model=VLAModelConfig.from_dict(raw.get("model")),
            pretrain=PretrainConfig.from_dict(raw.get("pretrain")),
            adapt=AdaptConfig.from_dict(raw.get("adapt")),
            raw=raw,
        )


def _apply_quick_overrides(raw: dict[str, dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """Small, documented overrides used by ``--quick`` for fast smoke runs."""
    raw = {key: dict(value) for key, value in raw.items()}
    raw.setdefault("dataset", {}).update(
        {"n_train": 300, "n_meta_val": 80, "n_heldout": 160, "n_heldout_demo": 64}
    )
    raw.setdefault("model", {}).update({"d_model": 96, "n_blocks": 2, "n_heads": 4})
    raw.setdefault("pretrain", {}).update({"steps": 300, "eval_every": 100, "n_val_batches": 4})
    raw.setdefault("adapt", {}).update(
        {
            "steps": 30,
            "n_demos": [4, 16],
            "seeds": [0, 1],
            "eval_chunks": 24,
            "eval_episodes": 12,
            "flow_steps_eval": 6,
            "quick": True,
        }
    )
    return raw


# ---------------------------------------------------------------------------
# Artifact helpers
# ---------------------------------------------------------------------------


def _signature(dataset: VLADataConfig, model: VLAModelConfig, pretrain: PretrainConfig) -> str:
    payload = {
        "dataset": asdict(dataset),
        "model": asdict(model),
        "pretrain": asdict(pretrain),
    }
    return json.dumps(payload, sort_keys=True)


def _write_csv(rows: list[dict[str, Any]], path: Path) -> None:
    if not rows:
        raise ValueError("no rows to write")
    fieldnames: list[str] = []
    for row in rows:
        for key in row:
            if key not in fieldnames:
                fieldnames.append(key)
    with open(path, "w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def _mean_curve(curves: dict[str, dict[str, Any]], strategy: str, n_demos: int, seeds: list[int]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    losses = []
    steps = None
    for seed in seeds:
        key = f"{strategy}|{n_demos}|{seed}"
        if key not in curves:
            continue
        losses.append(np.asarray(curves[key]["loss"], dtype=np.float64))
        steps = np.asarray(curves[key]["steps"], dtype=np.float64)
    if not losses:
        return np.array([]), np.array([]), np.array([])
    length = min(len(loss) for loss in losses)
    stack = np.stack([loss[:length] for loss in losses])
    return steps[:length], stack.mean(axis=0), stack.std(axis=0)


def _plot_loss_curves(curves: dict[str, Any], cfg: StudyConfig, path: Path) -> None:
    import matplotlib.pyplot as plt

    n_demos = _pick_loss_curve_budget(cfg.adapt.n_demos)
    fig, ax = plt.subplots(figsize=(7.0, 4.2))
    for index, strategy in enumerate(cfg.adapt.strategies):
        if strategy == "pretrained":
            continue
        steps, mean, std = _mean_curve(curves, strategy, n_demos, list(cfg.adapt.seeds))
        if len(steps) == 0:
            continue
        color = f"C{index % 10}"
        label = strategy
        ax.plot(steps, mean, label=label, color=color, linewidth=1.6)
        if len(mean) > 1:
            ax.fill_between(steps, mean - std, mean + std, color=color, alpha=0.15, linewidth=0)
    ax.set_xlabel("fine-tuning step")
    ax.set_ylabel("demo flow-matching loss (probe)")
    ax.set_title(f"Loss curves, n_demos={n_demos} (mean $\\pm$ std over seeds)")
    ax.set_yscale("log")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=6.5, ncol=2)
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def _pick_loss_curve_budget(n_demos: tuple[int, ...]) -> int:
    if 16 in n_demos:
        return 16
    return sorted(n_demos)[len(n_demos) // 2]


def _strategy_series(
    aggregates: dict[str, Any], strategy: str, metric: str, statistic: str
) -> tuple[list[int], list[float]]:
    xs, ys = [], []
    for n_key, entry in aggregates.get(strategy, {}).items():
        value = entry[metric][statistic]
        if value is None or (isinstance(value, float) and np.isnan(value)):
            continue
        xs.append(int(n_key))
        ys.append(float(value))
    order = np.argsort(xs)
    return [xs[i] for i in order], [ys[i] for i in order]


def _plot_sample_efficiency(aggregates: dict[str, Any], cfg: StudyConfig, path: Path) -> None:
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7.0, 4.2))
    for index, strategy in enumerate(cfg.adapt.strategies):
        if strategy == "pretrained":
            continue
        xs, mean = _strategy_series(aggregates, strategy, "final_loss", "mean")
        _, std = _strategy_series(aggregates, strategy, "final_loss", "std")
        if not xs:
            continue
        ax.errorbar(xs, mean, yerr=std, marker="o", markersize=4, linewidth=1.4,
                    capsize=2.5, label=strategy, color=f"C{index % 10}")
    ax.set_xlabel("number of adaptation demonstrations")
    ax.set_ylabel("final demo loss")
    ax.set_title("Sample efficiency: final loss vs data budget")
    ax.set_xscale("log", base=2)
    ax.set_xticks(sorted(cfg.adapt.n_demos))
    ax.set_xticklabels([str(n) for n in sorted(cfg.adapt.n_demos)])
    ax.grid(alpha=0.25)
    ax.legend(fontsize=6.5, ncol=2)
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def _plot_steps_to_threshold(aggregates: dict[str, Any], cfg: StudyConfig, path: Path) -> None:
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7.0, 4.2))
    for index, strategy in enumerate(cfg.adapt.strategies):
        if strategy == "pretrained":
            continue
        xs, mean = _strategy_series(aggregates, strategy, "steps_to_threshold", "mean")
        _, std = _strategy_series(aggregates, strategy, "steps_to_threshold", "std")
        if not xs:
            continue
        ax.errorbar(xs, mean, yerr=std, marker="s", markersize=4, linewidth=1.4,
                    capsize=2.5, label=strategy, color=f"C{index % 10}")
    ax.set_xlabel("number of adaptation demonstrations")
    ax.set_ylabel("steps to reach threshold (lower is better)")
    ax.set_title("Convergence speed: steps to 15% loss reduction")
    ax.set_xscale("log", base=2)
    ax.set_xticks(sorted(cfg.adapt.n_demos))
    ax.set_xticklabels([str(n) for n in sorted(cfg.adapt.n_demos)])
    ax.grid(alpha=0.25)
    ax.legend(fontsize=6.5, ncol=2)
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def _plot_ade(aggregates: dict[str, Any], pretrain_eval: dict[str, Any], cfg: StudyConfig, path: Path) -> None:
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7.0, 4.2))
    for index, strategy in enumerate(cfg.adapt.strategies):
        if strategy == "pretrained":
            continue
        xs, mean = _strategy_series(aggregates, strategy, "ade", "mean")
        _, std = _strategy_series(aggregates, strategy, "ade", "std")
        if not xs:
            continue
        ax.errorbar(xs, mean, yerr=std, marker="o", markersize=4, linewidth=1.4,
                    capsize=2.5, label=strategy, color=f"C{index % 10}")
    zero_shot = pretrain_eval.get("heldout_test", {}).get("ade")
    if zero_shot is not None:
        ax.axhline(zero_shot, color="black", linestyle="--", linewidth=1.0, label="pretrained (no adaptation)")
    ax.set_xlabel("number of adaptation demonstrations")
    ax.set_ylabel("held-out action error (ADE)")
    ax.set_title("Held-out action error after adaptation")
    ax.set_xscale("log", base=2)
    ax.set_xticks(sorted(cfg.adapt.n_demos))
    ax.set_xticklabels([str(n) for n in sorted(cfg.adapt.n_demos)])
    ax.grid(alpha=0.25)
    ax.legend(fontsize=6.5, ncol=2)
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Study driver
# ---------------------------------------------------------------------------


def _pretrain_or_load(
    cfg: StudyConfig, dataset, out: Path, *, verbose: bool
) -> tuple[VLAModel, dict[str, Any], dict[str, Any]]:
    signature = _signature(cfg.dataset, cfg.model, cfg.pretrain)
    model_path = out / "vla_model.pt"
    report_path = out / "pretrain.json"
    if model_path.exists() and report_path.exists():
        try:
            report = json.loads(report_path.read_text(encoding="utf-8"))
            if report.get("signature") == signature:
                model = VLAModel.load(model_path)
                if verbose:
                    print(f"[study] reusing cached pretrained model {model_path}")
                return model, report, report
        except Exception:  # pragma: no cover - cache is best effort
            pass

    train_chunks = ChunkDataset(dataset, "train")
    val_chunks = ChunkDataset(dataset, "meta_val")
    model = VLAModel(cfg.model)
    if verbose:
        print(f"[study] model parameters: {model.parameter_breakdown()}")
        print(
            f"[study] pretraining {cfg.pretrain.steps} steps, batch {cfg.pretrain.batch_size}, "
            f"train chunks {len(train_chunks)}"
        )
    history = train_flow_matching(model, train_chunks, val_chunks, cfg.pretrain, verbose=verbose)
    model.save(model_path)
    report: dict[str, Any] = {
        "signature": signature,
        "config": {"dataset": asdict(cfg.dataset), "model": asdict(cfg.model),
                   "pretrain": asdict(cfg.pretrain)},
        "params": model.parameter_breakdown(),
        "history": history,
    }
    json_dump(report, report_path)
    return model, report, report


def _evaluate_pretrained(
    model: VLAModel, dataset, cfg: StudyConfig, verbose: bool
) -> dict[str, Any]:
    eval_cfg = cfg.adapt
    results: dict[str, Any] = {}
    for split, cap in (("meta_val", 24), ("heldout", 24)):
        pool = dataset.indices(split)
        n = min(cap, len(pool))
        episodes = pool[:n] if split == "meta_val" else select_test_episodes(dataset, 0, cap=n)
        metrics = evaluate_model(model, dataset, episodes, eval_cfg)
        results["meta_val" if split == "meta_val" else "heldout_test"] = metrics
    # ADE on the meta-training split for reference (in-distribution).
    train_episodes = dataset.indices("train")[:24]
    results["train"] = evaluate_model(model, dataset, train_episodes, eval_cfg)
    if verbose:
        print(
            f"[study] zero-shot ADE: train {results['train']['ade']:.4f}  "
            f"meta_val {results['meta_val']['ade']:.4f}  "
            f"heldout_test {results['heldout_test']['ade']:.4f}"
        )
    return results


def run_study(
    config: str | Path | dict[str, Any],
    out: str | Path,
    *,
    quick: bool = False,
    verbose: bool = True,
) -> dict[str, Any]:
    """Run the complete Phase-2 study and write all artifacts under ``out``."""
    start = time.perf_counter()
    out_dir = ensure_dir(out)
    set_seed(0)
    if isinstance(config, (str, Path)):
        cfg = StudyConfig.from_yaml(config, quick=quick)
        config_path = str(config)
    else:
        cfg = StudyConfig.from_dict(config, quick=quick)
        config_path = "<dict>"
    cfg.raw["__out__"] = str(out_dir)
    torch.set_num_threads(max(1, cfg.pretrain.threads))

    if verbose:
        print("=" * 78)
        print("Phase 2: closed-form LoRA initialisation for a small VLA (CPU study)")
        print(f"config: {config_path}  out: {out_dir}  quick={quick}")
        print("=" * 78)

    dataset = build_or_load_dataset(out_dir / "dataset.npz", cfg.dataset)
    dataset_summary = dataset.summary()
    if verbose:
        print("[study] dataset:", json.dumps(dataset_summary["splits"]))
        print(
            f"[study] expert success rates: {dataset_summary['expert_success_rate']}"
        )

    model, pretrain_report, _ = _pretrain_or_load(cfg, dataset, out_dir, verbose=verbose)
    pretrain_report = dict(pretrain_report)
    pretrain_report.setdefault("signature", _signature(cfg.dataset, cfg.model, cfg.pretrain))
    json_dump(pretrain_report, out_dir / "pretrain.json")

    pretrain_eval = _evaluate_pretrained(model, dataset, cfg, verbose=verbose)
    pretrain_report["zero_shot_eval"] = pretrain_eval
    json_dump(pretrain_report, out_dir / "pretrain.json")

    # --- adaptation grid ---------------------------------------------------
    if verbose:
        print("[study] running adaptation grid ...")
    grid = run_grid(model, dataset, cfg.adapt, verbose=verbose)
    rows = grid["rows"]
    curves = grid["curves"]
    _write_csv(rows, out_dir / "adapt.csv")
    json_dump(curves, out_dir / "adapt_curves.json")

    aggregates = aggregate_rows(rows)
    improvements = relative_improvements(aggregates, baseline="zero")

    # --- figures -----------------------------------------------------------
    configure_matplotlib()
    _plot_loss_curves(curves, cfg, out_dir / "fig_loss_curves.png")
    _plot_sample_efficiency(aggregates, cfg, out_dir / "fig_sample_efficiency.png")
    _plot_steps_to_threshold(aggregates, cfg, out_dir / "fig_steps_to_threshold.png")
    _plot_ade(aggregates, pretrain_eval, cfg, out_dir / "fig_ade.png")

    elapsed = time.perf_counter() - start
    verification = {
        "seeds": list(cfg.adapt.seeds),
        "n_demos": list(cfg.adapt.n_demos),
        "strategies": list(cfg.adapt.strategies),
        "dataset": {
            "n_train_episodes": int(cfg.dataset.n_train),
            "n_meta_val_episodes": int(cfg.dataset.n_meta_val),
            "n_heldout_episodes": int(cfg.dataset.n_heldout),
            "n_heldout_demo_pool": int(len(dataset.demo_pool_indices())),
            "n_heldout_test": int(len(dataset.test_indices())),
            "n_train_chunks": int(dataset_summary["splits"]["train"]["n_chunks"]),
            "image_size": int(cfg.dataset.image_size),
            "horizon": int(cfg.dataset.horizon),
            "chunk": int(cfg.dataset.chunk),
            "action_dim": int(cfg.dataset.action_dim),
        },
        "model": {
            "params": model.parameter_breakdown(),
            "config": asdict(cfg.model),
        },
        "adaptation": {
            "rank": int(cfg.adapt.rank),
            "lora_alpha": float(cfg.adapt.alpha),
            "steps": int(cfg.adapt.steps),
            "extended_steps": int(cfg.adapt.steps * cfg.adapt.extended_factor),
            "batch_size": int(cfg.adapt.batch_size),
            "lr": float(cfg.adapt.lr),
            "head_lr": float(cfg.adapt.head_lr),
            "full_block_lr": float(cfg.adapt.full_block_lr),
            "eta_grid": list(cfg.adapt.eta_grid),
            "gaussian_scales": list(cfg.adapt.gaussian_scales),
            "n_runs": int(grid["n_runs"]),
            "total_trainable_lora_params": int(
                next((r["trainable_params"] for r in rows if r["strategy"] == "zero"), 0)
            ),
            "lora_fraction_of_model": float(
                next((r["param_fraction"] for r in rows if r["strategy"] == "zero"), 0.0)
            ),
        },
        "compute": {
            "wall_clock_s": float(elapsed),
            "adapt_grid_wall_clock_s": float(grid["wall_clock_s"]),
            "pretrain_wall_clock_s": float(pretrain_report["history"].get("wall_clock_s", 0.0)),
            "device": "cpu",
            "threads": int(cfg.pretrain.threads),
            "python": platform.python_version(),
            "torch": torch.__version__,
            "numpy": np.__version__,
            "platform": platform.platform(),
        },
        "determinism": {
            "seeds_everywhere": True,
            "cpu_only": True,
            "floating_point": "float32",
            "note": "Every random draw is seeded; CPU thread count is fixed by config.",
        },
    }

    # --- headline table ----------------------------------------------------
    headline: dict[str, Any] = {}
    for strategy in cfg.adapt.strategies:
        for n_key, entry in aggregates.get(strategy, {}).items():
            headline.setdefault(strategy, {})[n_key] = {
                "final_loss_mean": entry["final_loss"]["mean"],
                "final_loss_std": entry["final_loss"]["std"],
                "ade_mean": entry["ade"]["mean"],
                "ade_std": entry["ade"]["std"],
                "success_rate_mean": entry["success_rate"]["mean"],
                "steps_to_threshold_mean": entry["steps_to_threshold"]["mean"],
                "param_fraction": entry["param_fraction"],
            }

    summary = {
        "meta": {
            "config_path": config_path,
            "quick": bool(quick),
            "out_dir": str(out_dir),
            "created": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "objective": (
                "compare closed-form RRR LoRA initialisation against zero/Gaussian "
                "initialisation for few-shot VLA fine-tuning"
            ),
        },
        "verification": verification,
        "dataset": dataset_summary,
        "pretrain": {
            "final_train_loss": pretrain_report["history"].get("final_train_loss"),
            "final_val_loss": pretrain_report["history"].get("final_val_loss"),
            "zero_shot_eval": pretrain_eval,
            "params": pretrain_report.get("params"),
        },
        "aggregates": aggregates,
        "relative_improvements_vs_zero": improvements,
        "headline": headline,
    }
    json_dump(summary, out_dir / "summary.json")
    if verbose:
        _print_headline(summary, cfg)
        print(f"[study] wrote artifacts to {out_dir} in {elapsed:.1f}s")
    return summary


def _print_headline(summary: dict[str, Any], cfg: StudyConfig) -> None:
    print("\n" + "=" * 96)
    print("HEADLINE (mean over seeds, held-out shifted domain)")
    print("=" * 96)
    header = f"{'strategy':24s}" + "".join(
        f"{'n=' + str(n):>16s}" for n in sorted(cfg.adapt.n_demos)
    )
    print(header)
    print("-" * len(header))
    for strategy in cfg.adapt.strategies:
        row = f"{strategy:24s}"
        for n in sorted(cfg.adapt.n_demos):
            entry = summary["headline"].get(strategy, {}).get(str(n))
            if entry is None:
                row += f"{'-':>16s}"
            else:
                row += f"{entry['final_loss_mean']:8.4f}/{entry['ade_mean']:.3f}"[:16].rjust(16)
        print(row)
    print("(final demo loss / held-out ADE; lower is better)")
    pretrained = summary["headline"].get("pretrained", {}).get("0")
    if pretrained:
        print(
            f"pretrained zero-shot: final loss n/a, held-out ADE {pretrained['ade_mean']:.4f}, "
            f"success {pretrained['success_rate_mean']:.3f}"
        )
    verification = summary["verification"]
    print(
        f"model params: {verification['model']['params']['total']:,}  "
        f"LoRA trainable: {verification['adaptation']['total_trainable_lora_params']:,} "
        f"({100.0 * verification['adaptation']['lora_fraction_of_model']:.2f}% of model)"
    )
    print(
        f"runs: {verification['adaptation']['n_runs']}  "
        f"wall clock: {verification['compute']['wall_clock_s']:.1f}s  "
        f"pretrain: {verification['compute']['pretrain_wall_clock_s']:.1f}s"
    )
    print("=" * 96)


def main(argv: list[str] | None = None) -> int:
    """Minimal study CLI (mirrored by ``experiments/run_phase2_vla.py``)."""
    import argparse

    parser = argparse.ArgumentParser(description="Phase-2 VLA LoRA-initialisation study")
    parser.add_argument("--config", default="configs/vla_tiny.yaml")
    parser.add_argument("--out", default="results/vla")
    parser.add_argument("--quick", action="store_true")
    args = parser.parse_args(argv)
    run_study(args.config, args.out, quick=args.quick)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
