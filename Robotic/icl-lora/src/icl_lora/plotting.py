"""Headless figures for the README and the results directory."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Sequence

from .utils import configure_matplotlib, ensure_dir

configure_matplotlib()

import matplotlib.pyplot as plt
import numpy as np
import torch

from .vision import render_scene

_COLORS = {
    "zero": "#8c8c8c",
    "rrr": "#1f77b4",
    "spectral": "#ff7f0e",
    "one_step": "#d62728",
    "full": "#2ca02c",
    "gd_lora": "#9467bd",
    "long_context": "#17becf",
    "model": "#1f77b4",
    "ridge": "#2ca02c",
}

_LABELS = {
    "zero": "zero-shot",
    "rrr": "analytic LoRA (RRR)",
    "spectral": "spectral LoRA",
    "one_step": "one gradient step",
    "full": "full ridge",
    "gd_lora": "GD LoRA",
    "long_context": "long-context ICL",
    "model": "learned ICL model",
    "ridge": "closed-form ridge",
}


def _style() -> None:
    plt.rcParams.update(
        {
            "figure.dpi": 150,
            "savefig.dpi": 170,
            "font.size": 9,
            "axes.titlesize": 10,
            "axes.labelsize": 9,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "legend.frameon": False,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
        }
    )


def _save(fig, path: str | Path) -> str:
    ensure_dir(Path(path).parent)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return str(path)


def _floored(values: Sequence[float], floor: float = 1e-9) -> np.ndarray:
    return np.maximum(np.asarray(values, dtype=float), floor)


def plot_icl_sweep(rows: list[dict[str, Any]], path: str | Path) -> str:
    _style()
    fig, ax = plt.subplots(figsize=(5.6, 3.2))
    x = [r["n_support"] for r in rows]
    for key, color, marker in (
        ("mse_model", _COLORS["model"], "o"),
        ("mse_ridge", _COLORS["ridge"], "s"),
        ("mse_one_step_gd", _COLORS["one_step"], "^"),
        ("mse_zero", _COLORS["zero"], "x"),
    ):
        ax.plot(x, _floored([r[key] for r in rows]), marker=marker, label=_LABELS.get(
            {"mse_model": "model", "mse_ridge": "ridge", "mse_one_step_gd": "one_step", "mse_zero": "zero"}[key]
        ), color=color, linewidth=1.6)
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_xlabel("in-context examples (support size)")
    ax.set_ylabel("query MSE (log scale)")
    ax.set_title("Linear-attention ICL learns an implicit least-squares reader")
    ax.legend(fontsize=8)
    return _save(fig, path)


def plot_equivalence(rows: list[dict[str, Any]], path: str | Path) -> str:
    _style()
    methods = ["zero", "spectral", "rrr", "full", "gd_lora", "long_context"]
    # rows are per task; aggregate the mean
    means = {
        m: float(np.mean([r["mse"] for r in rows if r["method"] == m])) for m in methods
    }
    lat = {
        m: float(np.mean([r["latency_ms"] for r in rows if r["method"] == m])) for m in methods
    }
    fig, axes = plt.subplots(1, 2, figsize=(8.6, 3.1))
    colors = [_COLORS.get(m, "#333333") for m in methods]
    axes[0].bar(range(len(methods)), _floored([means[m] for m in methods]), color=colors)
    axes[0].set_yscale("log")
    axes[0].set_xticks(range(len(methods)), [_LABELS.get(m, m) for m in methods], rotation=25, ha="right")
    axes[0].set_ylabel("held-out action MSE (log)")
    axes[0].set_title("Functional equivalence")
    for i, m in enumerate(methods):
        axes[0].text(i, max(means[m], 1e-9) * 1.4, f"{means[m]:.1e}", ha="center", fontsize=7)

    axes[1].bar(range(len(methods)), [max(lat[m], 1e-3) for m in methods], color=colors)
    axes[1].set_yscale("log")
    axes[1].set_xticks(range(len(methods)), [_LABELS.get(m, m) for m in methods], rotation=25, ha="right")
    axes[1].set_ylabel("adaptation latency (ms, log)")
    axes[1].set_title("Cost of one adaptation")
    return _save(fig, path)


def plot_rank_sweep(
    rows: list[dict[str, Any]], path: str | Path, *, true_rank: int = 2
) -> str:
    _style()
    fig, ax = plt.subplots(figsize=(5.6, 3.2))
    styles = {
        "rrr": dict(marker="o", markersize=7, linewidth=3.2, alpha=0.65),
        "spectral": dict(marker="s", markersize=5, linewidth=1.3, linestyle="--"),
        "one_step": dict(marker="^", markersize=5, linewidth=1.2, linestyle=":"),
    }
    for method in ("rrr", "spectral", "one_step"):
        subset = [r for r in rows if r["method"] == method]
        if not subset:
            continue
        subset.sort(key=lambda r: r["rank"])
        ax.plot(
            [r["rank"] for r in subset],
            _floored([r["mse"] for r in subset]),
            label=_LABELS.get(method, method),
            color=_COLORS.get(method),
            **styles[method],
        )
    full = [r for r in rows if r["method"] == "full"]
    if full:
        ax.axhline(_floored([full[0]["mse"]])[0], color=_COLORS["full"], linestyle="--", linewidth=1.2, label="full ridge")
    ax.axvline(true_rank, color="black", linestyle=":", linewidth=1.2)
    ax.text(true_rank + 0.15, ax.get_ylim()[1] * 0.5, f"true rank = {true_rank}", fontsize=8)
    ax.set_yscale("log")
    ax.set_xlabel("LoRA rank r")
    ax.set_ylabel("held-out action MSE (log)")
    ax.set_title("The task residual is recovered at its true rank")
    ax.text(
        0.98,
        0.04,
        "RRR and spectral coincide at r >= true rank",
        transform=ax.transAxes,
        ha="right",
        fontsize=7,
        color="#555555",
    )
    ax.legend(fontsize=8)
    return _save(fig, path)


def plot_vision(rows: list[dict[str, Any]], path: str | Path, *, sample=None) -> str:
    _style()
    fig = plt.figure(figsize=(8.2, 3.2))
    if sample is not None:
        ax0 = fig.add_subplot(1, 2, 1)
        ax0.imshow(sample)
        ax0.set_title("Frozen CNN encoder input (48x48)")
        ax0.axis("off")
        ax1 = fig.add_subplot(1, 2, 2)
    else:
        ax1 = fig.add_subplot(1, 1, 1)
    tasks = sorted({r["task"] for r in rows})
    methods = ["zero", "rrr", "full"]
    width = 0.8 / max(1, len(methods))
    for j, method in enumerate(methods):
        vals = []
        for task in tasks:
            match = [r for r in rows if r["task"] == task and r["method"] == method]
            vals.append(match[0]["mse"] if match else 0.0)
        ax1.bar(
            np.arange(len(tasks)) + j * width,
            _floored(vals),
            width=width,
            label=_LABELS.get(method, method),
            color=_COLORS.get(method),
        )
    ax1.set_yscale("log")
    ax1.set_xticks(np.arange(len(tasks)) + width, tasks, rotation=15)
    ax1.set_ylabel("held-out action MSE (log)")
    ax1.set_title("Pixels in the loop: adaptation removes task error")
    ax1.legend(fontsize=8)
    return _save(fig, path)


def plot_arm_tracking(rows: list[dict[str, Any]], path: str | Path) -> str:
    _style()
    tasks = sorted({r["task"] for r in rows})
    methods = ["zero", "rrr", "gd_lora"]
    fig, axes = plt.subplots(1, 2, figsize=(8.4, 3.0))
    width = 0.8 / max(1, len(methods))
    for j, method in enumerate(methods):
        succ = []
        ade = []
        for task in tasks:
            match = [r for r in rows if r["task"] == task and r["method"] == method]
            succ.append(match[0]["success_rate"] if match else 0.0)
            ade.append(match[0]["mean_ade"] if match else 0.0)
        xs = np.arange(len(tasks)) + j * width
        axes[0].bar(xs, succ, width=width, label=_LABELS.get(method, method), color=_COLORS.get(method))
        axes[1].bar(
            xs,
            np.maximum(np.asarray(ade), 1e-6),
            width=width,
            label=_LABELS.get(method, method),
            color=_COLORS.get(method),
        )
    axes[0].set_ylim(0, 1.05)
    axes[0].set_ylabel("tracking success")
    axes[0].set_title("Reach + path fidelity (state)")
    axes[0].set_xticks(np.arange(len(tasks)) + width, tasks, rotation=15)
    axes[1].set_yscale("log")
    axes[1].set_ylim(5e-7, 1.0)
    axes[1].set_ylabel("mean ADE (log, floor 1e-6)")
    axes[1].set_title("Path error")
    axes[1].set_xticks(np.arange(len(tasks)) + width, tasks, rotation=15)
    axes[0].legend(fontsize=7)
    return _save(fig, path)


def plot_demo_scaling(rows: list[dict[str, Any]], path: str | Path) -> str:
    _style()
    fig, axes = plt.subplots(1, 2, figsize=(8.4, 3.0))
    for method in ("zero", "rrr"):
        subset = [r for r in rows if r["method"] == method]
        if not subset:
            continue
        subset.sort(key=lambda r: r["n_demos"])
        x = [r["n_demos"] for r in subset]
        axes[0].plot(x, [r["success_rate"] for r in subset], marker="o", label=_LABELS.get(method), color=_COLORS.get(method))
        axes[1].plot(x, _floored([r["mean_ade"] for r in subset]), marker="o", label=_LABELS.get(method), color=_COLORS.get(method))
    axes[0].set_xscale("log", base=2)
    axes[0].set_ylim(-0.05, 1.05)
    axes[0].set_xlabel("demonstration trajectories")
    axes[0].set_ylabel("tracking success")
    axes[0].set_title("Data efficiency")
    axes[1].set_xscale("log", base=2)
    axes[1].set_yscale("log")
    axes[1].set_xlabel("demonstration trajectories")
    axes[1].set_ylabel("mean ADE (log)")
    axes[1].set_title("Path error")
    axes[0].legend(fontsize=8)
    return _save(fig, path)


def plot_edge_scaling(rows: list[dict[str, Any]], path: str | Path) -> str:
    _style()
    fig, axes = plt.subplots(1, 2, figsize=(8.4, 3.0))
    x = [r["context_length"] for r in rows]
    axes[0].plot(x, [r["ours_query_ms"] for r in rows], marker="o", label="rank-2 adapter (merged)", color=_COLORS["rrr"])
    axes[0].plot(x, [r["attention_query_ms"] for r in rows], marker="s", label="long-context attention", color=_COLORS["long_context"])
    axes[0].set_xscale("log", base=2)
    axes[0].set_yscale("log")
    axes[0].set_xlabel("context length N")
    axes[0].set_ylabel("per-query latency (ms, log)")
    axes[0].set_title("Per-query cost")
    axes[0].legend(fontsize=8)

    axes[1].plot(x, [r["adapter_bytes"] for r in rows], marker="o", label="adapter weights", color=_COLORS["rrr"])
    axes[1].plot(x, [r["context_bytes"] for r in rows], marker="s", label="raw context", color=_COLORS["long_context"])
    axes[1].set_xscale("log", base=2)
    axes[1].set_yscale("log")
    axes[1].set_xlabel("context length N")
    axes[1].set_ylabel("bytes (log)")
    axes[1].set_title("Resident memory")
    axes[1].legend(fontsize=8)
    return _save(fig, path)


def plot_trajectories(
    trajectories: dict[str, torch.Tensor | np.ndarray],
    target: torch.Tensor | np.ndarray,
    path: str | Path,
    *,
    title: str = "Closed-loop trajectories",
) -> str:
    _style()
    fig, ax = plt.subplots(figsize=(4.6, 4.2))
    for name, traj in trajectories.items():
        arr = traj.detach().cpu().numpy() if isinstance(traj, torch.Tensor) else np.asarray(traj)
        color = _COLORS.get(name, "#333333")
        ax.plot(arr[:, 0], arr[:, 1], marker=".", markersize=2, linewidth=1.4, label=_LABELS.get(name, name), color=color)
        ax.scatter(arr[0, 0], arr[0, 1], marker="o", s=20, color=color)
    t = target.detach().cpu().numpy() if isinstance(target, torch.Tensor) else np.asarray(target)
    ax.scatter(t[0], t[1], marker="*", s=140, color="black", label="target", zorder=5)
    ax.set_aspect("equal")
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_title(title)
    ax.legend(fontsize=8, loc="best")
    return _save(fig, path)


def save_vision_sample(q, target, path: str | Path, *, scale: int = 6) -> str:
    _style()
    image = render_scene(q, target, size=48).float()
    rgb = image[0].permute(1, 2, 0).numpy()
    rgb = np.repeat(np.repeat(rgb, scale, axis=0), scale, axis=1)
    fig, ax = plt.subplots(figsize=(3.0, 3.0))
    ax.imshow(rgb)
    ax.axis("off")
    return _save(fig, path)
