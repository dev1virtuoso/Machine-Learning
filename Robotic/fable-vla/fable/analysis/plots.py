"""Figures for the FABLE paper / README.

All figures are produced from run artifacts (``results.json``, ``trace.jsonl``,
``acc_matrix.csv``), never from in-memory state, so any figure can be regenerated
from a committed artifact directory.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence

import numpy as np

import matplotlib

matplotlib.use("Agg")  # headless
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import gridspec  # noqa: E402

__all__ = [
    "plot_accuracy_matrix",
    "plot_task_curves",
    "plot_method_bars",
    "plot_pareto",
    "plot_risk_trace",
    "plot_theory",
    "make_all_figures",
]

PALETTE = ["#2b6cb0", "#dd6b20", "#38a169", "#805ad5", "#d53f8c", "#319795", "#975a16"]
plt.rcParams.update(
    {
        "figure.dpi": 140,
        "savefig.dpi": 140,
        "font.size": 9,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "figure.autolayout": True,
    }
)


def _short(name: str) -> str:
    """``quickstart__fable`` -> ``fable`` for compact labels."""
    return str(name).split("__")[-1]


def _load_results(run_dir: str | Path) -> Dict[str, object]:
    run_dir = Path(run_dir)
    with open(run_dir / "results.json", "r", encoding="utf-8") as fh:
        return json.load(fh)


# --------------------------------------------------------------------------------------
# Accuracy views
# --------------------------------------------------------------------------------------
def plot_accuracy_matrix(
    acc: np.ndarray, task_names: Sequence[str], path: str | Path, title: str = "Success rate matrix"
) -> Path:
    fig, ax = plt.subplots(figsize=(4.2, 3.6))
    data = np.asarray(acc, dtype=float)
    masked = np.ma.masked_invalid(data)
    cmap = plt.get_cmap("viridis").copy()
    cmap.set_bad("#f2f2f2")
    im = ax.imshow(masked, cmap=cmap, vmin=0, vmax=1)
    ax.set_xticks(range(len(task_names)))
    ax.set_yticks(range(len(task_names)))
    ax.set_xticklabels([n.replace("_", "\n", 2) for n in task_names], fontsize=6)
    ax.set_yticklabels([n.replace("_", " ", 1) for n in task_names], fontsize=6)
    ax.set_xlabel("after learning task t")
    ax.set_ylabel("evaluated task")
    for i in range(data.shape[0]):
        for j in range(data.shape[1]):
            if np.isfinite(data[i, j]):
                ax.text(j, i, f"{data[i, j]:.2f}", ha="center", va="center", fontsize=6,
                        color="white" if data[i, j] < 0.6 else "black")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
    ax.set_title(title, fontsize=9)
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return Path(path)


def plot_task_curves(
    acc: np.ndarray, task_names: Sequence[str], path: str | Path, title: str = "Per-task retention"
) -> Path:
    acc = np.asarray(acc, dtype=float)
    T = acc.shape[0]
    fig, ax = plt.subplots(figsize=(4.8, 3.2))
    for t in range(T):
        ys = acc[t, t:]
        xs = np.arange(t, T)
        ax.plot(xs + 1, ys, marker="o", ms=3.5, lw=1.4, color=PALETTE[t % len(PALETTE)],
                label=task_names[t].replace("_", " "))
        if len(ys):
            ax.annotate(f"{ys[-1]:.2f}", (xs[-1] + 1, ys[-1]), fontsize=6, color=PALETTE[t % len(PALETTE)])
    ax.set_xlabel("tasks learned (checkpoint)")
    ax.set_ylabel("success rate")
    ax.set_ylim(-0.03, 1.03)
    ax.set_title(title, fontsize=9)
    ax.legend(fontsize=5.5, loc="lower left", ncol=2)
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return Path(path)


# --------------------------------------------------------------------------------------
# Method comparison
# --------------------------------------------------------------------------------------
def plot_method_bars(
    rows: Iterable[Dict[str, object]], path: str | Path, title: str = "Methods"
) -> Path:
    rows = list(rows)
    methods = [_short(str(r["method"])) for r in rows]
    acc = np.array([float(r.get("avg_accuracy", 0)) for r in rows])
    forg = np.array([float(r.get("avg_forgetting", 0)) for r in rows])
    fig, axes = plt.subplots(1, 3, figsize=(9.4, 2.9))
    x = np.arange(len(methods))
    axes[0].bar(x, acc, color=PALETTE[0], alpha=0.9)
    axes[0].set_ylabel("final success (ACC)")
    axes[1].bar(x, forg, color=PALETTE[1], alpha=0.9)
    axes[1].set_ylabel("average forgetting")
    comp = acc * (1 - forg)
    axes[2].bar(x, comp, color=PALETTE[2], alpha=0.9)
    axes[2].set_ylabel("composite ACC x (1-F)")
    for ax in axes:
        ax.set_xticks(x)
        ax.set_xticklabels([m.replace("__", "\n") for m in methods], rotation=55, ha="right", fontsize=6)
    axes[0].set_title(title, fontsize=9)
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return Path(path)


def plot_pareto(rows: Iterable[Dict[str, object]], path: str | Path) -> Path:
    """Stability (1 - forgetting) vs plasticity (final accuracy), memory as marker size."""
    rows = list(rows)
    fig, ax = plt.subplots(figsize=(4.6, 3.6))
    for i, row in enumerate(rows):
        x = 1.0 - float(row.get("avg_forgetting", 0))
        y = float(row.get("avg_accuracy", 0))
        mem = float(row.get("peak_memory_mb", 1.0) or 1.0)
        name = _short(str(row["method"]))
        ax.scatter(x, y, s=30 + 6 * np.log1p(mem), color=PALETTE[i % len(PALETTE)],
                   edgecolor="white", zorder=3, label=name)
        ax.annotate(name, (x, y), fontsize=5.5, xytext=(4, 3),
                    textcoords="offset points", color=PALETTE[i % len(PALETTE)])
    ax.set_xlabel("stability  (1 - average forgetting)")
    ax.set_ylabel("plasticity  (final success)")
    ax.set_xlim(-0.02, 1.02)
    ax.set_ylim(-0.02, 1.02)
    ax.set_title("forgetting / plasticity / memory", fontsize=9)
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return Path(path)


# --------------------------------------------------------------------------------------
# Scheduler trace
# --------------------------------------------------------------------------------------
def load_trace(run_dir: str | Path) -> List[Dict[str, object]]:
    path = Path(run_dir) / "trace.jsonl"
    if not path.exists():
        return []
    out = []
    with open(path, "r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                out.append(json.loads(line))
    return out


def plot_risk_trace(run_dir: str | Path, path: str | Path) -> Optional[Path]:
    trace = load_trace(run_dir)
    if not trace:
        return None
    steps = np.array([t.get("step", i) for i, t in enumerate(trace)])
    if steps.size > 1 and np.any(np.diff(steps) <= 0):
        steps = np.arange(len(trace))  # older traces restart the step counter per task
    util = np.array([t["utilisation"] for t in trace])
    rank = np.array([t["rank"] for t in trace])
    cap = np.array([t["rank_cap"] for t in trace])
    accepted = np.array([bool(t["accepted"]) for t in trace])
    tasks = np.array([t["task"] for t in trace])

    fig = plt.figure(figsize=(8.6, 3.4))
    gs = gridspec.GridSpec(2, 1, height_ratios=[2.1, 1.0], hspace=0.08)
    ax = fig.add_subplot(gs[0])
    for tid in np.unique(tasks):
        ax.axvspan(steps[tasks == tid][0], steps[tasks == tid][-1], color="#f5f5f5" if tid % 2 == 0 else "white", zorder=0)
    ax.plot(steps, util, color=PALETTE[0], lw=1.0, label="budget utilisation  F/budget")
    ax.axhline(1.0, color=PALETTE[1], ls="--", lw=1.0, label="budget = 1.0")
    ax.fill_between(steps, 0, util, where=util > 1.0, color=PALETTE[1], alpha=0.18, step=None)
    ax.set_ylabel("utilisation")
    ax.set_ylim(0, max(1.35, float(util.max()) * 1.05))
    ax.legend(fontsize=6, loc="upper left", ncol=2, frameon=False)
    ax.set_title("FABLE admission control trace", fontsize=9)
    ax.tick_params(labelbottom=False)

    ax2 = fig.add_subplot(gs[1], sharex=ax)
    for tid in np.unique(tasks):
        ax2.axvspan(steps[tasks == tid][0], steps[tasks == tid][-1], color="#f5f5f5" if tid % 2 == 0 else "white", zorder=0)
    ax2.step(steps, cap, where="post", color=PALETTE[3], lw=1.2, label="rank cap")
    ax2.plot(steps[accepted], rank[accepted], ".", ms=2.5, color=PALETTE[2], label="rank used")
    ax2.plot(steps[~accepted], np.zeros((~accepted).sum()), "x", ms=3.0, color=PALETTE[1], label="skipped")
    ax2.set_ylabel("rank")
    ax2.set_xlabel("optimiser step (shaded bands = tasks)")
    ax2.legend(fontsize=6, loc="lower right", ncol=3, frameon=False)
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return Path(path)


# --------------------------------------------------------------------------------------
# Theory
# --------------------------------------------------------------------------------------
def plot_theory(
    theory: Dict[str, object], path: str | Path, title: str = "Forgetting identity (Theorem 1)"
) -> Path:
    """Three panels: predicted vs measured, rank bound, sketch tightness."""
    fig, axes = plt.subplots(1, 3, figsize=(10.2, 3.0))

    check = theory.get("identity", [])
    ax = axes[0]
    if check:
        pred = np.array([c["predicted_delta_loss"] for c in check])
        meas = np.array([c["measured_delta_loss"] for c in check])
        ax.scatter(meas, pred, s=26, color=PALETTE[0], zorder=3)
        lo, hi = float(min(pred.min(), meas.min(), 0)), float(max(pred.max(), meas.max(), 1e-6))
        pad = 0.06 * max(hi - lo, 1e-6)
        ax.plot([lo - pad, hi + pad], [lo - pad, hi + pad], "--", color="#888", lw=0.9)
        for c in check:
            ax.annotate(f"task {c['task']}", (c["measured_delta_loss"], c["predicted_delta_loss"]),
                        fontsize=5.5, xytext=(3, 2), textcoords="offset points")
        ax.set_xlabel("measured $\\Delta L$ (held-out)")
        ax.set_ylabel("predicted $\\Delta L$ (ledger)")
        ax.set_title("exactness of the ledger", fontsize=8)

    ax = axes[1]
    rank_curve = theory.get("rank_bound", [])
    if rank_curve:
        ranks = [r["rank"] for r in rank_curve]
        ax.plot(ranks, [r["bound"] for r in rank_curve], "o-", ms=2.5, color=PALETTE[1],
                label="rank-only bound")
        if rank_curve and "geometry_bound" in rank_curve[0]:
            ax.plot(ranks, [r["geometry_bound"] for r in rank_curve], "^-", ms=3.0, color=PALETTE[3],
                    label="angle-aware bound")
        ax.plot(ranks, [r["actual"] for r in rank_curve], "s-", ms=2.5, color=PALETTE[0],
                label="actual interference")
        ax.set_xlabel("truncation rank r")
        ax.set_ylabel("$\\|D\\Sigma^{1/2}\\|_F^2$")
        ax.set_yscale("log")
        ax.legend(fontsize=6, frameon=False)
        ax.set_title("rank / subspace bound", fontsize=8)

    ax = axes[2]
    sketch_curve = theory.get("sketch_tightness", [])
    if sketch_curve:
        ks = [s["k"] for s in sketch_curve]
        ax.plot(ks, [s["exact"] for s in sketch_curve], "o-", ms=2.5, color=PALETTE[0], label="exact")
        ax.plot(ks, [s["bound"] for s in sketch_curve], "s--", ms=2.5, color=PALETTE[1], label="sketch bound")
        ax.set_xlabel("retained eigenpairs k")
        ax.set_ylabel("interference")
        ax.set_xscale("log", base=2)
        ax.legend(fontsize=6, frameon=False)
        ax.set_title("sketch tightness", fontsize=8)

    fig.suptitle(title, fontsize=9.5)
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return Path(path)


# --------------------------------------------------------------------------------------
# Aggregate
# --------------------------------------------------------------------------------------
def make_all_figures(
    run_dirs: Sequence[str | Path],
    out_dir: str | Path,
    summary_rows: Optional[List[Dict[str, object]]] = None,
    theory: Optional[Dict[str, object]] = None,
) -> Dict[str, Path]:
    """Produce the standard figure set from a list of run directories."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    figures: Dict[str, Path] = {}
    run_dirs = [Path(p) for p in run_dirs]

    if summary_rows:
        figures["methods"] = plot_method_bars(summary_rows, out / "fig_methods.png")
        figures["pareto"] = plot_pareto(summary_rows, out / "fig_pareto.png")

    # pick the FABLE run (or the first) for the detailed views
    primary = run_dirs[0]
    for run in run_dirs:
        if "fable" == run.name.split("__")[-1]:
            primary = run
            break
    results = _load_results(primary)
    acc = np.array(results["acc_matrix"], dtype=float)
    task_names = [t["task"] for t in results["tasks"]]
    figures["matrix"] = plot_accuracy_matrix(acc, task_names, out / "fig_accuracy_matrix.png", title=primary.name)
    figures["curves"] = plot_task_curves(acc, task_names, out / "fig_task_curves.png", title=primary.name)
    trace_fig = plot_risk_trace(primary, out / "fig_risk_trace.png")
    if trace_fig is not None:
        figures["trace"] = trace_fig
    if theory:
        figures["theory"] = plot_theory(theory, out / "fig_theory.png")
    return figures
