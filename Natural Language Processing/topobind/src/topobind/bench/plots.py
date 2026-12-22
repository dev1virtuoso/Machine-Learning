"""Plots for benchmark reports (headless, matplotlib Agg backend)."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # headless: never require a display
import matplotlib.pyplot as plt  # noqa: E402

from .runner import BenchReport  # noqa: E402

_STYLE = {
    "topobind": dict(marker="o", linewidth=2.2, color="#1f77b4", label="TopoBind (exact)"),
    "bounded_window": dict(marker="s", linewidth=1.6, color="#7f7f7f", label="Bounded window (ablation)"),
    "transformer": dict(marker="^", linewidth=1.8, color="#d62728", label="Transformer"),
    "lstm": dict(marker="v", linewidth=1.8, color="#ff7f0e", label="LSTM"),
}


def _save(fig: plt.Figure, path: str | Path) -> Path:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(target, dpi=160)
    plt.close(fig)
    return target


def plot_accuracy_vs_length(report: BenchReport, path: str | Path) -> Path:
    """Accuracy vs number of irrelevant statements (log x)."""
    rows = report.axis_rows("distractors")
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    for system, points in rows.items():
        xs = sorted(points)
        ys = [points[x].accuracy * 100 for x in xs]
        style = _STYLE.get(system, dict(marker="x", label=system))
        ax.plot([max(1, x) for x in xs], ys, **style)
    ax.set_xscale("log")
    ax.set_xlabel("number of irrelevant statements (distractors)")
    ax.set_ylabel("exact match (%)")
    ax.set_ylim(0, 105)
    ax.grid(alpha=0.3, which="both")
    ax.legend(fontsize=8)
    ax.set_title("Accuracy under context-length extrapolation")
    return _save(fig, path)


def plot_accuracy_vs_noise(report: BenchReport, path: str | Path) -> Path:
    """Accuracy vs token misread probability."""
    rows = report.axis_rows("noise")
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    for system, points in rows.items():
        xs = sorted(points)
        ys = [points[x].accuracy * 100 for x in xs]
        style = _STYLE.get(system, dict(marker="x", label=system))
        ax.plot(xs, ys, **style)
    ax.set_xlabel("per-token misread probability p")
    ax.set_ylabel("exact match (%)")
    ax.set_ylim(0, 105)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    ax.set_title("Semantic noise robustness")
    return _save(fig, path)


def plot_latency(report: BenchReport, path: str | Path) -> Path:
    """Latency per example on the largest evaluated length."""
    rows = report.axis_rows("distractors")
    systems = []
    latencies = []
    for system, points in rows.items():
        if not points:
            continue
        biggest = max(points)
        systems.append(system)
        latencies.append(points[biggest].latency_ms_per_example)
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    colors = [_STYLE.get(s, {}).get("color", "#555555") for s in systems]
    ax.bar(systems, latencies, color=colors)
    ax.set_ylabel("latency per example (ms)")
    ax.set_title("Compute cost at the largest evaluated context")
    ax.grid(alpha=0.3, axis="y")
    return _save(fig, path)


def plot_readout_radius(curve: list[dict[str, float]], path: str | Path) -> Path:
    """Accuracy and per-symbol flip probability vs continuous perturbation scale."""
    sigmas = [row["sigma"] for row in curve]
    accuracy = [row["accuracy"] * 100 for row in curve]
    flips = [row["p_flip"] * 100 for row in curve]
    fig, ax1 = plt.subplots(figsize=(7.2, 4.2))
    ax1.plot(sigmas, accuracy, marker="o", color="#1f77b4", label="exact engine accuracy")
    ax1.set_xlabel("continuous perturbation scale sigma")
    ax1.set_ylabel("exact match (%)", color="#1f77b4")
    ax1.set_ylim(0, 105)
    ax1.grid(alpha=0.3)
    ax2 = ax1.twinx()
    ax2.plot(sigmas, flips, marker="s", linestyle="--", color="#d62728", label="per-symbol flip p")
    ax2.set_ylabel("symbol flip probability (%)", color="#d62728")
    lines = ax1.get_lines() + ax2.get_lines()
    ax1.legend(lines, [line.get_label() for line in lines], fontsize=8)
    ax1.set_title("Locally-constant readout: protection radius before the transition")
    return _save(fig, path)
