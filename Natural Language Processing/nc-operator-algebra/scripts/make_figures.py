"""Generate the figures used in the README and docs from sweep summaries.

Usage:
    python scripts/make_figures.py results/perm_s3/summary.json docs/assets/sample_efficiency.png
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

STYLE = {
    "bag": ("bag of words", "o", "#888888"),
    "sum": ("commutative sum", "s", "#bb7744"),
    "transformer": ("Transformer", "^", "#4477aa"),
    "gru": ("GRU", "v", "#66aa99"),
    "nc": ("NC ordered product (M3)", "D", "#cc3366"),
    "nc_s3": ("NC structured R[S3]", "*", "#aa22aa"),
}


def main(summary_path: str, out_path: str) -> None:
    summary = json.loads(Path(summary_path).read_text())
    rows = summary["rows"]
    variants = [r for r in rows if r["variant"] in STYLE]
    sizes = sorted({r["n_train_per_class"] for r in variants})

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
    for ax, metric, title in [
        (axes[0], "iid_accuracy", "In-distribution (lengths 2-5)"),
        (axes[1], "ood_accuracy", "Out-of-distribution (lengths 8-16)"),
    ]:
        for name, (label, marker, color) in STYLE.items():
            series = [r for r in variants if r["variant"] == name]
            series.sort(key=lambda r: r["n_train_per_class"])
            if not series:
                continue
            xs = [r["n_train_per_class"] for r in series]
            ys = [r[f"{metric}_mean"] for r in series]
            errs = [r[f"{metric}_std"] for r in series]
            ax.errorbar(
                xs,
                ys,
                yerr=errs,
                label=label,
                marker=marker,
                color=color,
                lw=1.7,
                ms=5,
                capsize=2,
            )
        ax.set_xscale("log", base=2)
        ax.set_xlabel("training examples per class")
        ax.set_title(title)
        ax.grid(alpha=0.25)
        ax.set_ylim(0, 1.02)
    axes[0].set_ylabel("accuracy")
    axes[0].axhline(1 / 6, color="black", ls=":", lw=1)
    axes[0].annotate("chance (1/6)", (sizes[0], 1 / 6 + 0.02), fontsize=8)
    axes[1].axhline(1 / 3, color="black", ls=":", lw=1)
    axes[1].annotate("commutative ceiling -> 1/3", (sizes[0], 1 / 3 + 0.02), fontsize=8)
    axes[1].legend(fontsize=8, loc="upper left", frameon=False)
    fig.suptitle(
        "S3 order task: only non-commutative composition generalizes to longer phrases",
        fontsize=10,
    )
    fig.tight_layout()
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=170, bbox_inches="tight")
    print(f"wrote {out_path}")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit(__doc__)
    main(sys.argv[1], sys.argv[2])
