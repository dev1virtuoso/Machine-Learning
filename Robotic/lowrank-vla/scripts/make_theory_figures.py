"""Standalone theory figures (no sweep required).

Produces `results/fig_spectra.png` and `results/fig_theory_surface.png` from
`results/theory.json`, so the theoretical landscape can be inspected before the
full adaptation sweep has finished.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def main(path: str = "results/theory.json", out: str = "results") -> None:
    data = json.loads(Path(path).read_text())
    out_dir = Path(out)
    out_dir.mkdir(parents=True, exist_ok=True)
    spec = data["spectrum"]
    rps, rls = data["rp_grid"], data["rl_grid"]
    rmse = np.array(data["rmse_pred"])

    fig, ax = plt.subplots(figsize=(5.2, 3.5))
    sN = np.array(spec["sigma_N"])
    sP = np.array(spec["sigma_perp"])
    ax.plot(range(1, len(sN) + 1), sN / max(sN.max(), 1e-12), "o-", label=r"$\sigma(N)$ canonical operator")
    ax.plot(range(1, len(sP) + 1), sP / max(sN.max(), 1e-12), "s--", label=r"$\sigma(M(I-Q))$ LoRA-only residual")
    ax.set_xlabel("index")
    ax.set_ylabel("normalised singular value")
    ax.set_title(f"embodiment energy: {100 * data['energy_perp_frac']:.1f}% outside the canonical row space")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out_dir / "fig_spectra.png", dpi=160, bbox_inches="tight")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(5.2, 3.6))
    im = ax.imshow(rmse.T, origin="lower", aspect="auto", cmap="magma_r")
    ax.set_xticks(range(len(rps)), [str(r) for r in rps])
    ax.set_yticks(range(len(rls)), [str(r) for r in rls])
    ax.set_xlabel("projection rank $r_p$")
    ax.set_ylabel("LoRA rank $r_l$")
    ax.set_title("predicted held-out RMSE (theory)")
    for i, rp in enumerate(rps):
        for j, rl in enumerate(rls):
            ax.text(i, j, f"{rmse[i, j]:.3f}", ha="center", va="center", fontsize=7,
                    color="white" if rmse[i, j] > rmse.max() * 0.55 else "black")
    fig.colorbar(im, ax=ax, fraction=0.046)
    fig.tight_layout()
    fig.savefig(out_dir / "fig_theory_surface.png", dpi=160, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {out_dir/'fig_spectra.png'} and {out_dir/'fig_theory_surface.png'}")


if __name__ == "__main__":
    main(*sys.argv[1:])
