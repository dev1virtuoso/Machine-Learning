"""Theory estimation, frontier analysis and publication figures.

Two artefacts are produced:

``results/theory.json``
    Spectra of the estimated ideal map ``M``, of the canonical-coordinate
    operator ``N`` and of the LoRA-only residual ``M (I-Q)``, plus the
    closed-form bounds evaluated on the sweep grid.

``results/REPORT.md`` + ``results/fig_*.png``
    The measured frontier, the theory overlay and the diagnostic scatter plots.

An important subtlety: the theorems bound the *parameter-space* Frobenius error
``||M - h||_F^2``, while the experiment measures the *data-weighted* error (a
per-dimension RMSE on held-out demonstrations).  ``whiten`` maps one to the
other exactly, using the second moment of the frozen features, so the
comparison below is apples-to-apples rather than a loose analogy.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .config import Config
from .data import EpisodeDataset, load_json, resolve_device, save_json
from .theory.allocation import error_surface, minimal_rl, predicted_floor
from .theory.bounds import (
    approx_error,
    lora_floor,
    rank_lower_bound,
    spectrum_report,
    whiten,
)

__all__ = ["estimate_theory", "analyze_sweep", "extract_features"]


def _load_policy(cfg: Config, ckpt: str | Path, device):
    from .train import build_adapted_policy, get_arm

    arm = get_arm(cfg.data.target_arm)
    policy, _ = build_adapted_policy(ckpt, arm, rp=0, rl=0, scope="head", device=device)
    policy.eval()
    return policy, arm


def extract_features(policy, data: dict, device, batch_size: int = 256):
    """Frozen-backbone features and expert actions for a recorded dataset."""
    import torch
    from torch.utils.data import DataLoader

    ds = EpisodeDataset(data)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False)
    phis, acts = [], []
    with torch.no_grad():
        for batch in loader:
            phi = policy.backbone(
                batch["image"].to(device),
                batch["tokens"].to(device),
                batch["token_mask"].to(device),
                batch["proprio"].to(device),
                batch["target"].to(device),
            )
            phis.append(phi.cpu().numpy())
            acts.append(batch["dq"].numpy())
    return np.concatenate(phis), np.concatenate(acts)


def estimate_theory(cfg: Config, ckpt: str | Path, out_path: str | Path = "results/theory.json") -> dict:
    """Estimate the ideal map ``M`` and all closed-form quantities."""
    import torch

    from .sim.scene import load_episodes
    from .train import get_episodes

    device = resolve_device(cfg.device)
    policy, arm = _load_policy(cfg, ckpt, device)
    data = get_episodes(cfg, arm, "target", cfg.data.n_target, cfg.data.seed_target, cfg.data.dir)
    phi, actions = extract_features(policy, data, device)

    # Augment with the bias column so that the canonical head (weight + bias)
    # is represented exactly in the same linear algebra.
    X = np.concatenate([phi, np.ones((len(phi), 1), dtype=phi.dtype)], axis=1)
    Wc = np.concatenate(
        [
            policy.canonical.weight.detach().cpu().numpy(),
            policy.canonical.bias.detach().cpu().numpy()[:, None],
        ],
        axis=1,
    ).astype(np.float64)

    from .theory.bounds import estimate_ideal_map

    M = estimate_ideal_map(phi, actions, lam=1e-2)
    sigma_phi = (X.T @ X) / len(X)
    M_w, Wc_w = whiten(M, Wc, sigma_phi)

    spec = spectrum_report(M, Wc)
    spec_w = spectrum_report(M_w, Wc_w)

    rp_grid = list(range(0, 7))
    rl_grid = [0, 1, 2, 4, 8, 16]
    weighted = np.array(
        [[approx_error(M_w, Wc_w, rp, rl) for rl in rl_grid] for rp in rp_grid], dtype=np.float64
    )
    unweighted = error_surface(M, Wc, rp_grid, rl_grid)
    lower = np.array(
        [[rank_lower_bound(M_w, rp, rl) for rl in rl_grid] for rp in rp_grid], dtype=np.float64
    )
    floor = predicted_floor(M_w, Wc_w, rl_grid)
    n_action = M.shape[0]

    report = {
        "target_arm": arm.name,
        "n_samples": int(len(phi)),
        "dim_feature": int(Wc.shape[1]),
        "dim_canonical": int(Wc.shape[0]),
        "dim_action": int(n_action),
        "spectrum": spec,
        "spectrum_weighted": spec_w,
        "rp_grid": rp_grid,
        "rl_grid": rl_grid,
        "weighted_error": weighted.tolist(),
        "unweighted_error": unweighted.tolist(),
        "lower_bound": lower.tolist(),
        "floor": floor.tolist(),
        "rmse_pred": np.sqrt(weighted / n_action).tolist(),
        "rmse_lower": np.sqrt(lower / n_action).tolist(),
        "energy_perp_frac": float(spec["energy_perp_frac"]),
        "canonical_head_norm": float(np.linalg.norm(Wc, 2)),
    }
    save_json(out_path, report)
    return report


def _load_sweep(sweep_dir: Path) -> list[dict]:
    path = sweep_dir / "sweep.json"
    if path.exists():
        return load_json(path)
    csv_path = sweep_dir / "sweep.csv"
    if not csv_path.exists():
        raise FileNotFoundError(f"no sweep.json or sweep.csv under {sweep_dir}")
    import csv as _csv

    with open(csv_path, "r", encoding="utf-8") as f:
        rows = list(_csv.DictReader(f))
    for r in rows:
        for k in ("rp", "rl", "params_trainable", "params_projection", "params_head_lora", "params_block_lora"):
            r[k] = int(float(r[k]))
        for k in ("success", "reach", "dist_mean", "zero_shot_success", "val_rmse"):
            r[k] = float(r[k])
    return rows


def _matrices(rows: list[dict]) -> tuple[list[int], list[int], np.ndarray, np.ndarray, np.ndarray]:
    rps = sorted({int(r["rp"]) for r in rows})
    rls = sorted({int(r["rl"]) for r in rows})
    succ = np.full((len(rps), len(rls)), np.nan)
    rmse = np.full((len(rps), len(rls)), np.nan)
    zs = np.full((len(rps), len(rls)), np.nan)
    for r in rows:
        i, j = rps.index(int(r["rp"])), rls.index(int(r["rl"]))
        succ[i, j] = float(r["success"])
        rmse[i, j] = float(r["val_rmse"])
        zs[i, j] = float(r.get("zero_shot_success", np.nan))
    return rps, rls, succ, rmse, zs


def _min_rl(succ: np.ndarray, rps, rls, level: float) -> list[int | None]:
    out: list[int | None] = []
    for i in range(len(rps)):
        found = None
        for j, rl in enumerate(rls):
            if np.isfinite(succ[i, j]) and succ[i, j] >= level:
                found = int(rl)
                break
        out.append(found)
    return out


def _plot_heatmap(ax, mat, rps, rls, title, cmap, fmt="{:.2f}", vmin=None, vmax=None):
    im = ax.imshow(mat, origin="lower", aspect="auto", cmap=cmap, vmin=vmin, vmax=vmax)
    ax.set_xticks(range(len(rps)), [str(r) for r in rps])
    ax.set_yticks(range(len(rls)), [str(r) for r in rls])
    ax.set_xlabel("projection rank $r_p$")
    ax.set_ylabel("LoRA rank $r_l$")
    ax.set_title(title)
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            if np.isfinite(mat[i, j]):
                ax.text(j, i, fmt.format(mat[i, j]), ha="center", va="center",
                        color="white" if (vmax is None or mat[i, j] < 0.6 * (vmax or 1)) else "black",
                        fontsize=8)
    return im


def analyze_sweep(
    cfg: Config, sweep_dir: str | Path, ckpt: str | Path, out_dir: str | Path
) -> dict:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    sweep_dir = Path(sweep_dir)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    rows = _load_sweep(sweep_dir)
    rps, rls, succ, rmse, zs = _matrices(rows)

    theory_path = out / "theory.json"
    if theory_path.exists():
        theory = load_json(theory_path)
    else:
        theory = estimate_theory(cfg, ckpt, theory_path)

    best = float(np.nanmax(succ))
    best_cell = np.unravel_index(np.nanargmax(succ), succ.shape)
    base_success = float(np.nanmax(zs)) if np.isfinite(zs).any() else float("nan")

    # ---- theory-aligned comparison (data-weighted RMSE) -------------------
    pred_rmse = np.array(theory["rmse_pred"])  # [rp, rl] on the theory grid
    pred_lower = np.array(theory["rmse_lower"])
    theo_rps, theo_rls = theory["rp_grid"], theory["rl_grid"]
    pred_cells = {
        (theo_rps[i], theo_rls[j]): pred_rmse[i, j]
        for i in range(len(theo_rps))
        for j in range(len(theo_rls))
    }
    meas, pred, low = [], [], []
    for i, rp in enumerate(rps):
        for j, rl in enumerate(rls):
            if (rp, rl) in pred_cells and np.isfinite(rmse[i, j]):
                meas.append(float(rmse[i, j]))
                pred.append(float(pred_cells[(rp, rl)]))
                low.append(float(pred_lower[theo_rps.index(rp), theo_rls.index(rl)]))
    meas_a, pred_a, low_a = map(np.array, (meas, pred, low))
    valid = (meas_a > 0) & (pred_a > 0)
    log_corr = float(np.corrcoef(np.log(pred_a[valid]), np.log(meas_a[valid]))[0, 1]) if valid.sum() > 2 else float("nan")

    # Calibrate a tolerance from the data: the *worst* (largest) measured RMSE
    # among cells that reach 90% of the best success.  This is the accuracy that
    # is empirically good enough; the predicted frontier is then read off the
    # theory at that tolerance.
    near_best = (succ >= 0.9 * best) & np.isfinite(rmse)
    tol = float(np.nanmax(rmse[near_best])) if near_best.any() else float(np.nanmedian(rmse))
    pred_min = [
        minimal_rl(np.array(theory["rmse_pred"])[theo_rps.index(rp)], theo_rls, tol)
        for rp in rps
    ]
    meas_min80 = _min_rl(succ, rps, rls, 0.80)
    meas_min90 = _min_rl(succ, rps, rls, 0.90)
    meas_minbest = _min_rl(succ, rps, rls, max(0.0, best - 0.05))

    # ---- figures ---------------------------------------------------------
    plt.rcParams.update({"font.size": 9, "axes.grid": False, "figure.dpi": 150})

    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.0))
    im = _plot_heatmap(axes[0], succ, rps, rls, "measured success rate", "viridis", vmin=0, vmax=1)
    fig.colorbar(im, ax=axes[0], fraction=0.046)
    _plot_heatmap(axes[1], np.log10(np.maximum(pred_rmse, 1e-8)), theo_rps, theo_rls,
                  "predicted $\\log_{10}$ RMSE (theory)", "magma_r")
    fig.tight_layout()
    fig.savefig(out / "fig_frontier.png", bbox_inches="tight")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(5.2, 3.6))
    totals = []
    for i, rp in enumerate(rps):
        for j, rl in enumerate(rls):
            if np.isfinite(succ[i, j]):
                totals.append((rp + rl, succ[i, j], rp))
    totals.sort()
    xs = [t[0] for t in totals]
    ys = [t[1] for t in totals]
    ax.scatter(xs, ys, c=[t[2] for t in totals], cmap="viridis", s=38, edgecolor="k", linewidth=0.3)
    ax.set_xlabel("rank budget $r_p + r_l$")
    ax.set_ylabel("success rate")
    ax.set_title("does the rank budget explain the frontier?")
    sm = plt.cm.ScalarMappable(cmap="viridis", norm=plt.Normalize(min(rps), max(rps)))
    fig.colorbar(sm, ax=ax, label="$r_p$")
    fig.tight_layout()
    fig.savefig(out / "fig_rank_budget.png", bbox_inches="tight")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(5.2, 3.6))
    ax.plot(rps, [m if m is not None else np.nan for m in meas_min80], "o-", label="measured, success$\\geq$0.80")
    ax.plot(rps, [m if m is not None else np.nan for m in meas_minbest], "s--", label="measured, within 5 pts of best")
    ax.plot(rps, [m if m is not None else np.nan for m in pred_min], "^-", label=f"theory @ RMSE$\\leq${tol:.3f}")
    ax.set_xlabel("projection rank $r_p$")
    ax.set_ylabel("minimal LoRA rank $r_l$")
    ax.set_title("LoRA rank required vs projection rank")
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(out / "fig_min_lora.png", bbox_inches="tight")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(5.0, 4.0))
    ax.scatter(pred_a, meas_a, s=30, c="tab:blue", label="measured vs predicted")
    lim = [min(pred_a.min(), meas_a.min()) * 0.8, max(pred_a.max(), meas_a.max()) * 1.2]
    ax.plot(lim, lim, "k--", lw=1, label="identity")
    ax.scatter(low_a, meas_a, s=16, c="tab:orange", marker="x", label="rank lower bound")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("theory RMSE (data-weighted)")
    ax.set_ylabel("measured action RMSE")
    ax.set_title(f"theory vs measurement (log-log corr={log_corr:.2f})")
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(out / "fig_theory_scatter.png", bbox_inches="tight")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(5.2, 3.6))
    sN = np.array(theory["spectrum"]["sigma_N"])
    sP = np.array(theory["spectrum"]["sigma_perp"])
    ax.plot(np.arange(1, len(sN) + 1), sN / max(sN.max(), 1e-12), "o-", label="$\\sigma(N)$: canonical operator")
    if sP.size:
        ax.plot(np.arange(1, len(sP) + 1), sP / max(sN.max(), 1e-12), "s--",
                label="$\\sigma(M(I-Q))$: LoRA-only residual")
    ax.set_xlabel("index")
    ax.set_ylabel("normalised singular value")
    ax.set_title("where the embodiment energy lives")
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(out / "fig_spectra.png", bbox_inches="tight")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(5.4, 3.8))
    params = [r["params_trainable"] for r in rows]
    ax.scatter(params, [r["success"] for r in rows], s=30, c=[r["rp"] for r in rows], cmap="viridis")
    ax.set_xscale("symlog", linthresh=100)
    ax.set_xlabel("trainable parameters")
    ax.set_ylabel("success rate")
    ax.set_title("success vs adapter size")
    fig.tight_layout()
    fig.savefig(out / "fig_params.png", bbox_inches="tight")
    plt.close(fig)

    # ---- report ----------------------------------------------------------
    lines = []
    lines.append("# Experimental report (generated)\n")
    lines.append(
        f"Source embodiment: **{cfg.data.source_arm}** &rarr; target embodiment: **{cfg.data.target_arm}**. "
        f"Target demonstrations: **{cfg.data.n_target} episodes**. "
        f"Best success: **{best:.3f}** at `(r_p, r_l) = ({rps[best_cell[0]]}, {rls[best_cell[1]]})`; "
        f"best zero-shot projection: **{base_success:.3f}**.\n"
    )
    lines.append("## Frontier (success rate)\n")
    header = "| $r_p$ \\ $r_l$ | " + " | ".join(str(r) for r in rls) + " |"
    lines.append(header)
    lines.append("|" + "---|" * (len(rls) + 1))
    for i, rp in enumerate(rps):
        cells = " | ".join(f"{succ[i, j]:.2f}" if np.isfinite(succ[i, j]) else "-" for j in range(len(rls)))
        lines.append(f"| **{rp}** | {cells} |")
    lines.append("")
    lines.append("## Minimal LoRA rank per projection rank\n")
    lines.append("| $r_p$ | measured @0.80 | measured @0.90 | within 5 pts of best | theory @ calibrated RMSE |")
    lines.append("|---|---|---|---|---|")
    for i, rp in enumerate(rps):
        lines.append(
            f"| {rp} | {meas_min80[i]} | {meas_min90[i]} | {meas_minbest[i]} | {pred_min[i]} |"
        )
    lines.append("")
    lines.append("## Theory vs measurement\n")
    lines.append(f"- log-log correlation between predicted and measured action RMSE: **{log_corr:.3f}**")
    lines.append(
        f"- estimated rank at 99% energy: `rank(M) = {theory['spectrum']['rank_M_99']}`, "
        f"`rank(N) = {theory['spectrum']['rank_N_99']}`, "
        f"`rank(M(I-Q)) = {theory['spectrum']['rank_perp_99']}`"
    )
    lines.append(
        f"- energy outside the canonical row space (projection-irreducible): "
        f"**{100 * theory['energy_perp_frac']:.1f}%**"
    )
    lines.append(
        f"- predicted LoRA floor (RMSE at $r_p\\to\\infty$): "
        + ", ".join(f"$r_l$={rl}: {np.sqrt(theory['floor'][j] / theory['dim_action']):.4f}"
                    for j, rl in enumerate(theory["rl_grid"]))
    )
    lines.append("")
    lines.append("## Figures\n")
    lines.append("![frontier](fig_frontier.png)\n")
    lines.append("![rank budget](fig_rank_budget.png)\n")
    lines.append("![min lora](fig_min_lora.png)\n")
    lines.append("![theory scatter](fig_theory_scatter.png)\n")
    lines.append("![spectra](fig_spectra.png)\n")
    lines.append("![params](fig_params.png)\n")
    (out / "REPORT.md").write_text("\n".join(lines), encoding="utf-8")

    summary = {
        "best_success": best,
        "best_cell": {"rp": rps[best_cell[0]], "rl": rls[best_cell[1]]},
        "zero_shot_best": base_success,
        "min_rl_080": dict(zip(map(str, rps), meas_min80)),
        "min_rl_best": dict(zip(map(str, rps), meas_minbest)),
        "theory_min_rl": dict(zip(map(str, rps), pred_min)),
        "theory_tolerance_rmse": tol,
        "loglog_corr": log_corr,
        "energy_perp_frac": theory["energy_perp_frac"],
        "figures": sorted(str(p.name) for p in out.glob("fig_*.png")),
    }
    save_json(out / "analysis.json", summary)
    return summary
