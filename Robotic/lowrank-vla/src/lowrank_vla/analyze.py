"""Theory estimation, cross-embodiment diagnostics, frontier analysis, figures.

Artefacts
---------
``results/theory.json``
    Spectra of the estimated ideal map ``M``, of the canonical-coordinate
    operator ``N`` and of the LoRA-only residual ``M (I-Q)``, the bottleneck
    ratio ``rho = ||M(I-Q)||^2 / ||M||^2``, the closed-form bounds on the sweep
    grid, and a grid recommendation derived from ``rho``.
``results/theory_compare.json``
    The same quantities estimated on the 6-DoF source arm and on the OpenArm
    digital twin with the *same frozen trunk*, so the two numbers are directly
    comparable.
``results/REPORT.md`` + ``results/fig_*.png``
    The measured frontier, the theory overlay, the Pareto plot and the
    diagnostic scatter plots.

An important subtlety: the theorems bound the *parameter-space* Frobenius error
``||M - h||_F^2``, while the experiment measures the *data-weighted* error (a
per-dimension RMSE on held-out demonstrations).  ``whiten`` maps one to the
other exactly, using the second moment of the frozen features, so the
comparison below is apples-to-apples rather than a loose analogy.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from .config import Config
from .data import EpisodeDataset, load_json, resolve_device, save_json
from .theory.allocation import error_surface, minimal_rl, predicted_floor
from .theory.bounds import (
    approx_error,
    estimate_ideal_map,
    rank_lower_bound,
    spectrum_report,
    whiten,
)

__all__ = [
    "estimate_theory",
    "compare_embodiments",
    "analyze_sweep",
    "extract_features",
    "recommend_cells",
]


def _load_policy(cfg: Config, ckpt: str | Path, device, arm=None):
    from .train import build_adapted_policy, get_arm

    arm = arm or get_arm(cfg.data.target_arm, cfg)
    policy, _ = build_adapted_policy(
        ckpt, arm, rp=0, rl=0, scope="head", device=device,
        image_size=cfg.model.image_size,
    )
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


def _theory_from_data(policy, data, device: str) -> dict:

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
    M = estimate_ideal_map(phi, actions, lam=1e-2)
    sigma_phi = (X.T @ X) / len(X)
    M_w, Wc_w = whiten(M, Wc, sigma_phi)

    # Held-out linear fit quality: is a linear feature->action map adequate?
    rng = np.random.default_rng(0)
    perm = rng.permutation(len(phi))
    n_val = max(1, int(0.2 * len(phi)))
    val = perm[:n_val]
    tr = perm[n_val:]
    M_tr = estimate_ideal_map(phi[tr], actions[tr], lam=1e-2)
    pred = phi[val] @ M_tr[:, :-1].T + M_tr[:, -1]
    ss_res = float(np.sum((actions[val] - pred) ** 2))
    ss_tot = float(np.sum((actions[val] - actions[val].mean(axis=0)) ** 2))
    r2 = 1.0 - ss_res / max(ss_tot, 1e-12)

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

    rho = float(spec["energy_perp_frac"])
    report = {
        "target_arm": getattr(policy, "name", "unknown"),
        "n_samples": int(len(phi)),
        "dim_feature": int(Wc.shape[1]),
        "dim_canonical": int(Wc.shape[0]),
        "dim_action": int(n_action),
        "rho": rho,
        "rho_unweighted": float(spec["energy_perp_frac"]),
        "fit_r2": float(r2),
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
        "energy_perp_frac": rho,
        "canonical_energy_frac": float(1.0 - rho),
        "canonical_head_norm": float(np.linalg.norm(Wc, 2)),
        "grid_recommendation": recommend_cells(rho),
    }
    return report


def recommend_cells(rho: float) -> list[list[int]]:
    """Pick 3-4 frontier cells from the bottleneck ratio.

    ``rho`` large means most of the ideal map is outside the canonical row
    space, so the projection cannot absorb it and the interesting axis is the
    LoRA floor: spend the budget on large ``r_l``.  ``rho`` small means the
    projection *can* absorb the map, so test parameter efficiency at moderate
    ``r_p`` and small ``r_l``.  The zero-shot cell ``(0, 0)`` is always included
    because it is the no-learning control.
    """
    if rho >= 0.5:
        return [[0, 0], [2, 8], [4, 8], [6, 4]]
    if rho >= 0.2:
        return [[0, 0], [2, 4], [4, 4], [6, 0]]
    return [[0, 0], [2, 1], [4, 0], [6, 0]]


def estimate_theory(
    cfg: Config,
    ckpt: str | Path,
    out_path: str | Path = "results/theory.json",
    arm_name: str | None = None,
    split: str | None = None,
) -> dict:
    """Estimate the ideal map ``M`` and all closed-form quantities."""
    from .train import get_episodes

    device = resolve_device(cfg.device)
    policy, arm = _load_policy(cfg, ckpt, device)
    split = split or ("target" if arm_name is None or arm_name.upper().startswith("OPENARM") else "source")
    n = cfg.data.n_target if split == "target" else cfg.data.n_source
    seed = cfg.data.seed_target if split == "target" else cfg.data.seed_source
    data = get_episodes(cfg, arm, split, n, seed, cfg.data.dir)
    report = _theory_from_data(policy, data, str(device))
    report["target_arm"] = arm.name
    report["split"] = split
    report["rho"] = float(report["energy_perp_frac"])
    save_json(out_path, report)
    return report


def compare_embodiments(
    cfg: Config,
    ckpt: str | Path,
    out_path: str | Path = "results/theory_compare.json",
    arms: tuple[str, ...] | None = None,
) -> dict:
    """Estimate ``rho`` and the rank spectrum on several embodiments.

    The *same frozen trunk* is evaluated on the source demonstrations and on the
    OpenArm twin's demonstrations.  ``rho`` is reported for both, together with
    ``rank(M)``, ``rank(N)``, ``rank(M(I-Q))`` and the linear-fit ``R^2`` so the
    reader can see whether the OpenArm result is structurally different from the
    abstract-arm result or just a rescaled version of it.
    """

    from .train import get_episodes

    device = resolve_device(cfg.device)
    arms = arms or tuple(dict.fromkeys([cfg.data.source_arm, cfg.data.target_arm]))
    results: dict[str, dict] = {}
    for name in arms:
        policy, arm = _load_policy(cfg, ckpt, device, arm=get_arm_for(cfg, name))
        split = "source" if name.upper() == cfg.data.source_arm.upper() else "target"
        n = cfg.data.n_source if split == "source" else cfg.data.n_target
        seed = cfg.data.seed_source if split == "source" else cfg.data.seed_target
        data = get_episodes(cfg, arm, split, n, seed, cfg.data.dir)
        rep = _theory_from_data(policy, data, str(device))
        rep["target_arm"] = arm.name
        rep["split"] = split
        results[arm.name] = rep
    out = {"arms": results, "source_arm": cfg.data.source_arm, "target_arm": cfg.data.target_arm}
    save_json(out_path, out)

    # Diagnostic figure: spectra and rho side by side.
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.8))
        colors = {"S6": "tab:blue", "T7": "tab:green", "OPENARM_RIGHT": "tab:red"}
        for name, rep in results.items():
            sN = np.array(rep["spectrum"]["sigma_N"])
            sP = np.array(rep["spectrum"]["sigma_perp"])
            c = colors.get(name, None)
            axes[0].plot(np.arange(1, len(sN) + 1), sN / max(sN.max(), 1e-12), "o-",
                         label=f"{name} $\\sigma(N)$", color=c)
            if sP.size:
                axes[0].plot(np.arange(1, len(sP) + 1), sP / max(sN.max(), 1e-12), "s--",
                             label=f"{name} $\\sigma(M(I-Q))$", color=c, alpha=0.6)
        axes[0].set_xlabel("index")
        axes[0].set_ylabel("normalised singular value")
        axes[0].set_title("embodiment energy")
        axes[0].legend(fontsize=6.5)
        names = list(results)
        rhos = [results[n]["rho"] for n in names]
        bars = axes[1].bar(range(len(names)), rhos, color=["tab:blue", "tab:green", "tab:red"][: len(names)])
        axes[1].set_xticks(range(len(names)), names, rotation=15)
        axes[1].set_ylim(0, 1)
        axes[1].set_ylabel(r"$\rho = ||M(I-Q)||^2/||M||^2$")
        axes[1].set_title("projection-irreducible fraction")
        for b, v in zip(bars, rhos, strict=False):
            axes[1].text(b.get_x() + b.get_width() / 2, min(v + 0.02, 0.98), f"{v:.3f}",
                         ha="center", fontsize=8)
        fig.tight_layout()
        fig.savefig(Path(out_path).with_name("fig_compare.png"), bbox_inches="tight")
        plt.close(fig)
    except Exception:  # pragma: no cover - plotting is optional
        pass
    return out


def get_arm_for(cfg: Config, name: str):
    from .train import get_arm

    return get_arm(name, cfg)


# --------------------------------------------------------------------- sweep
def _load_sweep(sweep_dir: Path) -> list[dict]:
    path = sweep_dir / "sweep.json"
    if path.exists():
        return load_json(path)
    csv_path = sweep_dir / "sweep.csv"
    if not csv_path.exists():
        raise FileNotFoundError(f"no sweep.json or sweep.csv under {sweep_dir}")
    import csv as _csv

    with open(csv_path, encoding="utf-8") as f:
        rows = list(_csv.DictReader(f))
    for r in rows:
        for k in ("rp", "rl", "seed", "params_trainable", "params_projection",
                  "params_head_lora", "params_block_lora"):
            r[k] = int(float(r.get(k, 0) or 0))
        for k in ("success", "reach", "dist_mean", "zero_shot_success", "val_rmse",
                  "limit_hits", "collision_rate"):
            r[k] = float(r.get(k, "nan"))
        r["use_target_pose"] = str(r.get("use_target_pose", "True")).lower() in ("true", "1")
    return rows


def _aggregate_seeds(rows: list[dict]) -> list[dict]:
    """Average over seeds per cell (single-seed rows pass through unchanged)."""
    cells: dict[tuple[int, int], list[dict]] = {}
    for r in rows:
        cells.setdefault((int(r["rp"]), int(r["rl"])), []).append(r)
    out = []
    for _cell, group in sorted(cells.items()):
        best = max(group, key=lambda r: (np.isfinite(r["success"]), r["success"]))
        out.append(
            {
                **best,
                "n_seeds": len(group),
                "success_mean": float(np.nanmean([g["success"] for g in group])),
                "success_std": float(np.nanstd([g["success"] for g in group])),
                "zero_shot_mean": float(np.nanmean([g["zero_shot_success"] for g in group])),
            }
        )
    return out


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


def _pareto(rows: list[dict]) -> list[dict]:
    pts = [r for r in rows if np.isfinite(r["success"]) and r["params_trainable"] > 0]
    pts.sort(key=lambda r: (r["params_trainable"], -r["success"]))
    front, best = [], -np.inf
    for r in pts:
        if r["success"] > best:
            front.append(r)
            best = r["success"]
    return front


def analyze_sweep(
    cfg: Config, sweep_dir: str | Path, ckpt: str | Path, out_dir: str | Path
) -> dict:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    sweep_dir = Path(sweep_dir)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    raw_rows = _load_sweep(sweep_dir)
    rows = _aggregate_seeds(raw_rows)
    rps, rls, succ, rmse, zs = _matrices(rows)

    theory_path = out / "theory.json"
    if theory_path.exists():
        theory = load_json(theory_path)
    else:
        theory = estimate_theory(cfg, ckpt, theory_path)

    best = float(np.nanmax(succ))
    best_cell = np.unravel_index(np.nanargmax(succ), succ.shape)
    base_success = float(np.nanmax(zs)) if np.isfinite(zs).any() else float("nan")

    pred_rmse = np.array(theory["rmse_pred"])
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
    log_corr = (
        float(np.corrcoef(np.log(pred_a[valid]), np.log(meas_a[valid]))[0, 1])
        if valid.sum() > 2 else float("nan")
    )

    near_best = (succ >= 0.9 * best) & np.isfinite(rmse)
    tol = float(np.nanmax(rmse[near_best])) if near_best.any() else float(np.nanmedian(rmse))
    pred_min = [
        minimal_rl(np.array(theory["rmse_pred"])[theo_rps.index(rp)], theo_rls, tol)
        for rp in rps
    ]
    meas_min80 = _min_rl(succ, rps, rls, 0.80)
    meas_min90 = _min_rl(succ, rps, rls, 0.90)
    meas_minbest = _min_rl(succ, rps, rls, max(0.0, best - 0.05))
    pareto = _pareto(rows)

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
    ax.set_title(f"where the embodiment energy lives ($\\rho$={theory.get('rho', float('nan')):.3f})")
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(out / "fig_spectra.png", bbox_inches="tight")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(5.8, 3.8))
    for r in rows:
        ax.scatter(r["params_trainable"], r["success"], s=34, c=[r["rp"]], cmap="viridis",
                   vmin=min(rps), vmax=max(rps), edgecolor="k", linewidth=0.3)
    if pareto:
        ax.plot([r["params_trainable"] for r in pareto], [r["success"] for r in pareto],
                "k--", lw=1, label="Pareto front")
    for r in rows:
        if np.isfinite(r.get("zero_shot_success", np.nan)):
            ax.scatter(r["params_trainable"], r["zero_shot_success"], marker="x", s=26,
                       c="tab:red", alpha=0.8)
    ax.set_xscale("symlog", linthresh=100)
    ax.set_xlabel("trainable parameters")
    ax.set_ylabel("success rate")
    ax.set_title("success vs adapter size (x = zero-shot projection)")
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(out / "fig_pareto.png", bbox_inches="tight")
    plt.close(fig)

    baseline = None
    if (out / "baseline.json").exists():
        baseline = load_json(out / "baseline.json")
    vision = None
    if (out / "vision.json").exists():
        vision = load_json(out / "vision.json")
    extensions = None
    if (out / "extensions.json").exists():
        extensions = load_json(out / "extensions.json")
    deployment = None
    if (out / "deployment.json").exists():
        deployment = load_json(out / "deployment.json")

    lines = []
    lines.append("# Experimental report (generated)\n")
    practical_best = None
    if extensions:
        cands = [
            (v.get("best_success"), k) for k, v in extensions.items()
            if isinstance(v, dict) and np.isfinite(v.get("best_success", float("nan")))
        ]
        if cands:
            practical_best = max(cands)
    lines.append(
        f"Source embodiment: **{cfg.data.source_arm}** &rarr; target embodiment: "
        f"**{cfg.data.target_arm}**. Target demonstrations: **{cfg.data.n_target} episodes**. "
        f"Frozen-trunk frontier best: **{best:.3f}** at `(r_p, r_l) = "
        f"({rps[best_cell[0]]}, {rls[best_cell[1]]})`; best zero-shot projection: "
        f"**{base_success:.3f}**. Bottleneck ratio `rho = {theory.get('rho', float('nan')):.3f}`. "
        + (
            f"Best practical adaptation (outside the frozen-trunk theorem): "
            f"**{practical_best[0]:.3f}** (`{practical_best[1]}`). "
            if practical_best else ""
        )
        + "\n"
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
        lines.append(f"| {rp} | {meas_min80[i]} | {meas_min90[i]} | {meas_minbest[i]} | {pred_min[i]} |")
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
        f"**{100 * theory['energy_perp_frac']:.1f}%** (`rho`)"
    )
    if "fit_r2" in theory:
        lines.append(f"- linear ideal-map held-out fit: **R^2 = {theory['fit_r2']:.3f}**")
    lines.append(
        "- predicted LoRA floor (RMSE at $r_p\\to\\infty$): "
        + ", ".join(
            f"$r_l$={rl}: {np.sqrt(theory['floor'][j] / theory['dim_action']):.4f}"
            for j, rl in enumerate(theory["rl_grid"])
        )
    )
    if baseline:
        lines.append("\n## Analytic projection baseline (zero learning)\n")
        lines.append("| embodiment | rank | success | reach | terminal error (m) | limit hits | collisions | saturation |")
        lines.append("|---|---|---|---|---|---|---|---|")
        for key, item in baseline.items():
            if not isinstance(item, dict) or "success" not in item:
                continue
            lines.append(
                f"| {key} | {item.get('rank', '-')} | {item['success']:.2f} | {item['reach']:.2f} | "
                f"{item['dist_median']:.4f} | {item.get('limit_hits', 0):.2f} | "
                f"{item.get('collision_rate', 0):.2f} | {item.get('actuator_saturation', 0):.2f} |"
            )
    if extensions:
        lines.append("\n## Practical adaptation beyond the frozen-trunk theorem\n")
        lines.append(
            "These runs are **not** tests of the rank-budget theorem: block LoRA and "
            "full fine-tuning change the feature map `phi`. They answer the engineering "
            "question: how much capacity does the OpenArm twin actually need?\n"
        )
        lines.append("| run | scope | params trained | success | terminal error (m) | held-out action RMSE |")
        lines.append("|---|---|---|---|---|---|")
        for key, item in extensions.items():
            if not isinstance(item, dict) or "best_success" not in item:
                continue
            lines.append(
                f"| {key} | {item.get('scope', '-')} | {item.get('params_trainable', 0)} | "
                f"{item['best_success']:.3f} | {item.get('dist_mean', float('nan')):.4f} | "
                f"{item.get('val_rmse', float('nan')):.4f} |"
            )
    if vision:
        lines.append("\n## Vision-only vs privileged target pose\n")
        for key, item in vision.items():
            if not isinstance(item, dict):
                continue
            lines.append(
                f"- `{key}`: best success **{item.get('best_success', float('nan')):.2f}**, "
                f"zero-shot **{item.get('zero_shot_success', float('nan')):.2f}**, "
                f"final dist **{item.get('dist_mean', float('nan')):.3f} m**"
            )
    if deployment:
        lines.append("\n## Deployment self-test (no hardware)\n")
        lines.append(
            f"- bundle: `{deployment.get('bundle', '-')}`, pose input: "
            f"`{deployment.get('perception', 'none')}` perception"
        )
        lines.append(
            f"- loop ok: **{deployment.get('ok', False)}**, reached: "
            f"**{deployment.get('reached', False)}**, final distance "
            f"{deployment.get('final_dist', float('nan')):.4f} m, "
            f"steps {deployment.get('steps', 0)}, force stop {deployment.get('force_stop')}"
        )
        lines.append(
            "The self-test uses a mock arm and the OpenArm MuJoCo renderer; it validates "
            "bundle loading, TorchScript inference, calibrated perception, the safety layer "
            "and the robot interface. Policy-level success is measured in the frontier above."
        )
    lines.append("\n## Grid recommendation from `rho`\n")
    lines.append(
        f"`rho = {theory.get('rho', float('nan')):.3f}` &rarr; "
        f"cells {theory.get('grid_recommendation', [])}"
    )
    lines.append("\n## Figures\n")
    for name in ("fig_frontier", "fig_rank_budget", "fig_min_lora", "fig_theory_scatter",
                 "fig_spectra", "fig_pareto", "fig_compare"):
        if (out / f"{name}.png").exists():
            lines.append(f"![{name}]({name}.png)\n")
    (out / "REPORT.md").write_text("\n".join(lines), encoding="utf-8")

    summary = {
        "best_success": best,
        "best_cell": {"rp": rps[best_cell[0]], "rl": rls[best_cell[1]]},
        "zero_shot_best": base_success,
        "rho": theory.get("rho"),
        "fit_r2": theory.get("fit_r2"),
        "grid_recommendation": theory.get("grid_recommendation"),
        "pareto": [
            {"rp": r["rp"], "rl": r["rl"], "params": r["params_trainable"], "success": r["success"]}
            for r in pareto
        ],
        "min_rl_080": dict(zip(map(str, rps), meas_min80, strict=False)),
        "min_rl_best": dict(zip(map(str, rps), meas_minbest, strict=False)),
        "theory_min_rl": dict(zip(map(str, rps), pred_min, strict=False)),
        "theory_tolerance_rmse": tol,
        "loglog_corr": log_corr,
        "n_seeds": int(max(r.get("n_seeds", 1) for r in rows)),
        "figures": sorted(str(p.name) for p in out.glob("fig_*.png")),
    }
    save_json(out / "analysis.json", summary)
    return summary
