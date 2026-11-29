"""Build the markdown results report and its figures from ``results.json``.

The report is intentionally generated from artifacts only: every number in it
comes from a JSON file produced by ``pdl-openarm sim-check|eval|synthetic``.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np

LABELS = {
    "task_only": "Frozen + task only (baseline)",
    "pdl_posthoc": "PDL post-hoc (frozen encoder)",
    "pdl_full": "PDL full (encoder + directions)",
    "pdl_null": "PDL full + cross-context pairs",
    "pdl_full_rank": "PDL full, rank loss (Tier 3)",
    "oracle": "Supervised oracle (absolute labels)",
    "force_inject": "Modality injection (force input)",
}


def _fmt(value, digits: int = 3) -> str:
    if value is None:
        return "--"
    if isinstance(value, float):
        if not np.isfinite(value):
            return "--"
        return f"{value:.{digits}f}"
    return str(value)


def load_results(results_dir: str | Path) -> dict:
    path = Path(results_dir) / "results.json"
    if not path.exists():
        raise FileNotFoundError(f"{path} not found; run `pdl-openarm eval` first")
    return json.loads(path.read_text(encoding="utf-8"))


def _bar_figure(results: dict, out: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    names = [n for n, r in results.items() if "probe" in r]
    if not names:
        return
    r2 = [results[n]["probe"]["r2_log"] for n in names]
    lo = [max(0.0, results[n]["probe"]["r2_log"] - results[n]["probe"]["ci_lo"]) for n in names]
    hi = [max(0.0, results[n]["probe"]["ci_hi"] - results[n]["probe"]["r2_log"]) for n in names]
    fig, ax = plt.subplots(figsize=(8.0, 3.6), dpi=160)
    colors = ["#9aa5b1" if n == "task_only" else "#2b7cd3" for n in names]
    ax.bar(range(len(names)), r2, yerr=[lo, hi], color=colors, capsize=3)
    ax.set_xticks(range(len(names)))
    ax.set_xticklabels([LABELS.get(n, n) for n in names], rotation=18, ha="right", fontsize=8)
    ax.set_ylabel(r"$R^2_{\log}$ (held-out templates)")
    ax.set_title("Force-magnitude decodability of the latent representation")
    ax.grid(axis="y", alpha=0.25)
    ax.set_ylim(min(0.0, min(r2) - 0.1), 1.0)
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


def _extrapolation_figure(results: dict, out: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    candidates = [n for n, r in results.items() if r.get("extrapolation", {}).get("curve")]
    if not candidates:
        return
    chosen = []
    for preferred in ("task_only", "pdl_full"):
        if preferred in candidates:
            chosen.append(preferred)
    for n in candidates:
        if n not in chosen and len(chosen) < 2:
            chosen.append(n)
    fig, axes = plt.subplots(1, len(chosen), figsize=(4.6 * len(chosen), 3.8), dpi=160, squeeze=False)
    for ax, name in zip(axes[0], chosen):
        curve = results[name]["extrapolation"]["curve"]
        ax.scatter(curve["s_in"], curve["pred_in"], s=6, alpha=0.45, label="in range")
        ax.scatter(curve["s_out"], curve["pred_out"], s=8, alpha=0.7, color="#d1495b", label="out of range")
        lims = [min(curve["s_in"] + curve["s_out"]), max(curve["s_in"] + curve["s_out"])]
        ax.plot(lims, lims, "k--", lw=0.8, alpha=0.6)
        ax.set_title(LABELS.get(name, name), fontsize=9)
        ax.set_xlabel(r"true $\ln F$")
        ax.set_ylabel(r"probe $\hat{s}$")
        ax.legend(fontsize=7, loc="upper left")
        ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


def _projection_scatter(results: dict, out: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    names = [n for n in ("task_only", "pdl_full") if results.get(n, {}).get("scatter")]
    if not names:
        return
    fig, axes = plt.subplots(1, len(names), figsize=(4.4 * len(names), 3.6), dpi=160, squeeze=False)
    for ax, name in zip(axes[0], names):
        sc = results[name]["scatter"]
        ax.scatter(sc["log_force"], sc["projection"], s=6, alpha=0.5, color="#2b7cd3")
        ax.set_xlabel(r"$\ln F$")
        ax.set_ylabel(r"$u^\top z$")
        ax.set_title(LABELS.get(name, name), fontsize=9)
        ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


def _selectivity_figure(results: dict, out: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    names = [n for n, r in results.items() if r.get("probe_calibrated")]
    if not names:
        return
    pooled = [results[n]["probe"]["selectivity"] for n in names]
    calibrated = [results[n]["probe_calibrated"]["selectivity"] for n in names]
    delta = [results[n].get("extrapolation", {}).get("delta_ext", np.nan) for n in names]
    x = np.arange(len(names))
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 3.8), dpi=160)
    ax = axes[0]
    ax.bar(x - 0.2, pooled, width=0.4, label="pooled", color="#9aa5b1")
    ax.bar(x + 0.2, calibrated, width=0.4, label="context-calibrated", color="#2b7cd3")
    ax.set_xticks(x)
    ax.set_xticklabels([LABELS.get(n, n) for n in names], rotation=20, ha="right", fontsize=7)
    ax.set_ylabel("selectivity  $R^2(u^\\top z)/R^2_{\\log}$")
    ax.set_title("Is force magnitude a single latent direction?")
    ax.legend(fontsize=7)
    ax.grid(axis="y", alpha=0.25)
    ax = axes[1]
    ax.bar(x, delta, color=["#9aa5b1" if n == "task_only" else "#2b7cd3" for n in names])
    ax.set_xticks(x)
    ax.set_xticklabels([LABELS.get(n, n) for n in names], rotation=20, ha="right", fontsize=7)
    ax.set_ylabel(r"$\Delta_{ext}$ (log-MAE)")
    ax.set_title("Zero-shot extrapolation gap")
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


def _sim_figure(sim: dict, out: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows = sim.get("rows", [])
    if not rows:
        return
    fig, ax = plt.subplots(figsize=(4.6, 3.4), dpi=160)
    sp = [r["force_sp"] for r in rows]
    hm = [r["hold_mean"] for r in rows]
    lo = [r["hold_mean"] - r["hold_std"] for r in rows]
    hi = [r["hold_mean"] + r["hold_std"] for r in rows]
    ax.errorbar(sp, hm, yerr=[np.subtract(hm, lo), np.subtract(hi, hm)], fmt="o", capsize=3)
    ax.plot([0, 50], [0, 50], "k--", lw=0.8)
    ax.set_xlabel("force setpoint (N)")
    ax.set_ylabel("measured hold force (N)")
    ax.set_title("Simulated force-plate tracking")
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


def _synthetic_figure(syn: dict, out: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    sweep = syn.get("sweep")
    if not sweep:
        return
    sigmas = [s["sigma_epsilon"] for s in sweep]
    angles = [s["angle_deg"] for s in sweep]
    fig, ax = plt.subplots(figsize=(4.4, 3.2), dpi=160)
    ax.plot(sigmas, angles, "o-", color="#2b7cd3")
    ax.axhline(5.0, color="#d1495b", ls="--", lw=0.8, label="5 deg tolerance")
    ax.set_xlabel(r"residual noise $\sigma_\epsilon$")
    ax.set_ylabel(r"angle to $u^\star$ (deg)")
    ax.set_title("Synthetic identifiability (DEL recovery)")
    ax.legend(fontsize=7)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


def build_report(results_dir: str | Path, out_path: str | Path, figures_dir: str | Path | None = None) -> str:
    results_dir = Path(results_dir)
    figures_dir = Path(figures_dir or "artifacts/figures")
    figures_dir.mkdir(parents=True, exist_ok=True)
    results = load_results(results_dir)

    sim = None
    sim_path = Path("artifacts/sim/sim_check.json")
    if sim_path.exists():
        sim = json.loads(sim_path.read_text(encoding="utf-8"))
    syn = None
    syn_path = Path("artifacts/synthetic/recovery.json")
    if syn_path.exists():
        syn = json.loads(syn_path.read_text(encoding="utf-8"))

    figures = {}
    for name, fn in (
        ("selectivity", lambda p: _selectivity_figure(results, p)),
        ("probe_r2", lambda p: _bar_figure(results, p)),
        ("extrapolation", lambda p: _extrapolation_figure(results, p)),
        ("projection", lambda p: _projection_scatter(results, p)),
    ):
        path = figures_dir / f"fig_{name}.png"
        try:
            fn(path)
            if path.exists():
                figures[name] = path
        except Exception as exc:  # pragma: no cover - figures are best effort
            print(f"[report] figure {name} skipped: {exc}")
    if sim:
        path = figures_dir / "fig_sim_tracking.png"
        _sim_figure(sim, path)
        figures["sim"] = path
    if syn and syn.get("sweep"):
        path = figures_dir / "fig_synthetic.png"
        _synthetic_figure(syn, path)
        figures["synthetic"] = path

    def rel(path: Path) -> str:
        # links must resolve from the location of the markdown file itself
        return os.path.relpath(str(path), start=str(Path(out_path).parent))

    lines: list[str] = []
    lines.append("# PDL on the OpenArm platform — results\n")
    lines.append("_Generated by `pdl-openarm report` from the artifacts in "
                 f"`{results_dir}`. Every number below is read from JSON._\n")

    if sim:
        lines.append("## 1. Simulation validity\n")
        lines.append(
            f"Force-plate tracking over {len(sim['rows'])} episodes: mean relative error "
            f"**{sim['mean_rel_err'] * 100:.2f}%**, worst **{sim['max_rel_err'] * 100:.2f}%**, "
            f"all episodes valid: **{sim['all_valid']}**.\n"
        )
        lines.append("| setpoint (N) | plate offset (mm) | measured (N) | std (N) | rel. error | compression (mm) | valid |")
        lines.append("|---|---|---|---|---|---|---|")
        for row in sim["rows"]:
            off = row.get("pad_offset", [0.0, 0.0])
            lines.append(
                f"| {row['force_sp']:.1f} | ({off[0] * 1000:+.0f}, {off[1] * 1000:+.0f}) | "
                f"{row['hold_mean']:.2f} | {row['hold_std']:.3f} | "
                f"{row['rel_err'] * 100:.2f}% | {row['compression_mm']:.1f} | {row['valid']} |"
            )
        lines.append("")
        if "sim" in figures:
            lines.append(f"![force tracking]({rel(figures['sim'])})\n")

    lines.append("## 2. Dimensional probing benchmark\n")
    lines.append("| variant | $R^2_{\\log}$ | 95% CI | $MAE_{\\log}$ | selectivity | slope | p (perm.) | onset acc. | trainable params |")
    lines.append("|---|---|---|---|---|---|---|---|---|")
    for name, res in results.items():
        if "probe" not in res:
            continue
        p = res["probe"]
        lines.append(
            f"| {LABELS.get(name, name)} | {_fmt(p['r2_log'])} | "
            f"[{_fmt(p['ci_lo'])}, {_fmt(p['ci_hi'])}] | {_fmt(p['mae_log'])} | "
            f"{_fmt(p['selectivity'])} | {_fmt(p['slope'])} | {_fmt(p['p_value'], 3)} | "
            f"{_fmt(res['onset']['accuracy'])} | {res.get('n_parameters', 0):,} |"
        )
    lines.append("")
    if "probe_r2" in figures:
        lines.append(f"![probe R2]({rel(figures['probe_r2'])})\n")
    if "selectivity" in figures:
        lines.append(f"![selectivity]({rel(figures['selectivity'])})\n")

    lines.append("### 2b. Context-calibrated probe\n")
    lines.append(
        "Within-template pairs constrain $u^\\top z$ only up to an additive constant per "
        "context. Removing that constant (label-free: it uses the template id, never the "
        "force) and re-running the probe gives the within-context decodability.\n"
    )
    lines.append("| variant | $R^2_{\\log}$ (calibrated) | selectivity (calibrated) |")
    lines.append("|---|---|---|")
    for name, res in results.items():
        cal = res.get("probe_calibrated")
        if not cal:
            continue
        lines.append(
            f"| {LABELS.get(name, name)} | {_fmt(cal.get('r2_log'))} | {_fmt(cal.get('selectivity'))} |"
        )
    lines.append("")

    lines.append("## 3. Zero-shot magnitude extrapolation\n")
    lines.append("| variant | $R^2_{in}$ | $R^2_{out}$ | $MAE_{in}$ | $MAE_{out}$ | $\\Delta_{ext}$ | $\\hat\\beta_{out}$ |")
    lines.append("|---|---|---|---|---|---|---|")
    for name, res in results.items():
        ext = res.get("extrapolation", {})
        if "r2_in" not in ext:
            continue
        lines.append(
            f"| {LABELS.get(name, name)} | {_fmt(ext['r2_in'])} | {_fmt(ext['r2_out'])} | "
            f"{_fmt(ext['mae_in'])} | {_fmt(ext['mae_out'])} | {_fmt(ext['delta_ext'])} | "
            f"{_fmt(ext['slope_out'])} |"
        )
    lines.append("")
    if "extrapolation" in figures:
        lines.append(f"![extrapolation]({rel(figures['extrapolation'])})\n")

    if "projection" in figures:
        lines.append("## 4. Dimension coordinate\n")
        lines.append(f"![projection]({rel(figures['projection'])})\n")

    lines.append("## 5. Information ceiling (proprioception)\n")
    ceilings = {n: r["proprio_ceiling"] for n, r in results.items() if r.get("proprio_ceiling")}
    if ceilings:
        first = next(iter(ceilings.values()))
        lines.append(
            f"A linear probe on the arm's own joint state reaches $R^2_{{\\log}}$ = "
            f"**{_fmt(first['r2'])}** on the same held-out templates ({first['n']} frames). "
            "This is the information the robot's own joint state carries about the force. "
            "It is a *reference*, not a bound on vision-only models: a model that sees the "
            "deformation can in principle do better, and one that sees neither cannot.\n"
        )

    if syn and "recovery" in syn:
        lines.append("## 6. Synthetic identifiability check\n")
        rec = syn["recovery"]
        lines.append(
            f"DEL recovers the ground-truth direction to **{rec['angle_deg']:.2f}°** "
            f"(latent dim {rec['latent_dim']}, {rec['n_pairs']} pairs, "
            f"$\\sigma_\\epsilon={rec['sigma_epsilon']}$).\n"
        )
        if "synthetic" in figures:
            lines.append(f"![synthetic]({rel(figures['synthetic'])})\n")

    lines.append("## 7. Deployment monitor\n")
    lines.append("| variant | corr($u^\\top z$, $\\ln F$) | calibration range | out-of-range fraction |")
    lines.append("|---|---|---|---|")
    for name, res in results.items():
        mon = res.get("monitor")
        if not mon:
            continue
        lines.append(
            f"| {LABELS.get(name, name)} | {_fmt(mon['corr_projection_logforce'])} | "
            f"[{_fmt(mon['calibration_lo'])}, {_fmt(mon['calibration_hi'])}] | "
            f"{_fmt(mon.get('fraction_out_of_calibration'))} |"
        )
    lines.append("")

    text = "\n".join(lines) + "\n"
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(text, encoding="utf-8")
    return text
