#!/usr/bin/env python3
"""Phase 1 experiment: analytic rank-r LoRA adaptation on a 7-DOF OpenArm arm.

What is measured
----------------
1. **Main comparison** -- for every held-out behaviour and every adaptation
   method, the closed-loop path deviation from the oracle behaviour, in joint
   space (rad) and end-effector space (m), plus the reference-tracking error.
2. **Demonstration scaling** -- how many demonstrations the analytic solution
   needs before it saturates, against the gradient-descent LoRA baseline.
3. **Rank sweep** -- closed-loop quality vs LoRA rank, for reduced-rank
   regression (RRR), spectral truncation, and gradient-descent LoRA.
4. **Equivalence audit** -- the regression-level claim: the analytic rank-r
   solution is the minimiser of the constrained problem, and Adam LoRA on the
   same data reaches the same delta (relative error, held-out action MSE).
5. **Gravity-compensation ablation** -- static droop with and without the
   feed-forward torque, at stiff and compliant gains, plus closed-loop
   sensitivity.
6. **Sim-to-deployment parity** -- torque-control scene vs the vendor
   position-loop scene at 100 Hz and 200 Hz.
7. **Hardware revisions** -- v2 vs v1 arm.
8. **Edge profile** -- adaptation latency, adapter size, NumPy inference cost.

Every number is written to CSV/JSON under ``--out`` and the headline figures are
rendered with Matplotlib (Agg backend, no display required).

Usage::

    python experiments/run_phase1_openarm.py --out results/openarm
    python experiments/run_phase1_openarm.py --quick
"""

from __future__ import annotations

import argparse
import json
import platform
import sys
import time
from pathlib import Path
from typing import Any, Callable

import numpy as np

# Allow running from a source checkout without installing the package.
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from icl_lora import __version__  # noqa: E402
from icl_lora.openarm.adapt import (  # noqa: E402
    adapt_head,
    fit_gd_lora_head,
    zero_adaptation,
)
from icl_lora.openarm.controller import ControllerConfig  # noqa: E402
from icl_lora.openarm.demos import collect_demos, fit_base_priors  # noqa: E402
from icl_lora.openarm.env import OpenArmSim, TrackingConfig, oracle_policy_for  # noqa: E402
from icl_lora.openarm.evaluation import (  # noqa: E402
    EvalConfig,
    EvalEpisode,
    evaluate_head,
    evaluate_policy,
    oracle_rollouts,
    sample_static_poses,
    static_gravity_sag,
)
from icl_lora.openarm.kinematics import ee_position  # noqa: E402
from icl_lora.openarm.spec import load_arm  # noqa: E402
from icl_lora.openarm.tasks import (  # noqa: E402
    HELDOUT_TASKS,
    META_TRAIN_TASKS,
    ControlTask,
    TaskKind,
)
from icl_lora.utils import ensure_dir, json_dump, markdown_table  # noqa: E402

METHODS_MAIN = ("zero", "rrr_r1", "rrr_r2", "rrr_r4", "spectral_r4", "gd_r2", "full")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def evaluate_methods(
    sim: OpenArmSim,
    task: ControlTask,
    w0: np.ndarray,
    dataset,
    episodes: list[EvalEpisode],
    oracle_results,
    *,
    tracking: TrackingConfig,
    methods: tuple[str, ...] = METHODS_MAIN,
    n_context: int | None = None,
) -> dict[str, dict]:
    """Adapt + evaluate a set of methods on one task."""
    features = dataset.features
    actions = dataset.actions
    if n_context is not None:
        dataset = dataset.subset(n_context)
        features = dataset.features
        actions = dataset.actions
    results: dict[str, dict] = {}
    for method in methods:
        t0 = time.perf_counter()
        if method == "zero":
            adapted = zero_adaptation(w0)
        elif method.startswith("rrr_r"):
            adapted = adapt_head(w0, features, actions, method="rrr", rank=int(method[-1]))
        elif method.startswith("spectral_r"):
            adapted = adapt_head(w0, features, actions, method="spectral", rank=int(method[-1]))
        elif method.startswith("gd_r"):
            adapted = fit_gd_lora_head(w0, features, actions, rank=int(method[-1]), steps=1500)
        elif method == "full":
            adapted = adapt_head(w0, features, actions, method="full", rank=w0.shape[0])
        else:
            raise ValueError(f"unknown method {method!r}")
        adapt_ms = (time.perf_counter() - t0) * 1000.0
        metrics = evaluate_head(
            sim, task, adapted.effective, episodes, oracle_results, tracking=tracking
        )
        metrics.update(
            {
                "method": method,
                "task": task.key,
                "kind": task.kind.value,
                "split": task.split,
                "context_pairs": int(len(features)),
                "rank": adapted.rank,
                "delta_fro": float(np.linalg.norm(adapted.delta)),
                "adapter_bytes": int(adapted.adapter_bytes),
                "adapt_ms": float(adapt_ms),
                "train_mse_after": float(
                    np.mean((features @ adapted.effective.T - actions) ** 2)
                ),
                "train_mse_before": float(np.mean((features @ w0.T - actions) ** 2)),
            }
        )
        results[method] = metrics
    return results


def aggregate_rows(rows: list[dict], keys: list[str], group: str) -> list[dict]:
    """Group rows by ``group`` and average the numeric ``keys``."""
    from collections import defaultdict

    buckets: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        buckets[str(row[group])].append(row)
    out = []
    for key, bucket in sorted(buckets.items()):
        agg = {group: key, "n": len(bucket)}
        for metric in keys:
            values = np.array([float(row[metric]) for row in bucket], dtype=float)
            agg[metric] = float(np.nanmean(values))
            agg[f"{metric}_std"] = float(np.nanstd(values))
        out.append(agg)
    return out


def csv_write(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    import csv

    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(rows[0].keys())
    for row in rows[1:]:
        for key in row:
            if key not in fieldnames:
                fieldnames.append(key)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def load_setup(args):
    spec = load_arm(args.version, args.side)
    sim = OpenArmSim(
        spec,
        variant=args.variant,
        control_dt=args.control_dt,
        physics_dt=args.physics_dt,
    )
    controller = ControllerConfig.default(spec, soft_start_time=0.0)
    tracking = TrackingConfig(controller=controller, control_dt=args.control_dt)
    eval_config = EvalConfig(
        n_episodes=args.eval_episodes,
        duration=args.duration,
        control_dt=args.control_dt,
        seed=args.seed + 5,
    )
    episodes = eval_config.episodes(spec)
    return spec, sim, controller, tracking, episodes


def fit_priors(sim, controller, args):
    heads, datasets = fit_base_priors(
        sim,
        META_TRAIN_TASKS,
        n_episodes=args.prior_episodes,
        seed=args.seed,
        duration=args.duration,
        control_dt=args.control_dt,
        action_noise=args.demo_noise,
        initial_state_noise=args.demo_state_noise,
        controller=controller,
    )
    return heads, datasets


def collect_task_demos(sim, task, n_episodes, controller, args, seed_offset):
    return collect_demos(
        sim,
        task,
        n_episodes,
        seed=args.seed + seed_offset,
        duration=args.duration,
        control_dt=args.control_dt,
        action_noise=args.demo_noise,
        initial_state_noise=args.demo_state_noise,
        controller=controller,
    )


# ---------------------------------------------------------------------------
# Experiments
# ---------------------------------------------------------------------------


def experiment_main(ctx, args) -> list[dict]:
    """Held-out behaviours x adaptation methods, paired evaluation."""
    _spec, sim, controller, tracking, episodes = ctx["spec"], ctx["sim"], ctx["controller"], ctx["tracking"], ctx["episodes"]
    heads = ctx["heads"]
    rows: list[dict] = []
    for i, task in enumerate(HELDOUT_TASKS):
        dataset = collect_task_demos(sim, task, args.demos, controller, args, 100 + 13 * i)
        ctx["datasets"][task.key] = dataset
        oracle = oracle_rollouts(sim, task, episodes, tracking=tracking)
        ctx["oracle"][task.key] = oracle
        results = evaluate_methods(
            sim, task, heads[task.kind.value], dataset, episodes, oracle, tracking=tracking
        )
        for method, metrics in results.items():
            rows.append(metrics)
        print(
            f"  [main] {task.key:14s} " + " ".join(
                f"{method}={metrics['path_ade_ee']:.4f}m" for method, metrics in results.items()
            )
        )
    return rows


def experiment_demo_scaling(ctx, args) -> list[dict]:
    """Path error vs number of demonstration episodes."""
    _spec, sim, controller, tracking, episodes = ctx["spec"], ctx["sim"], ctx["controller"], ctx["tracking"], ctx["episodes"]
    heads = ctx["heads"]
    counts = [2, 4, 8, 16, 32] if not args.quick else [2, 8, 16]
    rows: list[dict] = []
    for task in HELDOUT_TASKS:
        dataset = ctx["datasets"].get(task.key) or collect_task_demos(
            sim, task, max(counts), controller, args, 500 + 17 * len(rows)
        )
        ctx["datasets"][task.key] = dataset
        oracle = ctx["oracle"].get(task.key) or oracle_rollouts(
            sim, task, episodes, tracking=tracking
        )
        ctx["oracle"][task.key] = oracle
        for count in counts:
            if count > dataset.n_episodes:
                continue
            subset = dataset.subset(count * (len(dataset) // dataset.n_episodes))
            results = evaluate_methods(
                sim,
                task,
                heads[task.kind.value],
                subset,
                episodes,
                oracle,
                tracking=tracking,
                methods=("rrr_r4", "gd_r4"),
            )
            for method, metrics in results.items():
                metrics.update({"n_demos": count})
                rows.append(metrics)
        print(f"  [scaling] {task.key:14s} done")
    return rows


def experiment_rank_sweep(ctx, args) -> list[dict]:
    """Path error vs LoRA rank for RRR, spectral truncation, and GD LoRA."""
    _spec, sim, controller, tracking, episodes = ctx["spec"], ctx["sim"], ctx["controller"], ctx["tracking"], ctx["episodes"]
    heads = ctx["heads"]
    ranks = [0, 1, 2, 3, 4, 6] if not args.quick else [0, 2, 4]
    rows: list[dict] = []
    for task in HELDOUT_TASKS:
        dataset = ctx["datasets"].get(task.key) or collect_task_demos(
            sim, task, args.demos, controller, args, 900 + 19 * len(rows)
        )
        ctx["datasets"][task.key] = dataset
        oracle = ctx["oracle"].get(task.key) or oracle_rollouts(
            sim, task, episodes, tracking=tracking
        )
        ctx["oracle"][task.key] = oracle
        methods = []
        for rank in ranks:
            methods.append(f"rrr_r{rank}" if rank > 0 else "zero")
            if rank > 0:
                methods.append(f"spectral_r{rank}")
            if rank in (1, 2, 4):
                methods.append(f"gd_r{rank}")
        results = evaluate_methods(
            sim,
            task,
            heads[task.kind.value],
            dataset,
            episodes,
            oracle,
            tracking=tracking,
            methods=tuple(methods),
        )
        for method, metrics in results.items():
            rows.append(metrics)
        print(f"  [rank] {task.key:14s} done")
    return rows


def experiment_equivalence(ctx, args) -> list[dict]:
    """Regression-level comparison of the analytic solution and GD LoRA."""
    _spec, sim, controller, _tracking, _episodes = ctx["spec"], ctx["sim"], ctx["controller"], ctx["tracking"], ctx["episodes"]
    heads = ctx["heads"]
    rows: list[dict] = []
    for task in HELDOUT_TASKS:
        dataset = ctx["datasets"].get(task.key) or collect_task_demos(
            sim, task, args.demos, controller, args, 1300 + 23 * len(rows)
        )
        ctx["datasets"][task.key] = dataset
        w0 = heads[task.kind.value]
        # Held-out demonstration pairs for the regression-level comparison.
        validation = collect_task_demos(sim, task, 2, controller, args, 2000 + len(rows))
        for rank in (1, 2, 4):
            analytic = adapt_head(w0, dataset.features, dataset.actions, method="rrr", rank=rank)
            spectral = adapt_head(w0, dataset.features, dataset.actions, method="spectral", rank=rank)
            gd = fit_gd_lora_head(w0, dataset.features, dataset.actions, rank=rank, steps=1500)
            full = adapt_head(w0, dataset.features, dataset.actions, method="full", rank=w0.shape[0])
            for name, adapted in (
                ("rrr", analytic),
                ("spectral", spectral),
                ("gd_lora", gd),
                ("full", full),
            ):
                denom = max(1e-12, float(np.linalg.norm(gd.delta)))
                rows.append(
                    {
                        "task": task.key,
                        "kind": task.kind.value,
                        "method": name,
                        "rank": int(rank),
                        "delta_fro": float(np.linalg.norm(adapted.delta)),
                        "delta_rel_to_gd": float(np.linalg.norm(adapted.delta - gd.delta) / denom),
                        "train_mse": float(
                            np.mean(
                                (dataset.features @ adapted.effective.T - dataset.actions) ** 2
                            )
                        ),
                        "validation_mse": float(
                            np.mean(
                                (validation.features @ adapted.effective.T - validation.actions) ** 2
                            )
                        ),
                        "validation_mse_zero": float(
                            np.mean((validation.features @ w0.T - validation.actions) ** 2)
                        ),
                        "prediction_gap_vs_rrr": float(
                            np.mean(
                                (
                                    validation.features @ adapted.effective.T
                                    - validation.features @ analytic.effective.T
                                )
                                ** 2
                            )
                        ),
                        "delta_gap_vs_rrr": float(
                            np.linalg.norm(adapted.delta - analytic.delta)
                            / max(1e-12, np.linalg.norm(analytic.delta))
                        ),
                        "adapt_ms": float(adapted.diagnostics.get("total_ms", np.nan)),
                    }
                )
        print(f"  [equivalence] {task.key:14s} done")
    return rows


def experiment_gravity(ctx, args) -> tuple[list[dict], list[dict]]:
    """Static droop and closed-loop sensitivity to gravity compensation."""
    spec, sim, controller, tracking, episodes = ctx["spec"], ctx["sim"], ctx["controller"], ctx["tracking"], ctx["episodes"]
    poses = sample_static_poses(spec, 12 if not args.quick else 6, seed=args.seed)
    droop_rows = []
    for gain_scale, label in ((1.0, "stiff"), (0.25, "compliant")):
        for gc in (True, False):
            cfg = ControllerConfig.default(
                spec, gravity_compensation=gc, soft_start_time=0.0
            )
            cfg = ControllerConfig(
                kp=cfg.kp * gain_scale,
                kd=cfg.kd * gain_scale,
                gravity_compensation=gc,
                soft_start_time=0.0,
            )
            metrics = static_gravity_sag(sim, poses, controller=cfg, hold_time=1.0)
            metrics.update({"gain_profile": label, "gain_scale": gain_scale, "gravity_comp": gc})
            droop_rows.append(metrics)
            print(
                f"  [gravity] {label:9s} gc={str(gc):5s} "
                f"joint droop {metrics['mean_joint_droop']:.4f} rad, "
                f"EE droop {metrics['mean_ee_droop'] * 1000:.1f} mm"
            )
    # Closed-loop sensitivity on one representative task.
    task = HELDOUT_TASKS[0]
    dataset = ctx["datasets"].get(task.key) or collect_task_demos(
        sim, task, args.demos, controller, args, 3000
    )
    ctx["datasets"][task.key] = dataset
    oracle = ctx["oracle"].get(task.key) or oracle_rollouts(sim, task, episodes, tracking=tracking)
    ctx["oracle"][task.key] = oracle
    adapted = adapt_head(
        ctx["heads"][task.kind.value], dataset.features, dataset.actions, method="rrr", rank=4
    )
    loop_rows = []
    for gc in (True, False):
        cfg = ControllerConfig.default(spec, gravity_compensation=gc, soft_start_time=0.0)
        tcfg = TrackingConfig(controller=cfg, control_dt=args.control_dt)
        metrics = evaluate_head(sim, task, adapted.effective, episodes, oracle, tracking=tcfg)
        metrics.update({"gravity_comp": gc, "task": task.key})
        loop_rows.append(metrics)
    return droop_rows, loop_rows


def experiment_parity(ctx, args) -> list[dict]:
    """Torque scene vs vendor position-loop scene, at two control rates."""
    spec = ctx["spec"]
    rows: list[dict] = []
    for variant in ("effort", "position"):
        for control_dt in (0.01, 0.005):
            sim = OpenArmSim(
                spec, variant=variant, control_dt=control_dt, physics_dt=args.physics_dt
            )
            controller = ControllerConfig.default(spec, soft_start_time=0.0)
            tracking = TrackingConfig(controller=controller, control_dt=control_dt)
            episodes = EvalConfig(
                n_episodes=4 if args.quick else 6,
                duration=args.duration,
                control_dt=control_dt,
                seed=args.seed + 5,
            ).episodes(spec)
            for task in HELDOUT_TASKS[:4]:
                dataset = ctx["datasets"].get(task.key) or collect_task_demos(
                    sim, task, args.demos, controller, args, 4000 + len(rows)
                )
                oracle = oracle_rollouts(sim, task, episodes, tracking=tracking)
                adapted = adapt_head(
                    ctx["heads"][task.kind.value],
                    dataset.features,
                    dataset.actions,
                    method="rrr",
                    rank=4,
                )
                metrics = evaluate_head(
                    sim, task, adapted.effective, episodes, oracle, tracking=tracking
                )
                metrics.update({"variant": variant, "control_dt": control_dt})
                rows.append(metrics)
            print(f"  [parity] {variant:8s} {1 / control_dt:5.0f} Hz done")
    return rows


def experiment_hardware_versions(ctx, args) -> list[dict]:
    """v2 vs v1 arm revision under the same protocol."""
    rows: list[dict] = []
    for version in ("v2", "v1"):
        spec = load_arm(version, args.side)
        sim = OpenArmSim(spec, variant="effort", control_dt=args.control_dt, physics_dt=args.physics_dt)
        controller = ControllerConfig.default(spec, soft_start_time=0.0)
        tracking = TrackingConfig(controller=controller, control_dt=args.control_dt)
        episodes = EvalConfig(
            n_episodes=4 if args.quick else 6,
            duration=args.duration,
            control_dt=args.control_dt,
            seed=args.seed + 5,
        ).episodes(spec)
        heads, _ = fit_base_priors(
            sim,
            META_TRAIN_TASKS,
            n_episodes=args.prior_episodes,
            seed=args.seed,
            duration=args.duration,
            control_dt=args.control_dt,
            action_noise=args.demo_noise,
            initial_state_noise=args.demo_state_noise,
            controller=controller,
        )
        for task in HELDOUT_TASKS:
            dataset = collect_task_demos(sim, task, args.demos, controller, args, 5000 + len(rows))
            oracle = oracle_rollouts(sim, task, episodes, tracking=tracking)
            adapted = adapt_head(
                heads[task.kind.value], dataset.features, dataset.actions, method="rrr", rank=4
            )
            zero = evaluate_head(sim, task, heads[task.kind.value], episodes, oracle, tracking=tracking)
            metrics = evaluate_head(sim, task, adapted.effective, episodes, oracle, tracking=tracking)
            rows.append(
                {
                    "version": version,
                    "task": task.key,
                    "kind": task.kind.value,
                    "zero_path_ade_ee": zero["path_ade_ee"],
                    "rrr4_path_ade_ee": metrics["path_ade_ee"],
                    "zero_path_ade_joint": zero["path_ade_joint"],
                    "rrr4_path_ade_joint": metrics["path_ade_joint"],
                    "success_rate": metrics["success_rate"],
                }
            )
        print(f"  [versions] {version} done")
    return rows


def experiment_edge(ctx, args) -> dict:
    """Latency, adapter size, and NumPy inference cost."""
    _spec, sim, controller = ctx["spec"], ctx["sim"], ctx["controller"]
    task = HELDOUT_TASKS[0]
    dataset = ctx["datasets"].get(task.key) or collect_task_demos(
        sim, task, args.demos, controller, args, 6000
    )
    ctx["datasets"][task.key] = dataset
    w0 = ctx["heads"][task.kind.value]
    rows = []
    for rank in (1, 2, 4, 7):
        adapted = adapt_head(w0, dataset.features, dataset.actions, method="rrr", rank=rank)
        head = adapted.effective
        # NumPy inference latency: one mat-vec.
        features = np.random.default_rng(0).normal(size=(1000, head.shape[1]))
        times = []
        for _ in range(2000):
            t0 = time.perf_counter()
            _ = head @ features[0]
            times.append((time.perf_counter() - t0) * 1e6)
        rows.append(
            {
                "rank": rank,
                "delta_fro": float(np.linalg.norm(adapted.delta)),
                "adapter_bytes": int(adapted.adapter_bytes),
                "head_bytes": int(head.nbytes),
                "adapt_ms": float(adapted.diagnostics.get("total_ms", np.nan)),
                "infer_us_median": float(np.median(times)),
                "infer_us_p95": float(np.percentile(times, 95)),
            }
        )
    return {"rows": rows, "sim_steps_per_second": 0.0}


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------


def render_figures(out: Path, ctx, results: dict, args) -> list[str]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    paths: list[str] = []

    def save(fig, name):
        path = out / name
        fig.tight_layout()
        fig.savefig(path, dpi=160)
        plt.close(fig)
        paths.append(str(path))

    # 1. Main comparison: grouped bars per held-out task.
    main_rows = results.get("main", [])
    if main_rows:
        tasks = [task.key for task in HELDOUT_TASKS]
        methods = ["zero", "rrr_r4", "gd_r2", "full"]
        colors = {"zero": "#9aa4b2", "rrr_r4": "#1f77b4", "gd_r2": "#ff7f0e", "full": "#2ca02c"}
        fig, axes = plt.subplots(1, 2, figsize=(12, 4.2), sharey=False)
        width = 0.2
        for ax, metric, ylabel in (
            (axes[0], "path_ade_ee", "EE path ADE vs oracle (m)"),
            (axes[1], "path_ade_joint", "joint path ADE vs oracle (rad)"),
        ):
            for k, method in enumerate(methods):
                values = []
                for task in tasks:
                    row = next(
                        (r for r in main_rows if r["task"] == task and r["method"] == method),
                        None,
                    )
                    values.append(row[metric] if row else np.nan)
                ax.bar(np.arange(len(tasks)) + (k - 1.5) * width, values, width, label=method, color=colors[method])
            ax.set_xticks(np.arange(len(tasks)))
            ax.set_xticklabels(tasks, rotation=35, ha="right", fontsize=8)
            ax.set_ylabel(ylabel)
            ax.grid(axis="y", alpha=0.3)
            ax.legend(fontsize=8)
        fig.suptitle("Held-out adaptation on the 7-DOF OpenArm (paired evaluation)")
        save(fig, "fig_main_ade.png")

    # 2. Demonstration scaling.
    scaling = results.get("demo_scaling", [])
    if scaling:
        fig, ax = plt.subplots(figsize=(5.2, 3.6))
        for method, color in (("rrr_r4", "#1f77b4"), ("gd_r4", "#ff7f0e")):
            rows = [row for row in scaling if row["method"] == method]
            counts = sorted({row["n_demos"] for row in rows})
            means = [np.mean([r["path_ade_ee"] for r in rows if r["n_demos"] == c]) for c in counts]
            stds = [np.std([r["path_ade_ee"] for r in rows if r["n_demos"] == c]) for c in counts]
            ax.errorbar(counts, means, yerr=stds, marker="o", capsize=3, label=method, color=color)
        ax.set_xlabel("demonstration episodes")
        ax.set_ylabel("EE path ADE vs oracle (m)")
        ax.set_xscale("log", base=2)
        ax.grid(alpha=0.3)
        ax.legend()
        ax.set_title("Demonstration scaling")
        save(fig, "fig_demo_scaling.png")

    # 3. Rank sweep.
    rank_rows = results.get("rank_sweep", [])
    if rank_rows:
        fig, ax = plt.subplots(figsize=(5.2, 3.6))
        for method, color, marker in (
            ("rrr", "#1f77b4", "o"),
            ("spectral", "#9467bd", "s"),
            ("gd_lora", "#ff7f0e", "^"),
        ):
            xs, ys = [], []
            for rank in (1, 2, 3, 4, 6):
                rows = [
                    r
                    for r in rank_rows
                    if r["method"] == f"{method}_r{rank}"
                ]
                if rows:
                    xs.append(rank)
                    ys.append(np.mean([r["path_ade_ee"] for r in rows]))
            if xs:
                ax.plot(xs, ys, marker=marker, label=method, color=color)
        zero_rows = [r for r in rank_rows if r["method"] == "zero"]
        if zero_rows:
            ax.axhline(np.mean([r["path_ade_ee"] for r in zero_rows]), color="#9aa4b2", ls="--", label="zero-shot")
        ax.set_xlabel("LoRA rank r")
        ax.set_ylabel("EE path ADE vs oracle (m)")
        ax.grid(alpha=0.3)
        ax.legend()
        ax.set_title("Rank sweep (mean over held-out behaviours)")
        save(fig, "fig_rank_sweep.png")

    # 4. Gravity ablation.
    droop = results.get("gravity_droop", [])
    if droop:
        fig, ax = plt.subplots(figsize=(5.4, 3.6))
        labels = [f"{row['gain_profile']}\nGC={'on' if row['gravity_comp'] else 'off'}" for row in droop]
        values = [row["mean_ee_droop"] * 1000 for row in droop]
        colors = ["#2ca02c" if row["gravity_comp"] else "#d62728" for row in droop]
        ax.bar(range(len(droop)), values, color=colors)
        ax.set_xticks(range(len(droop)))
        ax.set_xticklabels(labels, fontsize=8)
        ax.set_ylabel("static EE droop under gravity (mm)")
        ax.grid(axis="y", alpha=0.3)
        ax.set_title("Gravity-compensation ablation")
        save(fig, "fig_gravity.png")

    # 5. Trajectories: one representative episode, 3-D end-effector paths.
    task = HELDOUT_TASKS[0]
    if task.key in ctx["datasets"]:
        dataset = ctx["datasets"][task.key]
        oracle = ctx["oracle"].get(task.key)
        if oracle:
            episode = ctx["episodes"][0]
            w0 = ctx["heads"][task.kind.value]
            adapted = adapt_head(
                w0, dataset.features, dataset.actions, method="rrr", rank=4
            )
            from icl_lora.openarm.env import run_tracking
            from icl_lora.openarm.evaluation import make_policy

            policy_zero = make_policy(w0)
            policy_adapted = make_policy(adapted.effective)
            res_zero = run_tracking(
                ctx["sim"], task, policy_zero, episode.reference,
                config=ctx["tracking"], initial_q=episode.initial_q, record=True,
            )
            res_adapted = run_tracking(
                ctx["sim"], task, policy_adapted, episode.reference,
                config=ctx["tracking"], initial_q=episode.initial_q, record=True,
            )
            orc = oracle[0]
            fig = plt.figure(figsize=(6.4, 4.6))
            ax = fig.add_subplot(111, projection="3d")
            ax.plot(episode.reference.p[:, 0], episode.reference.p[:, 1], episode.reference.p[:, 2],
                    color="#9aa4b2", ls="--", label="reference")
            ax.plot(orc.p_ee[:, 0], orc.p_ee[:, 1], orc.p_ee[:, 2], color="#2ca02c", label="oracle behaviour")
            ax.plot(res_zero.p_ee[:, 0], res_zero.p_ee[:, 1], res_zero.p_ee[:, 2],
                    color="#d62728", label="zero-shot head")
            ax.plot(res_adapted.p_ee[:, 0], res_adapted.p_ee[:, 1], res_adapted.p_ee[:, 2],
                    color="#1f77b4", label="analytic rank-4 head")
            ax.set_xlabel("x (m)")
            ax.set_ylabel("y (m)")
            ax.set_zlabel("z (m)")
            ax.legend(fontsize=7)
            ax.set_title(f"End-effector path, {task.key}")
            save(fig, "fig_trajectories.png")

    # 6. MuJoCo render of the arm.
    try:
        sim = ctx["sim"]
        task = HELDOUT_TASKS[0]
        episodes = ctx["episodes"]
        from icl_lora.openarm.env import run_tracking
        from icl_lora.openarm.evaluation import make_policy

        w0 = ctx["heads"][task.kind.value]
        dataset = ctx["datasets"][task.key]
        adapted = adapt_head(w0, dataset.features, dataset.actions, method="rrr", rank=4)
        _result = run_tracking(
            sim, task, make_policy(adapted.effective), episodes[0].reference,
            config=ctx["tracking"], initial_q=episodes[0].initial_q, record=True,
        )
        # Re-run and grab frames at a few points (the env keeps the final state
        # after a rollout, so render right after advancing to each index).
        frames = []
        from icl_lora.openarm.env import oracle_policy_for

        sim.reset(episodes[0].initial_q)
        policy = make_policy(adapted.effective)
        ref = episodes[0].reference
        from icl_lora.openarm.controller import JointPDController, VelocityIntegrator

        pd = JointPDController(sim.spec, ctx["controller"])
        integrator = VelocityIntegrator(sim.spec, dt=sim.control_dt, max_velocity_scale=0.75, max_accel_scale=0.6)
        pd.reset(); integrator.reset(sim.q)
        capture = {0, len(ref) // 3, 2 * len(ref) // 3, len(ref) - 1}
        for step in range(len(ref)):
            feature = task.features(sim.spec, sim.q, ref, step)
            action = policy(feature)
            qd = task.action_to_joint_velocity(sim.spec, sim.q, action)
            q_des = integrator.step(qd, dt=sim.control_dt)
            status = pd.compute(sim.q, sim.qd, q_des, integrator.qd_des, dt=sim.control_dt)
            sim.apply_torque(status.torque)
            sim.advance()
            if step in capture:
                frames.append(sim.render(width=560, height=420))
        if frames:
            from matplotlib import pyplot as plt
            fig, axes = plt.subplots(1, len(frames), figsize=(3.2 * len(frames), 2.6))
            for ax, frame in zip(np.atleast_1d(axes), frames):
                ax.imshow(frame)
                ax.axis("off")
            fig.suptitle("OpenArm 2.0 (left) tracking, MuJoCo")
            save(fig, "fig_render.png")
            np.savez_compressed(out / "render_frames.npz", frames=np.stack(frames))
    except Exception as exc:  # rendering is best-effort (needs a GL context)
        print(f"  [figures] render skipped: {type(exc).__name__}: {exc}")
    return paths


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", default="results/openarm")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--version", default="v2", choices=["v1", "v2"])
    parser.add_argument("--side", default="left", choices=["left", "right"])
    parser.add_argument("--variant", default="effort", choices=["effort", "position"])
    parser.add_argument("--control-dt", type=float, default=0.01)
    parser.add_argument("--physics-dt", type=float, default=0.002)
    parser.add_argument("--duration", type=float, default=2.0)
    parser.add_argument("--eval-episodes", type=int, default=6)
    parser.add_argument("--prior-episodes", type=int, default=3)
    parser.add_argument("--demos", type=int, default=8)
    parser.add_argument("--demo-noise", type=float, default=0.05)
    parser.add_argument("--demo-state-noise", type=float, default=0.02)
    parser.add_argument("--quick", action="store_true", help="reduced protocol for a smoke run")
    parser.add_argument(
        "--only",
        default="",
        help="comma-separated subset of experiments: main,scaling,rank,equivalence,gravity,parity,versions,edge,figures",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    out = ensure_dir(args.out)
    if args.quick:
        args.eval_episodes = min(args.eval_episodes, 3)
        args.prior_episodes = min(args.prior_episodes, 2)
        args.demos = min(args.demos, 4)
        args.only = args.only or "main,scaling,rank,gravity,edge,figures"
    selected = {item.strip() for item in args.only.split(",") if item.strip()}

    def want(name: str) -> bool:
        return not selected or name in selected

    started = time.time()
    print(f"ICL-LoRA Control {__version__} | phase 1 -> {out}")
    spec, sim, controller, tracking, episodes = load_setup(args)
    print(
        f"robot {spec.key}: {spec.n_joints} joints, {spec.mass_total:.2f} kg, "
        f"control {1 / args.control_dt:.0f} Hz, physics {1 / args.physics_dt:.0f} Hz"
    )
    heads, _ = fit_priors(sim, controller, args)
    ctx = {
        "spec": spec,
        "sim": sim,
        "controller": controller,
        "tracking": tracking,
        "episodes": episodes,
        "heads": heads,
        "datasets": {},
        "oracle": {},
    }
    results: dict[str, Any] = {"meta": {
        "version": __version__,
        "python": platform.python_version(),
        "numpy": np.__version__,
        "seed": args.seed,
        "robot": spec.key,
        "control_dt": args.control_dt,
        "physics_dt": args.physics_dt,
        "eval_episodes": args.eval_episodes,
        "prior_episodes": args.prior_episodes,
        "demos": args.demos,
        "demo_noise": args.demo_noise,
        "demo_state_noise": args.demo_state_noise,
        "quick": args.quick,
    }}

    if want("main"):
        print("[experiment] main comparison")
        rows = experiment_main(ctx, args)
        csv_write(out / "main.csv", rows)
        results["main"] = rows
        summary = aggregate_rows(rows, ["path_ade_ee", "path_ade_joint", "success_rate", "adapt_ms"], "method")
        results["main_summary"] = summary
        print(markdown_table(
            [[r["method"], f"{r['path_ade_ee']:.4f}", f"{r['path_ade_joint']:.4f}", f"{r['success_rate']:.2f}"] for r in summary],
            ["method", "EE path ADE (m)", "joint path ADE (rad)", "success"],
        ))
    if want("scaling"):
        print("[experiment] demonstration scaling")
        rows = experiment_demo_scaling(ctx, args)
        csv_write(out / "demo_scaling.csv", rows)
        results["demo_scaling"] = rows
    if want("rank"):
        print("[experiment] rank sweep")
        rows = experiment_rank_sweep(ctx, args)
        csv_write(out / "rank_sweep.csv", rows)
        results["rank_sweep"] = rows
    if want("equivalence"):
        print("[experiment] equivalence audit")
        rows = experiment_equivalence(ctx, args)
        csv_write(out / "equivalence.csv", rows)
        results["equivalence"] = rows
    if want("gravity"):
        print("[experiment] gravity ablation")
        droop, loop = experiment_gravity(ctx, args)
        csv_write(out / "gravity_droop.csv", droop)
        csv_write(out / "gravity_closed_loop.csv", loop)
        results["gravity_droop"] = droop
        results["gravity_closed_loop"] = loop
    if want("parity"):
        print("[experiment] sim-to-deployment parity")
        rows = experiment_parity(ctx, args)
        csv_write(out / "parity.csv", rows)
        results["parity"] = rows
    if want("versions"):
        print("[experiment] hardware revisions")
        rows = experiment_hardware_versions(ctx, args)
        csv_write(out / "versions.csv", rows)
        results["versions"] = rows
    if want("edge"):
        print("[experiment] edge profile")
        results["edge"] = experiment_edge(ctx, args)
        csv_write(out / "edge.csv", results["edge"]["rows"])
    if want("figures"):
        print("[experiment] figures")
        results["figures"] = render_figures(out, ctx, results, args)
    results["elapsed_s"] = time.time() - started
    json_dump(results, out / "summary.json")
    print(f"\ndone in {results['elapsed_s']:.1f} s -> {out / 'summary.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
