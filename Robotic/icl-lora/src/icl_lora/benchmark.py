"""End-to-end benchmark: theory checks, equivalence, rank, vision, arm, edge."""

from __future__ import annotations

import csv
import json
import math
import platform
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np
import torch

from .arm_sim import (
    HELDOUT_TASKS,
    ArmSimulator,
    ControlTask,
    collect_trajectory_demos,
    forward_kinematics,
    sample_joint_configuration,
    state_features,
)
from .baselines import fit_gd_lora
from .icl_pretrain import ICLTrainConfig, support_size_sweep, train_icl
from .lora import LoRAFactors
from .plotting import (
    plot_arm_tracking,
    plot_demo_scaling,
    plot_edge_scaling,
    plot_equivalence,
    plot_icl_sweep,
    plot_rank_sweep,
    plot_trajectories,
    plot_vision,
    save_vision_sample,
)
from .sandbox import (
    Sandbox,
    SandboxConfig,
    evaluate_rank_sweep,
    make_rank_problem,
)
from .translation import ICLToLoRATranslator
from .utils import (
    count_parameters,
    ensure_dir,
    json_dump,
    markdown_table,
    peak_rss_mb,
    set_seed,
    tensor_bytes,
    time_call,
)
from .vision import WORLD, make_vision_dataset, render_scene


@dataclass
class BenchmarkConfig:
    out_dir: str = "results"
    artifacts_dir: str = "artifacts"
    seed: int = 0
    device: str = "cpu"
    quick: bool = False
    run_vision: bool = True
    n_episodes: int = 24
    arm_horizon: int = 80
    ade_success: float = 0.10
    verbose: bool = True


def _environment() -> dict[str, Any]:
    return {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "machine": platform.machine(),
        "processor": platform.processor(),
        "torch": torch.__version__,
        "numpy": np.__version__,
        "cuda": bool(torch.cuda.is_available()),
        "mps": bool(torch.backends.mps.is_available()),
        "torch_threads": torch.get_num_threads(),
        "peak_rss_mb": peak_rss_mb(),
    }


def _write_csv(rows: list[dict[str, Any]], path: str | Path) -> None:
    ensure_dir(Path(path).parent)
    if not rows:
        return
    keys: list[str] = []
    for row in rows:
        for key in row:
            if key not in keys:
                keys.append(key)
    with open(path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=keys)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: row.get(k, "") for k in keys})


def _mean(rows: Iterable[dict[str, Any]], key: str) -> float:
    values = [float(r[key]) for r in rows if key in r and r[key] == r[key]]
    return float(np.mean(values)) if values else float("nan")


# ---------------------------------------------------------------------------
# Experiment 1: ICL pretraining
# ---------------------------------------------------------------------------


def run_icl_experiment(cfg: BenchmarkConfig) -> dict[str, Any]:
    steps = 500 if cfg.quick else 2500
    support_sizes = (2, 4, 8, 16) if cfg.quick else (2, 4, 8, 16, 32, 64)
    icl_cfg = ICLTrainConfig(
        d_in=8,
        n_support=16,
        n_query=8,
        d_model=64,
        n_heads=4,
        n_layers=2 if cfg.quick else 6,
        steps=steps,
        batch_size=64 if not cfg.quick else 32,
        lr=2e-3,
        weight_decay=0.01,
        noise=0.05,
        eval_every=max(50, steps // 5),
        seed=cfg.seed,
        device=cfg.device,
    )
    model, meta = train_icl(icl_cfg, verbose=cfg.verbose)
    sweep = support_size_sweep(
        model,
        d_in=icl_cfg.d_in,
        support_sizes=support_sizes,
        n_query=icl_cfg.n_query,
        noise=icl_cfg.noise,
        n_tasks=256 if not cfg.quick else 64,
        seed=cfg.seed + 2024,
        device=cfg.device,
    )
    ensure_dir(cfg.artifacts_dir)
    torch.save(model.state_dict(), Path(cfg.artifacts_dir) / "icl_model.pt")
    return {
        "config": asdict(icl_cfg),
        "final": meta["final"],
        "train_seconds": meta["train_seconds"],
        "history": meta["history"],
        "sweep": sweep,
    }


# ---------------------------------------------------------------------------
# Experiment 2: analytic LoRA vs GD LoRA
# ---------------------------------------------------------------------------


def run_equivalence_experiment(
    sandbox: Sandbox, cfg: BenchmarkConfig
) -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    methods = (
        ("zero", {}),
        ("rrr", {"rank": 2}),
        ("spectral", {"rank": 2}),
        ("full", {}),
        ("gd_lora", {"rank": 2}),
        ("long_context", {}),
    )
    for task in HELDOUT_TASKS:
        for method, opts in methods:
            row = sandbox.evaluate(task, 6, method=method, rank=opts.get("rank"))
            rows.append(row)
            if cfg.verbose:
                print(
                    f"[equiv] {task.key:14s} {method:12s} "
                    f"MSE={row['mse']:.6f}  latency={row['latency_ms']:.2f} ms"
                )

    # low-rank ablation at r=1 (not part of the main figure)
    ablation: list[dict[str, Any]] = []
    for task in HELDOUT_TASKS:
        for method in ("rrr", "spectral"):
            row = sandbox.evaluate(task, 6, method=method, rank=1)
            ablation.append(row)

    return {"rows": rows, "r1_ablation": ablation}


# ---------------------------------------------------------------------------
# Experiment 3: rank recovery
# ---------------------------------------------------------------------------


def run_rank_experiment(cfg: BenchmarkConfig) -> dict[str, Any]:
    problem = make_rank_problem(
        n_train=96 if not cfg.quick else 48,
        n_eval=512 if not cfg.quick else 128,
        d_in=32,
        d_out=8,
        true_rank=2,
        noise=0.01,
        seed=cfg.seed + 3,
    )
    ranks = (1, 2, 3, 4, 6, 8)
    rows = evaluate_rank_sweep(
        problem,
        ranks=ranks,
        ridge=1e-6,
        one_step_lrs=(0.001, 0.005, 0.01, 0.05),
    )
    if cfg.verbose:
        for r in rows:
            print(
                f"[rank] {r['method']:10s} r={r['rank']}  "
                f"MSE={r['mse']:.6f}  train={r['train_mse']:.6f}"
            )
    return {"rows": rows, "true_rank": problem.true_rank}


# ---------------------------------------------------------------------------
# Experiment 4: pixels in the loop
# ---------------------------------------------------------------------------


def run_vision_experiment(cfg: BenchmarkConfig) -> dict[str, Any]:
    sandbox = Sandbox(
        SandboxConfig(
            seed=cfg.seed,
            device=cfg.device,
            artifacts_dir=cfg.artifacts_dir,
            use_vision=True,
            n_meta_pairs=240,
            n_eval_pairs=256,
            verbose=cfg.verbose,
        )
    )
    rows: list[dict[str, Any]] = []
    for task in HELDOUT_TASKS:
        for method in ("zero", "rrr", "full"):
            row = sandbox.evaluate(task, 8, method=method, rank=2)
            rows.append(row)
            if cfg.verbose:
                print(f"[vision] {task.key:14s} {method:6s} MSE={row['mse']:.6f}")
    sample_path = save_vision_sample(
        torch.tensor([0.6, 1.25]),
        torch.tensor([1.2, 0.6]),
        Path(cfg.out_dir) / "fig_vision_sample.png",
    )
    sample_img = (
        render_scene(torch.tensor([0.6, 1.25]), torch.tensor([1.2, 0.6]), size=48)[0]
        .permute(1, 2, 0)
        .numpy()
    )
    plot_vision(rows, Path(cfg.out_dir) / "fig_vision.png", sample=sample_img)
    return {
        "rows": rows,
        "encoder": sandbox.vision_metrics,
        "base": sandbox.base_metrics,
        "sample_path": sample_path,
    }


# ---------------------------------------------------------------------------
# Experiment 5: closed-loop arm tracking
# ---------------------------------------------------------------------------


def _rollout_path(
    q0: torch.Tensor,
    target: torch.Tensor,
    policy,
    *,
    task: ControlTask | None,
    sim: ArmSimulator,
    horizon: int,
) -> torch.Tensor:
    q = q0.clone()
    pts = []
    for _ in range(horizon):
        ee = forward_kinematics(q.unsqueeze(0))[0]
        pts.append(ee)
        if task is None:
            with torch.no_grad():
                v = policy(state_features(q.unsqueeze(0), target.unsqueeze(0)))[0]
        else:
            v = task.oracle_action((target - ee).unsqueeze(0))[0]
        q = sim.step(q, v)
    return torch.stack(pts)


def run_arm_experiment(
    sandbox: Sandbox, cfg: BenchmarkConfig
) -> dict[str, Any]:
    sim = ArmSimulator(horizon=cfg.arm_horizon)
    target = torch.tensor([1.2, 0.6])
    rows: list[dict[str, Any]] = []
    trajectories: dict[str, torch.Tensor] = {}
    bank: dict[str, LoRAFactors] = {}
    swap_times: list[float] = []

    for task in HELDOUT_TASKS:
        feat, act, _ = collect_trajectory_demos(
            task,
            6,
            encoder=None,
            sim=sim,
            seed=cfg.seed + 700,
            use_vision=False,
            pairs_per_demo=20,
        )
        policies: dict[str, Any] = {}
        latencies: dict[str, float] = {}

        policies["zero"] = lambda f: sandbox.head(f)
        latencies["zero"] = 0.0

        result = sandbox.translator.adapt(feat, act, method="rrr", rank=2)
        policies["rrr"] = sandbox.policy_from_result(result)
        latencies["rrr"] = result.diagnostics["total_ms"]
        bank[task.key] = result.factors

        full = sandbox.translator.adapt(feat, act, method="full")
        policies["full"] = sandbox.policy_from_result(full)
        latencies["full"] = full.diagnostics["total_ms"]

        gd = fit_gd_lora(sandbox.head, feat, act, rank=2, steps=400, seed=cfg.seed)
        policies["gd_lora"] = sandbox.policy_from_factors(gd.factors)
        latencies["gd_lora"] = gd.time_ms

        rng = np.random.default_rng(cfg.seed + 900)
        q0 = torch.stack([sample_joint_configuration(rng) for _ in range(cfg.n_episodes)])
        target_batch = target.unsqueeze(0).expand(cfg.n_episodes, 2)

        for method, policy in policies.items():
            track = sim.track_batch(
                q0,
                target_batch,
                policy,
                task,
                horizon=cfg.arm_horizon,
                ade_success=cfg.ade_success,
            )
            row = {
                "task": task.key,
                "split": task.split,
                "method": method,
                "success_rate": track["success_rate"],
                "reach_rate": track["reach_rate"],
                "mean_ade": track["mean_ade"],
                "mean_final_distance": track["mean_final_distance"],
                "latency_ms": latencies[method],
                "n_demos": 6,
                "n_pairs": int(feat.shape[0]),
                "adapter_bytes": int(bank[task.key].footprint_bytes()) if method in ("rrr", "full", "gd_lora") else 0,
            }
            rows.append(row)
            if cfg.verbose:
                print(
                    f"[arm] {task.key:14s} {method:8s} success={track['success_rate']:.2f} "
                    f"ADE={track['mean_ade']:.3f} latency={latencies[method]:.1f} ms"
                )

        if task.key == "rot_cw_strong":
            q_vis = sample_joint_configuration(np.random.default_rng(cfg.seed + 42))
            trajectories["oracle"] = _rollout_path(
                q_vis, target, None, task=task, sim=sim, horizon=cfg.arm_horizon
            )
            trajectories["zero"] = _rollout_path(
                q_vis, target, policies["zero"], task=None, sim=sim, horizon=cfg.arm_horizon
            )
            trajectories["rrr"] = _rollout_path(
                q_vis, target, policies["rrr"], task=None, sim=sim, horizon=cfg.arm_horizon
            )

    # Adapter hot-swap cost (merged / unmerged through the bank).
    from .lora import LoRABank

    head = sandbox.head
    bank_obj = LoRABank(head)
    for name, factors in bank.items():
        bank_obj.add(name, factors)
    for name in bank:
        _, ms = time_call(lambda n=name: bank_obj.activate(n), repeat=3, warmup=1)
        swap_times.append(ms)
    if bank:
        bank_obj.deactivate()

    return {
        "rows": rows,
        "trajectories": trajectories,
        "target": target,
        "swap_ms_mean": float(np.mean(swap_times)) if swap_times else 0.0,
        "swap_ms_max": float(np.max(swap_times)) if swap_times else 0.0,
    }


# ---------------------------------------------------------------------------
# Experiment 6: demonstration scaling
# ---------------------------------------------------------------------------


def run_demo_scaling_experiment(
    sandbox: Sandbox, cfg: BenchmarkConfig
) -> dict[str, Any]:
    sim = ArmSimulator(horizon=cfg.arm_horizon)
    target = torch.tensor([1.2, 0.6])
    rows: list[dict[str, Any]] = []
    demo_counts = (1, 2, 4, 8)
    for n_demos in demo_counts:
        for method in ("zero", "rrr"):
            for task in HELDOUT_TASKS:
                if method == "zero":
                    policy = lambda f: sandbox.head(f)
                    latency = 0.0
                    n_pairs = 0
                else:
                    feat, act, _ = collect_trajectory_demos(
                        task,
                        n_demos,
                        encoder=None,
                        sim=sim,
                        seed=cfg.seed + 1300,
                        use_vision=False,
                        pairs_per_demo=8,
                        action_noise=0.05,
                    )
                    result = sandbox.translator.adapt(feat, act, method="rrr", rank=2)
                    policy = sandbox.policy_from_result(result)
                    latency = result.diagnostics["total_ms"]
                    n_pairs = int(feat.shape[0])
                rng = np.random.default_rng(cfg.seed + 1500)
                q0 = torch.stack(
                    [
                        sample_joint_configuration(rng)
                        for _ in range(max(8, cfg.n_episodes // 2))
                    ]
                )
                track = sim.track_batch(
                    q0,
                    target.unsqueeze(0).expand(q0.shape[0], 2),
                    policy,
                    task,
                    horizon=cfg.arm_horizon,
                    ade_success=cfg.ade_success,
                )
                rows.append(
                    {
                        "task": task.key,
                        "method": method,
                        "n_demos": n_demos,
                        "n_pairs": n_pairs,
                        "success_rate": track["success_rate"],
                        "mean_ade": track["mean_ade"],
                        "latency_ms": latency,
                    }
                )
    # aggregate across tasks for the figure
    aggregated: list[dict[str, Any]] = []
    for n_demos in demo_counts:
        for method in ("zero", "rrr"):
            subset = [
                r
                for r in rows
                if r["n_demos"] == n_demos and r["method"] == method
            ]
            aggregated.append(
                {
                    "n_demos": n_demos,
                    "method": method,
                    "success_rate": float(np.mean([r["success_rate"] for r in subset])),
                    "mean_ade": float(np.mean([r["mean_ade"] for r in subset])),
                    "latency_ms": float(np.mean([r["latency_ms"] for r in subset])),
                }
            )
    return {"rows": rows, "aggregated": aggregated}


# ---------------------------------------------------------------------------
# Experiment 7: edge scaling
# ---------------------------------------------------------------------------


def run_edge_experiment(cfg: BenchmarkConfig) -> dict[str, Any]:
    from .lora import LinearActionHead

    torch.manual_seed(cfg.seed + 11)
    d_in, d_out, rank = 32, 8, 2
    n_queries = 512
    rows: list[dict[str, Any]] = []
    for n_context in (8, 16, 32, 64, 128, 256, 512):
        h = torch.randn(n_context, d_in)
        a = torch.randn(n_context, d_out)
        q = torch.randn(n_queries, d_in)
        head = LinearActionHead(d_in, d_out, weight=0.05 * torch.randn(d_out, d_in))
        translator = ICLToLoRATranslator(head, rank=rank, ridge=1e-6, method="rrr")
        result = translator.adapt(h, a)
        weight = (head.weight + result.delta).detach()

        _, ours_ms = time_call(lambda: q @ weight.T, repeat=7, warmup=2)
        _, attn_ms = time_call(lambda: (q @ h.T) @ a, repeat=7, warmup=2)
        rows.append(
            {
                "context_length": n_context,
                "ours_query_ms": ours_ms,
                "attention_query_ms": attn_ms,
                "adapter_bytes": int(result.factors.footprint_bytes()),
                "context_bytes": int(tensor_bytes(h, a)),
                "adapt_ms": float(result.diagnostics["total_ms"]),
            }
        )
        if cfg.verbose:
            print(
                f"[edge] N={n_context:4d}  ours={ours_ms:.4f} ms  "
                f"attention={attn_ms:.4f} ms  adapter={result.factors.footprint_bytes()} B"
            )
    return {"rows": rows}


# ---------------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------------


def _write_results_readme(summary: dict[str, Any], path: str | Path) -> None:
    env = summary["environment"]
    icl = summary.get("icl", {})
    equiv = summary.get("equivalence", {})
    eq_rows = equiv.get("rows", [])
    arm = summary.get("arm", {})
    arm_rows = arm.get("rows", [])
    edge = summary.get("edge", {}).get("rows", [])

    lines = [
        "# Benchmark results",
        "",
        "Generated by `python -m icl_lora.cli benchmark`. Everything below is a",
        "real artifact of the command, not a hand-edited table.",
        "",
        "## Environment",
        "",
        f"- Python {env['python']} on {env['platform']} ({env['machine']})",
        f"- Torch {env['torch']}, NumPy {env['numpy']}, threads {env['torch_threads']}",
        f"- CUDA {env['cuda']}, MPS {env['mps']}",
        "",
    ]
    if icl:
        final = icl["final"]
        lines += [
            "## ICL pretraining",
            "",
            f"- learned reader MSE: **{final['mse_model']:.4f}**",
            f"- closed-form ridge MSE: **{final['mse_ridge']:.4f}** (lambda={final['ridge_lambda']})",
            f"- one-step gradient MSE: **{final['mse_one_step_gd']:.4f}**",
            f"- zero-shot mean predictor MSE: **{final['mse_zero']:.4f}**",
            f"- training time: {icl['train_seconds']:.1f} s",
            "",
            "![ICL sweep](fig_icl_sweep.png)",
            "",
        ]
    if eq_rows:
        methods = []
        for m in ("zero", "rrr", "spectral", "full", "gd_lora", "long_context"):
            subset = [r for r in eq_rows if r["method"] == m]
            if subset:
                methods.append(
                    (
                        m,
                        _mean(subset, "mse"),
                        _mean(subset, "latency_ms"),
                        int(np.mean([r["adapter_bytes"] for r in subset])),
                    )
                )
        table = markdown_table(
            [[m, f"{mse:.2e}", f"{lat:.2f}", f"{b}"] for m, mse, lat, b in methods],
            ["method", "held-out MSE", "adapt (ms)", "adapter bytes"],
        )
        lines += [
            "## Analytic LoRA vs gradient-descent LoRA",
            "",
            "Mean over the three held-out tasks, six demonstration pairs per task.",
            "",
            table,
            "",
            "![equivalence](fig_equivalence.png)",
            "",
        ]
    rank_rows = summary.get("rank", {}).get("rows", [])
    if rank_rows:
        rank_table = []
        for r in (1, 2, 4, 8):
            cells = [str(r)]
            for method in ("rrr", "spectral", "one_step"):
                match = [
                    x for x in rank_rows if x["method"] == method and x["rank"] == r
                ]
                cells.append(f"{match[0]['mse']:.2e}" if match else "-")
            rank_table.append(cells)
        lines += [
            "## Rank recovery",
            "",
            markdown_table(
                rank_table,
                ["rank", "RRR", "spectral", "one-step (tuned)"],
            ),
            "",
            "![rank](fig_rank_sweep.png)",
            "",
        ]
    vision_rows = summary.get("vision", {}).get("rows", [])
    if vision_rows:
        vision_table = []
        for task in sorted({r["task"] for r in vision_rows}):
            cells = [task]
            for method in ("zero", "rrr"):
                match = [r for r in vision_rows if r["task"] == task and r["method"] == method]
                cells.append(f"{match[0]['mse']:.4f}" if match else "-")
            vision_table.append(cells)
        enc = summary["vision"].get("encoder", {})
        lines += [
            "## Pixels in the loop",
            "",
            f"Frozen CNN coordinate readout validation MSE: "
            f"{enc.get('val_mse', float('nan')):.2e}.",
            "",
            markdown_table(vision_table, ["task", "zero-shot MSE", "RRR MSE"]),
            "",
            "![vision](fig_vision.png)",
            "",
        ]
    if arm_rows:
        lines += ["## Closed-loop arm", ""]
        for m in ("zero", "rrr", "gd_lora"):
            subset = [r for r in arm_rows if r["method"] == m]
            if not subset:
                continue
            lines.append(
                f"- **{m}**: success {_mean(subset, 'success_rate'):.2f}, "
                f"ADE {_mean(subset, 'mean_ade'):.3f}, "
                f"adapt {_mean(subset, 'latency_ms'):.1f} ms"
            )
        lines += [
            f"- adapter hot-swap: {summary.get('arm', {}).get('swap_ms_mean', float('nan')):.3f} ms mean",
            "",
            "![arm](fig_arm_tracking.png)",
            "",
            "![trajectories](fig_trajectories.png)",
            "",
        ]
    demo_rows = summary.get("demo_scaling", {}).get("aggregated", [])
    if demo_rows:
        demo_table = []
        for n in sorted({r["n_demos"] for r in demo_rows}):
            cells = [str(n)]
            for method in ("zero", "rrr"):
                match = [r for r in demo_rows if r["n_demos"] == n and r["method"] == method]
                cells.append(
                    f"{match[0]['success_rate']:.2f} / {match[0]['mean_ade']:.3f}"
                    if match
                    else "-"
                )
            demo_table.append(cells)
        lines += [
            "## Demonstration scaling",
            "",
            markdown_table(demo_table, ["demos", "zero success/ADE", "RRR success/ADE"]),
            "",
            "![demo](fig_demo_scaling.png)",
            "",
        ]
    if edge:
        last = edge[-1]
        lines += [
            "## Edge cost",
            "",
            f"At context length {last['context_length']}, the merged rank-2 adapter "
            f"costs {last['ours_query_ms']:.4f} ms/query vs "
            f"{last['attention_query_ms']:.4f} ms/query for long-context attention, "
            f"and stores {last['adapter_bytes']} B vs {last['context_bytes']} B.",
            "",
            "![edge](fig_edge_scaling.png)",
            "",
        ]
    lines += [
        "## Reproduce",
        "",
        "```bash",
        "python -m icl_lora.cli benchmark --out results",
        "```",
        "",
        f"Peak process RSS after the run: {env['peak_rss_mb']:.0f} MiB.",
        f"Total wall time: {summary.get('wall_seconds', float('nan')):.1f} s.",
        "",
    ]
    Path(path).write_text("\n".join(lines), encoding="utf-8")


def run_all(cfg: BenchmarkConfig | None = None) -> dict[str, Any]:
    cfg = cfg or BenchmarkConfig()
    set_seed(cfg.seed)
    out = ensure_dir(cfg.out_dir)
    _artifacts = ensure_dir(cfg.artifacts_dir)
    t_start = time.perf_counter()
    summary: dict[str, Any] = {
        "config": asdict(cfg),
        "environment": _environment(),
    }

    if cfg.verbose:
        print("=" * 72)
        print("ICL-LoRA Control benchmark")
        print("=" * 72)

    icl = run_icl_experiment(cfg)
    summary["icl"] = icl
    _write_csv(icl["sweep"], out / "icl_sweep.csv")
    plot_icl_sweep(icl["sweep"], out / "fig_icl_sweep.png")

    # State-mode sandbox: exact features isolate the adaptation primitive.
    state_sandbox = Sandbox(
        SandboxConfig(
            seed=cfg.seed,
            device=cfg.device,
            artifacts_dir=cfg.artifacts_dir,
            use_vision=False,
            n_meta_pairs=240 if not cfg.quick else 80,
            n_eval_pairs=256 if not cfg.quick else 96,
            verbose=cfg.verbose,
        )
    )
    summary["state_sandbox"] = state_sandbox.describe()

    equiv = run_equivalence_experiment(state_sandbox, cfg)
    summary["equivalence"] = equiv
    _write_csv(equiv["rows"], out / "equivalence.csv")
    _write_csv(equiv["r1_ablation"], out / "rank1_ablation.csv")
    plot_equivalence(equiv["rows"], out / "fig_equivalence.png")

    rank = run_rank_experiment(cfg)
    summary["rank"] = rank
    _write_csv(rank["rows"], out / "rank_sweep.csv")
    plot_rank_sweep(rank["rows"], out / "fig_rank_sweep.png", true_rank=rank["true_rank"])

    if cfg.run_vision:
        vision = run_vision_experiment(cfg)
        summary["vision"] = vision
        _write_csv(vision["rows"], out / "vision.csv")

    arm = run_arm_experiment(state_sandbox, cfg)
    summary["arm"] = arm
    _write_csv(arm["rows"], out / "arm_tracking.csv")
    plot_arm_tracking(arm["rows"], out / "fig_arm_tracking.png")
    if arm["trajectories"]:
        plot_trajectories(
            arm["trajectories"],
            arm["target"],
            out / "fig_trajectories.png",
            title="Held-out 'strong clockwise curve'",
        )

    scaling = run_demo_scaling_experiment(state_sandbox, cfg)
    summary["demo_scaling"] = scaling
    _write_csv(scaling["rows"], out / "demo_scaling.csv")
    plot_demo_scaling(scaling["aggregated"], out / "fig_demo_scaling.png")

    edge = run_edge_experiment(cfg)
    summary["edge"] = edge
    _write_csv(edge["rows"], out / "edge_scaling.csv")
    plot_edge_scaling(edge["rows"], out / "fig_edge_scaling.png")

    summary["wall_seconds"] = time.perf_counter() - t_start
    summary["environment"]["peak_rss_mb"] = peak_rss_mb()
    json_dump(summary, out / "summary.json")
    _write_results_readme(summary, out / "README.md")

    if cfg.verbose:
        print("=" * 72)
        print(f"done in {summary['wall_seconds']:.1f}s -> {out}")
        print("=" * 72)
    return summary
