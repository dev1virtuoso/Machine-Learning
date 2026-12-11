"""Few-shot LoRA fine-tuning comparison on the VLA surrogate.

This module implements the Phase-2 protocol: freeze a pretrained VLA, adapt it
to a few held-out demonstrations from the shifted visual domain, and compare
initialisation strategies under an *identical* step budget and data budget.

Strategies
----------
``pretrained``          no adaptation (zero-shot reference).
``zero``                standard LoRA, ``B = 0``.
``gaussian``            Gaussian LoRA factors, with the scale tuned on the demo
                        flow-matching loss (same grid size as the analytic
                        initialiser).
``analytic_output_only``forward-only closed-form init of the final action
                        readout from the direct velocity residual (no backward).
``analytic_all``        one-backward, per-layer closed-form RRR init.
``analytic_all_extended``same init, ``extended_factor`` x more optimisation steps
                        (convergence-speed probe).
``head_only``           full fine-tuning of the final action projection
                        (reference point, lower LR).
``full_last_block``     full fine-tuning of the last DiT block + readout
                        (reference point, lower LR).

All hyper-parameters (rank, steps, LR, grids) live in :class:`AdaptConfig` and can
be overridden from ``configs/vla_tiny.yaml`` or the CLI.
"""

from __future__ import annotations

import copy
import time
from dataclasses import asdict, dataclass, field
from typing import Any, Sequence

import numpy as np
import torch
import torch.nn as nn

from .analytic_init import DEFAULT_ETA_GRID, AnalyticInitializer
from .data import ChunkDataset, VLADataset, sample_episode_indices
from .lora_all import (
    count_lora_parameters,
    count_total_parameters,
    initial_delta_norms,
    inject_lora,
    lora_parameters,
    set_lora_deltas,
)
from .model import VLAModel, gather_chunks, make_flow_batch

STRATEGIES: tuple[str, ...] = (
    "pretrained",
    "zero",
    "gaussian",
    "analytic_output_only",
    "analytic_all",
    "analytic_all_extended",
    "head_only",
    "full_last_block",
)
LORA_STRATEGIES: tuple[str, ...] = ("zero", "gaussian", "analytic_output_only", "analytic_all", "analytic_all_extended")
ANALYTIC_STRATEGIES: dict[str, str] = {
    "analytic_output_only": "output_only",
    "analytic_all": "gradient_all",
    "analytic_all_extended": "gradient_all",
}

DEFAULT_GAUSSIAN_SCALES: tuple[float, ...] = (0.0, 0.02, 0.05, 0.1, 0.2, 0.5)


@dataclass
class AdaptConfig:
    """Fine-tuning and evaluation configuration."""

    rank: int = 8
    alpha: float = 8.0
    steps: int = 60
    extended_factor: int = 3
    batch_size: int = 32
    lr: float = 3e-3
    head_lr: float = 1e-3
    full_block_lr: float = 1e-4
    grad_clip: float = 1.0
    n_demos: tuple[int, ...] = (4, 8, 16, 32)
    seeds: tuple[int, ...] = (0, 1, 2)
    strategies: tuple[str, ...] = STRATEGIES
    eta_grid: tuple[float, ...] = DEFAULT_ETA_GRID
    gaussian_scales: tuple[float, ...] = DEFAULT_GAUSSIAN_SCALES
    ridge: float = 1e-4
    probe_chunks: int = 32
    eval_chunks: int = 48
    eval_episodes: int = 24
    flow_steps_eval: int = 8
    threshold_ratio: float = 0.85
    success_tol: float = 0.09
    probe_seed: int = 0
    threads: int = 4
    quick: bool = False

    def __post_init__(self) -> None:
        self.n_demos = tuple(int(n) for n in self.n_demos)
        self.seeds = tuple(int(s) for s in self.seeds)
        self.strategies = tuple(self.strategies)
        self.eta_grid = tuple(float(e) for e in self.eta_grid)
        self.gaussian_scales = tuple(float(s) for s in self.gaussian_scales)
        unknown = set(self.strategies) - set(STRATEGIES)
        if unknown:
            raise ValueError(f"unknown strategies: {sorted(unknown)}")
        if min(self.n_demos) <= 0:
            raise ValueError("n_demos must be positive")

    @classmethod
    def from_dict(cls, cfg: dict[str, Any] | None) -> "AdaptConfig":
        cfg = dict(cfg or {})
        known = set(cls.__dataclass_fields__)
        unknown = set(cfg) - known
        if unknown:
            raise KeyError(f"unknown AdaptConfig fields: {sorted(unknown)}")
        return cls(**cfg)

    def steps_for(self, strategy: str) -> int:
        if strategy == "analytic_all_extended":
            return int(self.steps * self.extended_factor)
        return int(self.steps)


# ---------------------------------------------------------------------------
# Probing / evaluation helpers
# ---------------------------------------------------------------------------


def select_demo_episodes(
    dataset: VLADataset, n_demos: int, seed: int
) -> np.ndarray:
    """Deterministically sample ``n_demos`` episodes from the held-out demo pool."""
    pool = dataset.demo_pool_indices()
    rng = np.random.default_rng([int(seed), int(n_demos), 11])
    return sample_episode_indices(pool, int(n_demos), rng)


def select_test_episodes(dataset: VLADataset, seed: int, n: int | None = None, cap: int = 24) -> np.ndarray:
    """Deterministically sample held-out *test* episodes (never used for adaptation)."""
    pool = dataset.test_indices()
    rng = np.random.default_rng([int(seed), 29])
    count = min(len(pool), n or cap)
    return sample_episode_indices(pool, count, rng)


def make_probe_batch(
    dataset: VLADataset,
    demo_episodes: np.ndarray,
    *,
    max_chunks: int = 32,
    seed: int = 0,
) -> dict[str, torch.Tensor]:
    """Fixed demo chunk batch used for init selection and loss-curve probing."""
    chunks = ChunkDataset(dataset, "heldout", demo_episodes)
    rng = np.random.default_rng([int(seed), 41])
    index = np.arange(len(chunks))
    if len(index) > max_chunks:
        index = np.sort(rng.choice(index, size=max_chunks, replace=False))
    return gather_chunks(chunks, index)


def probe_loss(model: VLAModel, probe: dict[str, torch.Tensor], *, seed: int = 0) -> float:
    """Deterministic flow-matching loss on the probe batch (used for tuning)."""
    model.eval()
    generator = torch.Generator().manual_seed(int(seed))
    batch = make_flow_batch(probe["action"], generator=generator, n_times=1)
    with torch.no_grad():
        pred = model(probe["obs"], probe["tokens"], batch["x_t"], batch["t"])
        return float(torch.nn.functional.mse_loss(pred, batch["velocity"]))


@torch.no_grad()
def evaluate_model(
    model: VLAModel,
    dataset: VLADataset,
    test_episodes: np.ndarray,
    cfg: AdaptConfig,
) -> dict[str, float]:
    """Open-loop chunk ADE plus a re-observed episode success rate.

    The success metric rolls the policy out for the full episode horizon.  At
    every step it re-observes the *expert's* rendered frame and executes the
    predicted action one step at a time, accumulating end-effector delta.  It is
    therefore an *open-loop* rollout with re-observation (execution errors do not
    change future images); true closed-loop dynamics are out of scope for the
    scripted surrogate.  Success is ``||ee_final - target|| <= success_tol``.
    """
    model.eval()
    max_step = float(dataset.meta["max_step"])
    horizon = dataset.horizon
    # --- chunk-level action error (ADE) -----------------------------------
    chunks = ChunkDataset(dataset, "heldout", test_episodes)
    index = np.arange(len(chunks))
    if len(index) > cfg.eval_chunks:
        rng = np.random.default_rng([7, 41])
        index = np.sort(rng.choice(index, size=cfg.eval_chunks, replace=False))
    batch = gather_chunks(chunks, index)
    noise = torch.randn(
        batch["action"].shape, generator=torch.Generator().manual_seed(1234)
    )
    pred = model.sample_actions(
        batch["obs"], batch["tokens"], n_steps=cfg.flow_steps_eval, noise=noise
    )
    ade = float((pred - batch["action"]).abs().mean())
    pos_ade = float((pred[..., :2] - batch["action"][..., :2]).abs().mean() * max_step)

    # --- episode-level success (re-observed open-loop rollout) ------------
    episodes = np.asarray(test_episodes, dtype=np.int64)[: cfg.eval_episodes]
    obs = torch.from_numpy(dataset.obs[episodes]).float().permute(0, 1, 4, 2, 3) / 255.0
    tokens = torch.from_numpy(dataset.tokens[episodes]).long()
    ee = torch.from_numpy(dataset.ee_traj[episodes, 0]).float()
    target = torch.from_numpy(dataset.target[episodes]).float()
    for t in range(horizon):
        noise = torch.randn(
            len(episodes),
            int(dataset.meta["chunk"]),
            dataset.actions.shape[-1],
            generator=torch.Generator().manual_seed(1234 + t),
        )
        predicted = model.sample_actions(obs[:, t], tokens, n_steps=cfg.flow_steps_eval, noise=noise)
        step = predicted[:, 0, :2].clamp(-1.0, 1.0) * max_step
        ee = ee + step
    distances = torch.linalg.vector_norm(ee - target, dim=-1)
    return {
        "ade": ade,
        "pos_ade": pos_ade,
        "success_rate": float((distances <= cfg.success_tol).float().mean()),
        "mean_final_distance": float(distances.mean()),
    }


# ---------------------------------------------------------------------------
# Strategy-specific initialisation
# ---------------------------------------------------------------------------


def set_gaussian_init(
    model: VLAModel,
    wrappers: dict[str, Any],
    scale: float,
    *,
    seed: int,
) -> None:
    """Deterministically re-draw a Gaussian init at relative scale ``scale``.

    The same generator seed is used for every scale, so changing ``scale`` only
    rescales the *same* random delta: the grid search never confounds the scale
    with a different random draw.
    """
    for index, wrapper in enumerate(wrappers.values()):
        wrapper.reset_parameters(
            "gaussian",
            gaussian_scale=float(scale),
            generator=torch.Generator().manual_seed(int(seed) * 100003 + index),
        )


def tune_gaussian_init(
    model: VLAModel,
    wrappers: dict[str, Any],
    probe: dict[str, torch.Tensor],
    cfg: AdaptConfig,
    *,
    seed: int,
) -> dict[str, Any]:
    """Grid-search the Gaussian initialisation scale on the demo probe loss."""
    losses: dict[str, float] = {}
    best_scale, best_loss = 0.0, float("inf")
    for scale in cfg.gaussian_scales:
        set_gaussian_init(model, wrappers, scale, seed=seed)
        loss = probe_loss(model, probe, seed=cfg.probe_seed)
        losses[f"{scale:g}"] = loss
        if loss < best_loss - 1e-12 or (
            abs(loss - best_loss) <= 1e-12 and scale < best_scale
        ):
            best_scale, best_loss = float(scale), loss
    set_gaussian_init(model, wrappers, best_scale, seed=seed)
    deltas = {name: wrapper.delta().detach().clone() for name, wrapper in wrappers.items()}
    return {
        "gaussian_scale": best_scale,
        "gaussian_losses": losses,
        "init_deltas": deltas,
        "init_meta": {"mode": "gaussian", "scale": best_scale, "losses": losses,
                      "probe_loss_before": losses.get("0", None)},
    }


def compute_analytic_init(
    pretrained: VLAModel,
    probe: dict[str, torch.Tensor],
    cfg: AdaptConfig,
    *,
    mode: str,
    seed: int,
) -> dict[str, Any]:
    """Run the analytic initialiser on a temporary copy and return its deltas."""
    model = copy.deepcopy(pretrained)
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    wrappers = inject_lora(
        model,
        cfg.rank,
        target="action_expert",
        alpha=cfg.alpha,
        init="zero",
        seed=int(seed),
    )
    initializer = AnalyticInitializer(
        model,
        wrappers,
        ridge=cfg.ridge,
        eta_grid=cfg.eta_grid,
        probe_seed=cfg.probe_seed,
        n_times=2,
    )
    result = initializer.fit(probe, mode=mode)
    deltas = {name: delta.detach().clone() for name, delta in result.deltas.items()}
    return {
        "init_deltas": deltas,
        "init_meta": result.to_dict(),
        "probe_loss_before": result.probe_loss_before,
        "probe_loss_after": result.probe_loss_after,
    }


# ---------------------------------------------------------------------------
# One adaptation run
# ---------------------------------------------------------------------------


def _unfreeze(model: VLAModel, strategy: str) -> list[nn.Parameter]:
    """Freeze everything then unfreeze the strategy's full-parameter subset."""
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    if strategy == "head_only":
        modules = [model.action_expert.out]
    elif strategy == "full_last_block":
        expert = model.action_expert
        modules = [
            expert.blocks[-1],
            expert.norm_out,
            expert.ada_out,
            expert.out,
        ]
    else:
        raise ValueError(f"no full-parameter subset for strategy {strategy!r}")
    params: list[nn.Parameter] = []
    for module in modules:
        for parameter in module.parameters():
            parameter.requires_grad_(True)
            params.append(parameter)
    return params


def run_adaptation(
    pretrained: VLAModel,
    dataset: VLADataset,
    *,
    strategy: str,
    n_demos: int,
    seed: int,
    cfg: AdaptConfig,
    demo_episodes: np.ndarray | None = None,
    test_episodes: np.ndarray | None = None,
    threshold: float | None = None,
    precomputed_init: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Run one strategy / data-budget / seed fine-tuning experiment.

    Returns a flat metric row plus the full probe-loss curve (the curve is kept
    out of the CSV but persisted to JSON by the orchestrator).
    """
    if strategy not in STRATEGIES:
        raise ValueError(f"unknown strategy {strategy!r}")
    torch.set_num_threads(max(1, cfg.threads))
    start = time.perf_counter()
    torch.manual_seed(int(seed) * 1009 + int(n_demos) * 17 + 3)

    model = copy.deepcopy(pretrained)
    model.eval()
    demo_episodes = (
        select_demo_episodes(dataset, n_demos, seed) if demo_episodes is None else demo_episodes
    )
    if len(demo_episodes) == 0:
        # Zero-shot reference: there is no adaptation set, but the probe batch
        # and metrics still use a small fixed slice of the demo pool.
        pool = dataset.demo_pool_indices()
        demo_episodes = pool[: min(4, len(pool))]
    test_episodes = (
        select_test_episodes(dataset, seed, cap=cfg.eval_episodes)
        if test_episodes is None
        else test_episodes
    )
    probe = make_probe_batch(dataset, demo_episodes, max_chunks=cfg.probe_chunks, seed=cfg.probe_seed)
    demo_chunks = ChunkDataset(dataset, "heldout", demo_episodes)
    init_zero = probe_loss(pretrained, probe, seed=cfg.probe_seed)
    if threshold is None:
        threshold = cfg.threshold_ratio * init_zero

    # --- initialisation ---------------------------------------------------
    init_meta: dict[str, Any] = {"mode": "none"}
    wrappers: dict[str, Any] = {}
    trainable: list[nn.Parameter] = []
    lr = cfg.lr
    if strategy in LORA_STRATEGIES:
        for parameter in model.parameters():
            parameter.requires_grad_(False)
        wrappers = inject_lora(
            model,
            cfg.rank,
            target="action_expert",
            alpha=cfg.alpha,
            init="zero",
            seed=int(seed) * 31 + int(n_demos),
        )
        if strategy == "gaussian":
            tuned = (
                precomputed_init
                if precomputed_init is not None
                else tune_gaussian_init(model, wrappers, probe, cfg, seed=seed)
            )
            if precomputed_init is not None:
                set_lora_deltas(model, tuned["init_deltas"])
            init_meta = dict(tuned["init_meta"])
        elif strategy.startswith("analytic"):
            tuned = precomputed_init
            if tuned is None:
                mode = ANALYTIC_STRATEGIES[strategy]
                tuned = compute_analytic_init(pretrained, probe, cfg, mode=mode, seed=seed)
            set_lora_deltas(model, tuned["init_deltas"])
            init_meta = dict(tuned["init_meta"])
        trainable = lora_parameters(model)
        lr = cfg.lr
    elif strategy in ("head_only", "full_last_block"):
        trainable = _unfreeze(model, strategy)
        lr = cfg.head_lr if strategy == "head_only" else cfg.full_block_lr
    elif strategy == "pretrained":
        trainable = []
    else:  # pragma: no cover - defensive
        raise ValueError(strategy)

    total_params = count_total_parameters(model)
    trainable_params = sum(p.numel() for p in trainable)
    init_loss = probe_loss(model, probe, seed=cfg.probe_seed)
    delta_norms = initial_delta_norms(model) if wrappers else {"__total__": 0.0}
    curve: list[float] = [init_loss]
    curve_steps: list[int] = [0]

    # --- fine-tuning loop -------------------------------------------------
    steps = cfg.steps_for(strategy)
    if strategy != "pretrained":
        optimizer = torch.optim.Adam(trainable, lr=lr, betas=(0.9, 0.999))
        batch_generator = torch.Generator().manual_seed(
            int(seed) * 7919 + int(n_demos) * 131 + sum(map(ord, strategy))
        )
        flow_generator = torch.Generator().manual_seed(
            int(seed) * 104729 + int(n_demos) * 1009 + 7
        )
        model.train()
        n_chunks = len(demo_chunks)
        batch_size = min(cfg.batch_size, n_chunks)
        for _step in range(steps):
            if n_chunks > batch_size:
                index = torch.randint(
                    0, n_chunks, (batch_size,), generator=batch_generator
                ).numpy()
            else:
                index = np.arange(n_chunks)
            batch = gather_chunks(demo_chunks, index)
            flow = make_flow_batch(batch["action"], generator=flow_generator, n_times=1)
            pred = model(batch["obs"], batch["tokens"], flow["x_t"], flow["t"])
            loss = torch.nn.functional.mse_loss(pred, flow["velocity"])
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            if cfg.grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(trainable, cfg.grad_clip)
            optimizer.step()
            curve.append(probe_loss(model, probe, seed=cfg.probe_seed))
            curve_steps.append(_step + 1)

    # --- evaluation -------------------------------------------------------
    metrics = evaluate_model(model, dataset, test_episodes, cfg)
    threshold_hits = [step for step, value in zip(curve_steps, curve) if value <= threshold]
    steps_to_threshold = int(threshold_hits[0]) if threshold_hits else None
    final_loss = float(curve[-1])
    row: dict[str, Any] = {
        "strategy": strategy,
        "n_demos": int(n_demos),
        "seed": int(seed),
        "n_demo_episodes": int(len(demo_episodes)) if strategy != "pretrained" else 0,
        "steps": int(steps),
        "init_loss": float(init_loss),
        "loss_step_1": float(curve[1]) if len(curve) > 1 else float(init_loss),
        "loss_step_5": float(curve[min(5, len(curve) - 1)]),
        "loss_step_10": float(curve[min(10, len(curve) - 1)]),
        "loss_step_20": float(curve[min(20, len(curve) - 1)]),
        "loss_step_40": float(curve[min(40, len(curve) - 1)]),
        "final_loss": final_loss,
        "best_loss": float(min(curve)),
        "loss_reduction": float(init_loss - final_loss),
        "threshold": float(threshold),
        "steps_to_threshold": steps_to_threshold,
        "ade": metrics["ade"],
        "pos_ade": metrics["pos_ade"],
        "success_rate": metrics["success_rate"],
        "mean_final_distance": metrics["mean_final_distance"],
        "wall_clock_s": float(time.perf_counter() - start),
        "trainable_params": int(trainable_params),
        "total_params": int(total_params),
        "param_fraction": float(trainable_params) / max(1, total_params),
        "init_delta_norm": float(delta_norms.get("__total__", 0.0)),
        "init_type": init_meta.get("mode", "none"),
        "eta": init_meta.get("eta"),
        "gaussian_scale": init_meta.get("gaussian_scale", init_meta.get("scale")),
        "probe_loss_before": init_meta.get("probe_loss_before"),
        "probe_loss_after": init_meta.get("probe_loss_after"),
        "init_wall_clock_s": init_meta.get("wall_clock_s"),
        "uses_backward_for_init": init_meta.get("uses_backward"),
        "zero_shot_probe_loss": float(init_zero),
    }
    return {"row": row, "curve": curve, "curve_steps": curve_steps, "init_meta": init_meta}


# ---------------------------------------------------------------------------
# Grid orchestration
# ---------------------------------------------------------------------------


def run_grid(
    pretrained: VLAModel,
    dataset: VLADataset,
    cfg: AdaptConfig,
    *,
    verbose: bool = True,
) -> dict[str, Any]:
    """Run the full strategy x data-budget x seed grid.

    Analytic and Gaussian initialisations are computed once per
    ``(n_demos, seed)`` and shared across strategies that use them, so the
    comparison is paired and the initialisation cost is not paid twice.

    Returns:
        Dict with ``rows`` (list of scalar metric rows), ``curves`` (per-run loss
        curves keyed by ``strategy|n_demos|seed``), ``timing`` and
        ``n_runs``.
    """
    torch.set_num_threads(max(1, cfg.threads))
    start = time.perf_counter()
    rows: list[dict[str, Any]] = []
    curves: dict[str, dict[str, Any]] = {}
    n_runs = 0
    for seed in cfg.seeds:
        test_episodes = select_test_episodes(dataset, seed, cap=cfg.eval_episodes)
        # Zero-shot reference (one row per seed; n_demos is not applicable).
        if "pretrained" in cfg.strategies:
            run = run_adaptation(
                pretrained,
                dataset,
                strategy="pretrained",
                n_demos=0,
                seed=seed,
                cfg=cfg,
                test_episodes=test_episodes,
            )
            rows.append(run["row"])
            curves[f"pretrained|0|{seed}"] = {
                "steps": run["curve_steps"],
                "loss": run["curve"],
            }
            n_runs += 1
            if verbose:
                print(
                    f"[adapt] seed {seed} pretrained          "
                    f"ade {run['row']['ade']:.4f}  success {run['row']['success_rate']:.3f}  "
                    f"probe {run['row']['init_loss']:.4f}"
                )
        for n_demos in cfg.n_demos:
            demo_episodes = select_demo_episodes(dataset, n_demos, seed)
            probe = make_probe_batch(
                dataset, demo_episodes, max_chunks=cfg.probe_chunks, seed=cfg.probe_seed
            )
            zero_init = probe_loss(pretrained, probe, seed=cfg.probe_seed)
            threshold = cfg.threshold_ratio * zero_init
            cache: dict[str, dict[str, Any]] = {}
            for strategy in cfg.strategies:
                if strategy == "pretrained":
                    continue
                precomputed = None
                if strategy == "gaussian":
                    if "gaussian" not in cache:
                        tmp = _fresh_lora_model(pretrained, cfg, seed)
                        cache["gaussian"] = tune_gaussian_init(
                            tmp, _wrappers_of(tmp), probe, cfg, seed=seed
                        )
                    precomputed = cache["gaussian"]
                elif strategy.startswith("analytic"):
                    mode = ANALYTIC_STRATEGIES[strategy]
                    if mode not in cache:
                        cache[mode] = compute_analytic_init(
                            pretrained, probe, cfg, mode=mode, seed=seed
                        )
                    precomputed = cache[mode]
                run = run_adaptation(
                    pretrained,
                    dataset,
                    strategy=strategy,
                    n_demos=n_demos,
                    seed=seed,
                    cfg=cfg,
                    demo_episodes=demo_episodes,
                    test_episodes=test_episodes,
                    threshold=threshold,
                    precomputed_init=precomputed,
                )
                row = run["row"]
                rows.append(row)
                key = f"{strategy}|{n_demos}|{seed}"
                curves[key] = {"steps": run["curve_steps"], "loss": run["curve"]}
                n_runs += 1
                if verbose:
                    eta = row["eta"]
                    scale = row["gaussian_scale"]
                    tag = ""
                    if eta is not None:
                        tag = f" eta={eta:g}"
                    elif scale is not None:
                        tag = f" scale={scale:g}"
                    print(
                        f"[adapt] seed {seed} n={n_demos:2d} {strategy:24s} "
                        f"init {row['init_loss']:.4f} -> final {row['final_loss']:.4f}  "
                        f"ade {row['ade']:.4f}  succ {row['success_rate']:.3f}"
                        f"{tag}  ({row['wall_clock_s']:.2f}s)"
                    )
    elapsed = time.perf_counter() - start
    return {
        "rows": rows,
        "curves": curves,
        "n_runs": n_runs,
        "wall_clock_s": elapsed,
    }


def _wrappers_of(model: VLAModel) -> dict[str, Any]:
    from .lora_all import lora_wrappers

    return lora_wrappers(model)


def _fresh_lora_model(pretrained: VLAModel, cfg: AdaptConfig, seed: int) -> VLAModel:
    """A frozen model copy with zero-initialised LoRA wrappers (for init tuning)."""
    model = copy.deepcopy(pretrained)
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    inject_lora(
        model,
        cfg.rank,
        target="action_expert",
        alpha=cfg.alpha,
        init="zero",
        seed=int(seed),
    )
    return model


def aggregate_rows(rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate scalar rows into per-strategy x n_demos mean/std statistics."""
    import math

    grouped: dict[tuple[str, int], list[dict[str, Any]]] = {}
    for row in rows:
        grouped.setdefault((str(row["strategy"]), int(row["n_demos"])), []).append(row)

    def _stats(values: list[float]) -> dict[str, float]:
        clean = [v for v in values if v is not None and not (isinstance(v, float) and math.isnan(v))]
        if not clean:
            return {"mean": float("nan"), "std": float("nan"), "n": 0}
        mean = float(np.mean(clean))
        std = float(np.std(clean, ddof=1)) if len(clean) > 1 else 0.0
        return {"mean": mean, "std": std, "n": len(clean)}

    aggregated: dict[str, Any] = {}
    for (strategy, n_demos), group in sorted(grouped.items()):
        entry = {
            "n_demos": n_demos,
            "seeds": [int(g["seed"]) for g in group],
            "init_loss": _stats([g["init_loss"] for g in group]),
            "final_loss": _stats([g["final_loss"] for g in group]),
            "best_loss": _stats([g["best_loss"] for g in group]),
            "loss_reduction": _stats([g["loss_reduction"] for g in group]),
            "ade": _stats([g["ade"] for g in group]),
            "pos_ade": _stats([g["pos_ade"] for g in group]),
            "success_rate": _stats([g["success_rate"] for g in group]),
            "steps_to_threshold": _stats(
                [float(g["steps_to_threshold"]) for g in group if g["steps_to_threshold"] is not None]
            ),
            "n_threshold_hits": int(sum(g["steps_to_threshold"] is not None for g in group)),
            "wall_clock_s": _stats([g["wall_clock_s"] for g in group]),
            "trainable_params": int(group[0]["trainable_params"]),
            "param_fraction": float(group[0]["param_fraction"]),
            "eta": _stats([float(g["eta"]) for g in group if g["eta"] is not None]),
            "gaussian_scale": _stats(
                [float(g["gaussian_scale"]) for g in group if g["gaussian_scale"] is not None]
            ),
        }
        aggregated.setdefault(strategy, {})[str(n_demos)] = entry
    return aggregated


def relative_improvements(aggregated: dict[str, Any], baseline: str = "zero") -> dict[str, Any]:
    """Relative reduction of final loss and ADE vs ``baseline`` per data budget."""
    import math

    def _finite(value: Any) -> float | None:
        try:
            v = float(value)
        except (TypeError, ValueError):
            return None
        return v if math.isfinite(v) else None

    out: dict[str, Any] = {}
    if baseline not in aggregated:
        return out
    for strategy, by_n in aggregated.items():
        if strategy == baseline:
            continue
        out[strategy] = {}
        for n_key, entry in by_n.items():
            base = aggregated[baseline].get(n_key)
            if not base:
                continue
            base_final = _finite(base["final_loss"]["mean"])
            base_ade = _finite(base["ade"]["mean"])
            base_steps = _finite(base["steps_to_threshold"]["mean"])
            strategy_steps = _finite(entry["steps_to_threshold"]["mean"])
            out[strategy][n_key] = {
                "final_loss_reduction_pct": (
                    100.0 * (base_final - entry["final_loss"]["mean"]) / base_final
                    if base_final
                    else None
                ),
                "ade_reduction_pct": (
                    100.0 * (base_ade - entry["ade"]["mean"]) / base_ade if base_ade else None
                ),
                "steps_to_threshold_speedup": (
                    base_steps / strategy_steps
                    if base_steps and strategy_steps
                    else None
                ),
            }
    return out
