"""Stream orchestration: run one continual-learning method over the task sequence.

``run_stream`` is the single entry point used by the CLI, the sweep, the theory
calibration and the test suite.  It

1. builds the procedural stream and a frozen backbone (pretraining on demand),
2. wires the ledger, the gated optimiser, the scheduler, the trainer and the evaluator,
3. trains each task in order, registering its summary with the ledger,
4. evaluates *every task seen so far* after each task (success + supervised loss),
5. writes a self-describing artifact directory.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import torch

from ..analysis.metrics import compute_metrics
from ..config import ExperimentConfig
from ..data.spec import STREAM_TASKS, TaskSpec
from ..data.tasks import build_stream_datasets, dataset_summary
from ..memory import MemoryTracker, auto_memory_budget_mb
from ..models.minivla import MiniVLA, model_summary
from ..theory.risk import RiskLedger
from ..utils import Timer, ensure_dir, get_logger, resolve_device, save_json, set_seed
from .evaluator import Evaluator
from .ewc import OnlineEWC
from .gated_optim import GatedAdam
from .pretrain import load_or_pretrain, save_checkpoint
from .scheduler import FABLEScheduler
from .trainer import Trainer

__all__ = ["StreamResult", "run_stream"]


@dataclass
class StreamResult:
    run_dir: Path
    acc: np.ndarray
    mse: np.ndarray
    tasks: List[Dict[str, object]]
    metrics: Dict[str, float]
    theory_check: List[Dict[str, float]]
    scheduler: Dict[str, object]
    memory: Dict[str, float]
    elapsed_s: float
    # Not serialised: kept for analysis scripts (theory calibration, reports).
    ledger: Optional[RiskLedger] = None
    weights_final: Dict[str, np.ndarray] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, object]:
        return {
            "run_dir": str(self.run_dir),
            "acc_matrix": self.acc.tolist(),
            "mse_matrix": self.mse.tolist(),
            "tasks": self.tasks,
            "metrics": self.metrics,
            "theory_check": self.theory_check,
            "scheduler": self.scheduler,
            "memory": self.memory,
            "elapsed_s": round(self.elapsed_s, 2),
        }


def _build_ewc(cfg: ExperimentConfig, device: torch.device) -> Optional[OnlineEWC]:
    if cfg.train.regularizer == "ewc" and cfg.train.ewc_lambda > 0:
        return OnlineEWC(lam=cfg.train.ewc_lambda, n_batches=cfg.train.ewc_batches, device=device)
    return None


def run_stream(
    cfg: ExperimentConfig,
    specs: Optional[List[TaskSpec]] = None,
    device: Optional[torch.device] = None,
    logger=None,
    model: Optional[MiniVLA] = None,
    save: bool = True,
    run_dir: Optional[str | Path] = None,
) -> StreamResult:
    cfg.validate()
    logger = logger or get_logger("fable")
    device = device or resolve_device(cfg.train.device)
    set_seed(cfg.seed, cfg.train.deterministic)
    specs = specs or STREAM_TASKS[: cfg.data.n_tasks]
    cfg.data.n_tasks = len(specs)
    cfg.model.n_tasks = len(specs)

    run_path = ensure_dir(run_dir or Path(cfg.output_dir) / cfg.name)
    with Timer() as total_timer:
        logger.info("FABLE run '%s' on %s (%s)", cfg.name, device, cfg.baseline)

        # -- data ---------------------------------------------------------------------
        datasets = build_stream_datasets(
            specs,
            n_train=cfg.data.train_per_task,
            n_val=cfg.data.val_per_task,
            image_size=cfg.data.image_size,
            horizon=cfg.model.chunk_size,
            seed=cfg.data.data_seed,
        )
        logger.info(
            "stream: %s", ", ".join(f"{s.name}(n={len(datasets[s.name]['train'])})" for s in specs)
        )

        # -- model --------------------------------------------------------------------
        model = model or load_or_pretrain(cfg, device, logger=logger)
        model.to(device)
        for p in model.parameters():
            p.requires_grad_(False)
        for p in model.adapters.parameters():
            p.requires_grad_(True)
        logger.info("model: %s", model_summary(model))

        # -- memory -------------------------------------------------------------------
        budget = (
            float(cfg.scheduler.memory_budget_mb)
            if cfg.scheduler.memory_budget_mb > 0
            else auto_memory_budget_mb(device, cfg.scheduler.memory_frac)
        )
        memory = MemoryTracker(device=device, budget_mb=budget)
        memory.sample()

        # -- scheduler stack -----------------------------------------------------------
        ledger = RiskLedger(
            mode="exact",
            budget_frac=cfg.scheduler.budget_frac,
            budget_floor=cfg.scheduler.budget_floor,
            budget_adapt=cfg.scheduler.budget_adapt,
        )
        rank_cap = int(cfg.scheduler.rank_controller.max_rank) if cfg.scheduler.enabled else int(cfg.model.lora_rank)
        model.adapters.set_rank_caps(rank_cap, apply_now=True)

        if cfg.scheduler.enabled and cfg.scheduler.allow_rank_reduction:
            ladder = list(cfg.scheduler.rank_ladder)
        else:
            # gate-only ("no rank throttling") and ungated baselines never truncate
            # the *step*; only the accumulated rank cap applies.
            ladder = [0]
        optimizer = GatedAdam(
            model.adapters,
            lr=cfg.train.lr,
            betas=(cfg.train.beta1, cfg.train.beta2),
            eps=cfg.train.eps,
            weight_decay=cfg.train.weight_decay,
            rank_ladder=ladder,
            gate=None,
            clip_grad=cfg.train.grad_clip,
            projector=None,
        )
        scheduler = FABLEScheduler(
            cfg=cfg.scheduler,
            ledger=ledger,
            model=model,
            memory=memory,
            logger=logger,
        )
        if cfg.scheduler.enabled:
            optimizer.set_gate(scheduler.gate)
            optimizer.set_projector(scheduler.safe_project)
        else:
            # Fixed-rank LoRA baseline: the rank cap alone constrains the adapter.
            scheduler.rank_cap = int(model.adapters["head_out"].rank_cap)

        ewc = _build_ewc(cfg, device)
        trainer = Trainer(
            model=model,
            cfg=cfg,
            optimizer=optimizer,
            scheduler=scheduler,
            memory=memory,
            device=device,
            ewc=ewc,
            logger=logger,
        )
        evaluator = Evaluator(model, cfg, device, memory=memory)

        # -- stream -------------------------------------------------------------------
        T = len(specs)
        acc = np.full((T, T), np.nan, dtype=np.float64)
        mse = np.full((T, T), np.nan, dtype=np.float64)
        tasks_meta: List[Dict[str, object]] = []

        for t, spec in enumerate(specs):
            train_ds = datasets[spec.name]["train"]
            val_ds = datasets[spec.name]["val"]
            result = trainer.train_task(t, train_ds)

            # register the skill with the forgetting ledger (this opens its budget)
            ledger.register_task(
                task_id=t,
                moments=result.moments,
                weights_ref=result.weights_ref,
                ref_loss=result.ref_loss,
            )
            scheduler.invalidate_basis()

            # evaluate every task seen so far
            with Timer() as eval_timer:
                for s in range(t + 1):
                    ev = evaluator.evaluate_task(specs[s], seed=10_000 + 97 * s)
                    acc[s, t] = ev.success
                    mse[s, t] = evaluator.supervised_mse(datasets[specs[s].name]["val"])
            estimates = ledger.evaluate(model.adapters.effective_weights())
            logger.info(
                "after task %d/%d: acc=%s  forgetting_budget_util=%.2f  eval=%.1fs",
                t + 1,
                T,
                " ".join(f"{specs[s].name[:12]}:{acc[s, t]:.2f}" for s in range(t + 1)),
                ledger.utilisation(estimates)[0],
                eval_timer.elapsed,
            )
            tasks_meta.append(
                {
                    "task_index": t,
                    "task": spec.name,
                    "train": result.to_dict(),
                    "eval": {
                        "success": [float(acc[s, t]) for s in range(t + 1)],
                        "mse": [float(mse[s, t]) for s in range(t + 1)],
                        "elapsed_s": round(eval_timer.elapsed, 3),
                    },
                    "ledger_utilisation": float(ledger.utilisation(estimates)[0]),
                    "rank_cap": int(scheduler.rank_cap),
                    "memory_peak_mb": round(memory.peak_mb, 2),
                }
            )

        # -- final theory check -------------------------------------------------------
        final_weights = model.adapters.effective_weights()
        estimates = ledger.evaluate(final_weights)
        theory_check: List[Dict[str, float]] = []
        for s in range(T):
            measured = float(mse[s, T - 1] - mse[s, s])
            theory_check.append(
                {
                    "task": s,
                    "predicted_delta_loss": float(estimates.get(s, 0.0)),
                    "measured_delta_loss": measured,
                    "budget": float(ledger.budget_of(s)),
                    "ref_loss": float(ledger.records[s].ref_loss),
                }
            )

        metrics = compute_metrics(acc)
        metrics["peak_memory_mb"] = round(memory.peak_mb, 2)
        metrics["final_rank_cap"] = int(scheduler.rank_cap)
        metrics["n_tasks"] = T

    # -- artifacts ---------------------------------------------------------------------
    metrics["elapsed_s"] = round(total_timer.elapsed, 2)
    stream = StreamResult(
        run_dir=run_path,
        acc=acc,
        mse=mse,
        tasks=tasks_meta,
        metrics=metrics,
        theory_check=theory_check,
        scheduler=scheduler.summary(),
        memory=memory.as_dict(),
        elapsed_s=total_timer.elapsed,
        ledger=ledger,
        weights_final=final_weights,
    )
    if save:
        _save_artifacts(stream, cfg, model, ledger, scheduler, optimizer, datasets, logger)
    logger.info(
        "done: ACC=%.3f  forgetting=%.3f  composite=%.3f  peak=%.1fMiB  %.1fs",
        metrics["avg_accuracy"],
        metrics["avg_forgetting"],
        metrics["composite"],
        memory.peak_mb,
        total_timer.elapsed,
    )
    return stream


def _save_artifacts(
    stream: StreamResult,
    cfg: ExperimentConfig,
    model: MiniVLA,
    ledger: RiskLedger,
    scheduler: FABLEScheduler,
    optimizer: GatedAdam,
    datasets: Dict[str, Dict[str, object]],
    logger,
) -> None:
    run_dir = stream.run_dir
    cfg.save(run_dir / "config.json")
    save_json(stream.to_dict(), run_dir / "results.json")
    save_json([dataset_summary(ds["train"]) for ds in datasets.values()], run_dir / "dataset.json")
    save_json(ledger.to_dict(), run_dir / "ledger.json")
    save_json(scheduler.summary(), run_dir / "scheduler.json")
    save_json(
        {
            "optimizer": optimizer.state_dict() | {"m": {}, "v": {}},
            "rank_caps": model.adapters.rank_caps(),
            "delta_ranks": model.adapters.delta_ranks(),
            "adapter_memory_mb": model.adapters.memory_mb(),
        },
        run_dir / "adapter.json",
    )
    scheduler.save_trace(str(run_dir / "trace.jsonl"))
    np.savetxt(run_dir / "acc_matrix.csv", stream.acc, delimiter=",", fmt="%.4f")
    np.savetxt(run_dir / "mse_matrix.csv", stream.mse, delimiter=",", fmt="%.6f")
    save_checkpoint(model, cfg, run_dir / "final_adapter.pt")
