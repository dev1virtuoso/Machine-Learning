"""The linear action-regression sandbox and the rank-identification problem."""

from __future__ import annotations

import math
import zlib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
import torch.nn.functional as F

from .arm_sim import (
    HELDOUT_TASKS,
    META_TRAIN_TASKS,
    ControlTask,
    collect_pair_demos,
    collect_trajectory_demos,
    get_task,
)
from .baselines import GDLoRAFit, LongContextICL, fit_gd_lora
from .lora import LinearActionHead, LoRAFactors
from .translation import AdaptationResult, ICLToLoRATranslator
from .utils import ensure_dir, json_dump, set_seed, tensor_bytes
from .vision import CoordEncoder, train_coord_encoder


def _stable_hash(text: str) -> int:
    """Deterministic process-independent hash (Python's hash is salted)."""
    return zlib.crc32(text.encode("utf-8"))


@dataclass
class SandboxConfig:
    seed: int = 0
    device: str = "cpu"
    artifacts_dir: str = "artifacts"
    vision_size: int = 48
    n_meta_pairs: int = 240
    n_eval_pairs: int = 256
    base_ridge: float = 1e-4
    adapt_ridge: float = 1e-6
    rank: int = 2
    use_vision: bool = True
    verbose: bool = True


class Sandbox:
    """Frozen vision encoder + linear action head + analytic translator.

    The base head is fitted by pooled ridge on the five meta-training tasks.
    Held-out tasks use gains that never appear during base fitting, so the
    zero-shot head is a genuine prior rather than a memorised solution.
    """

    def __init__(
        self,
        config: SandboxConfig | None = None,
        *,
        encoder: CoordEncoder | None = None,
        head: LinearActionHead | None = None,
    ):
        self.config = config or SandboxConfig()
        set_seed(self.config.seed)
        self.device = torch.device(self.config.device)
        self.artifacts = ensure_dir(self.config.artifacts_dir)
        if not self.config.use_vision:
            self.encoder = encoder
            self.vision_metrics = {"used": False}
        elif encoder is None:
            self.encoder, self.vision_metrics = train_coord_encoder(
                n_train=8192,
                n_val=1024,
                epochs=12,
                seed=self.config.seed,
                size=self.config.vision_size,
                device=self.config.device,
                cache_dir=self.artifacts,
                verbose=self.config.verbose,
            )
        else:
            self.encoder = encoder
            self.vision_metrics = {"cached": True}
        self.head = head or LinearActionHead(3, 2, device=self.device)
        self.translator = ICLToLoRATranslator(
            self.head,
            rank=self.config.rank,
            ridge=self.config.adapt_ridge,
            method="rrr",
        )
        self._eval_cache: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
        self.base_metrics: dict[str, Any] = {}
        self.fit_base_head()

    # ------------------------------------------------------------------
    # Base prior
    # ------------------------------------------------------------------

    def fit_base_head(self) -> dict[str, Any]:
        """Pooled ridge fit of the shared action head on meta-training tasks."""
        hs, actions = [], []
        for i, task in enumerate(META_TRAIN_TASKS):
            h, a, _, _ = collect_pair_demos(
                task,
                self.config.n_meta_pairs,
                encoder=self.encoder,
                seed=self.config.seed + 1000 + i,
                use_vision=self.config.use_vision,
            )
            hs.append(h)
            actions.append(a)
        h = torch.cat(hs, dim=0).to(self.device)
        a = torch.cat(actions, dim=0).to(self.device)
        s = h.T @ h + self.config.base_ridge * torch.eye(h.shape[1], device=self.device)
        w = torch.linalg.solve(s, h.T @ a).T
        with torch.no_grad():
            self.head.copy_weight_(w)
        per_task = {}
        for i, task in enumerate(META_TRAIN_TASKS):
            he, ae = self.eval_pairs(task)
            per_task[task.key] = float(F.mse_loss(he @ w.T, ae).item())
        self.base_metrics = {
            "pooled_train_mse": float(F.mse_loss(h @ w.T, a).item()),
            "per_task_zero_shot_mse": per_task,
            "n_pairs": int(h.shape[0]),
        }
        if self.config.verbose:
            print(
                f"[sandbox] base head fitted: pooled MSE {self.base_metrics['pooled_train_mse']:.5f}"
            )
        return self.base_metrics

    # ------------------------------------------------------------------
    # Data
    # ------------------------------------------------------------------

    def demo_pairs(
        self, task: ControlTask | str, n_pairs: int, *, seed: int | None = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        task = get_task(task) if isinstance(task, str) else task
        seed = self.config.seed + 2000 if seed is None else seed
        h, a, _, _ = collect_pair_demos(
            task,
            n_pairs,
            encoder=self.encoder,
            seed=seed + _stable_hash(task.key) % 10000,
            use_vision=self.config.use_vision,
        )
        return h.to(self.device), a.to(self.device)

    def eval_pairs(self, task: ControlTask | str) -> tuple[torch.Tensor, torch.Tensor]:
        task = get_task(task) if isinstance(task, str) else task
        if task.key not in self._eval_cache:
            h, a, _, _ = collect_pair_demos(
                task,
                self.config.n_eval_pairs,
                encoder=self.encoder,
                seed=self.config.seed + 50_000 + _stable_hash(task.key) % 10000,
                use_vision=self.config.use_vision,
            )
            self._eval_cache[task.key] = (h.to(self.device), a.to(self.device))
        return self._eval_cache[task.key]

    # ------------------------------------------------------------------
    # Adaptation and evaluation
    # ------------------------------------------------------------------

    def adapt(
        self,
        task: ControlTask | str,
        n_pairs: int,
        *,
        method: str = "rrr",
        rank: int | None = None,
        ridge: float | None = None,
        seed: int | None = None,
    ) -> tuple[AdaptationResult, tuple[torch.Tensor, torch.Tensor]]:
        task = get_task(task) if isinstance(task, str) else task
        h, a = self.demo_pairs(task, n_pairs, seed=seed)
        result = self.translator.adapt(
            h,
            a,
            method=method,
            rank=rank,
            ridge=ridge,
        )
        return result, self.eval_pairs(task)

    def evaluate(
        self,
        task: ControlTask | str,
        n_pairs: int,
        *,
        method: str = "rrr",
        rank: int | None = None,
        seed: int | None = None,
    ) -> dict[str, Any]:
        """Held-out action MSE for one method on one task."""
        task = get_task(task) if isinstance(task, str) else task
        h, a = self.demo_pairs(task, n_pairs, seed=seed)
        h_eval, a_eval = self.eval_pairs(task)

        if method == "zero":
            pred = self.head(h_eval)
            diag = {"method": "zero", "rank": 0, "total_ms": 0.0, "adapter_bytes": 0}
        elif method == "gd_lora":
            fit = fit_gd_lora(
                self.head,
                h,
                a,
                rank=rank or self.config.rank,
                steps=400,
                seed=self.config.seed,
                verbose=False,
            )
            delta = fit.factors.delta()
            pred = h_eval @ (self.head.weight + delta).T
            diag = {
                "method": "gd_lora",
                "rank": fit.factors.rank,
                "total_ms": fit.time_ms,
                "adapter_bytes": fit.factors.footprint_bytes(),
                "train_mse_after": fit.train_mse,
                "best_lr": fit.best_lr,
            }
        elif method == "long_context":
            reader = LongContextICL(ridge=self.config.adapt_ridge)
            reader.adapt(h, a)
            pred = reader.predict(h_eval)
            diag = {
                "method": "long_context",
                "rank": min(self.head.d_in, self.head.d_out),
                "total_ms": reader.adapt_ms,
                "adapter_bytes": reader.footprint_bytes(),
            }
        else:
            result = self.translator.adapt(
                h, a, method=method, rank=rank, ridge=self.config.adapt_ridge
            )
            pred = self.translator.predict(h_eval, result)
            diag = dict(result.diagnostics)
            diag["method"] = method
            diag["rank"] = result.rank

        mse = float(F.mse_loss(pred, a_eval).item())
        return {
            "task": task.key,
            "instruction": task.instruction,
            "split": task.split,
            "n_pairs": n_pairs,
            "method": method,
            "rank": int(diag.get("rank", 0)),
            "mse": mse,
            "train_mse": float(diag.get("train_mse_after", float("nan"))),
            "latency_ms": float(diag.get("total_ms", 0.0)),
            "adapter_bytes": int(diag.get("adapter_bytes", 0)),
            "diagnostics": diag,
        }

    def policy_from_result(self, result: AdaptationResult):
        weight = self.head.weight.detach() + result.delta

        def policy(features: torch.Tensor) -> torch.Tensor:
            return features @ weight.T

        return policy

    def policy_from_factors(self, factors: LoRAFactors):
        weight = self.head.weight.detach() + factors.delta()

        def policy(features: torch.Tensor) -> torch.Tensor:
            return features @ weight.T

        return policy

    def describe(self) -> dict[str, Any]:
        return {
            "config": self.config.__dict__,
            "vision": self.vision_metrics,
            "base": self.base_metrics,
            "head_shape": [self.head.d_out, self.head.d_in],
            "head_bytes": tensor_bytes(self.head.weight),
            "heldout_tasks": [t.key for t in HELDOUT_TASKS],
        }


# ---------------------------------------------------------------------------
# High-dimensional rank-identification problem
# ---------------------------------------------------------------------------


@dataclass
class RankProblem:
    h_train: torch.Tensor
    a_train: torch.Tensor
    h_eval: torch.Tensor
    a_eval: torch.Tensor
    w0: torch.Tensor
    true_delta: torch.Tensor
    true_rank: int
    d_in: int
    d_out: int
    noise: float


def make_rank_problem(
    *,
    n_train: int = 64,
    n_eval: int = 512,
    d_in: int = 32,
    d_out: int = 8,
    true_rank: int = 2,
    noise: float = 0.01,
    seed: int = 0,
) -> RankProblem:
    """A controlled problem whose task residual is exactly rank ``true_rank``.

    ``A = H (W0 + B A)^T + noise``.  A method that identifies the low-rank
    structure should recover the residual at ``r = true_rank`` and degrade
    sharply below it.
    """
    gen = torch.Generator().manual_seed(seed)
    h_train = torch.randn(n_train, d_in, generator=gen)
    h_eval = torch.randn(n_eval, d_in, generator=gen)
    w0 = 0.15 * torch.randn(d_out, d_in, generator=gen)
    b = torch.randn(d_out, true_rank, generator=gen)
    a = torch.randn(true_rank, d_in, generator=gen)
    delta = b @ a
    a_train = h_train @ (w0 + delta).T
    a_eval = h_eval @ (w0 + delta).T
    if noise > 0:
        a_train = a_train + noise * torch.randn(a_train.shape, generator=gen)
        a_eval = a_eval + noise * torch.randn(a_eval.shape, generator=gen)
    return RankProblem(
        h_train=h_train,
        a_train=a_train,
        h_eval=h_eval,
        a_eval=a_eval,
        w0=w0,
        true_delta=delta,
        true_rank=true_rank,
        d_in=d_in,
        d_out=d_out,
        noise=noise,
    )


def evaluate_rank_sweep(
    problem: RankProblem,
    *,
    ranks: Sequence[int] = (1, 2, 3, 4, 6, 8),
    ridge: float = 1e-6,
    one_step_lrs: Sequence[float] = (0.001, 0.005, 0.01, 0.05),
) -> list[dict[str, Any]]:
    """Compare RRR, spectral truncation and one-step GD over a rank grid.

    The one-step primitive has no scale-free step size, so its learning rate is
    tuned on the demonstration loss (never on held-out data).
    """
    head = LinearActionHead(problem.d_in, problem.d_out, weight=problem.w0)
    rows = []
    for method in ("rrr", "spectral", "one_step"):
        for r in ranks:
            if method == "one_step":
                best = None
                for lr in one_step_lrs:
                    translator = ICLToLoRATranslator(
                        head, rank=r, ridge=ridge, method=method, one_step_lr=lr
                    )
                    result = translator.adapt(problem.h_train, problem.a_train)
                    if best is None or result.diagnostics["train_mse_after"] < best[0]:
                        best = (result.diagnostics["train_mse_after"], lr, result)
                assert best is not None
                result = best[2]
                extra = {"one_step_lr": best[1]}
            else:
                translator = ICLToLoRATranslator(head, rank=r, ridge=ridge, method=method)
                result = translator.adapt(problem.h_train, problem.a_train)
                extra = {}
            pred = translator.predict(problem.h_eval, result)
            mse = float(F.mse_loss(pred, problem.a_eval).item())
            rows.append(
                {
                    "method": method,
                    "rank": r,
                    "mse": mse,
                    "train_mse": result.diagnostics["train_mse_after"],
                    "delta_fro": result.diagnostics["delta_fro"],
                    "latency_ms": result.diagnostics["total_ms"],
                    "adapter_bytes": result.factors.footprint_bytes(),
                    "captured_energy": result.diagnostics["captured_energy"],
                    **extra,
                }
            )
    # full-rank reference
    translator = ICLToLoRATranslator(
        head, rank=min(problem.d_in, problem.d_out), ridge=ridge, method="full"
    )
    result = translator.adapt(problem.h_train, problem.a_train)
    pred = translator.predict(problem.h_eval, result)
    rows.append(
        {
            "method": "full",
            "rank": min(problem.d_in, problem.d_out),
            "mse": float(F.mse_loss(pred, problem.a_eval).item()),
            "train_mse": result.diagnostics["train_mse_after"],
            "delta_fro": result.diagnostics["delta_fro"],
            "latency_ms": result.diagnostics["total_ms"],
            "adapter_bytes": result.factors.footprint_bytes(),
            "captured_energy": 1.0,
        }
    )
    return rows
