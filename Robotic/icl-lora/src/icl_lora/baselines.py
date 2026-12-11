"""Baselines: zero-shot, long-context ICL, and standard gradient-descent LoRA."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any, Sequence

import torch
import torch.nn.functional as F

from .linear_attention import normalized_attention_predict, ridge_weights
from .lora import LinearActionHead, LoRAAdapter, LoRAFactors
from .translation import ICLToLoRATranslator
from .utils import tensor_bytes


@dataclass
class GDLoRAFit:
    factors: LoRAFactors
    train_mse: float
    best_lr: float
    steps: int
    time_ms: float
    history: list[float]


def fit_gd_lora(
    head: LinearActionHead,
    context_features: torch.Tensor,
    context_actions: torch.Tensor,
    *,
    rank: int = 2,
    steps: int = 400,
    lr_grid: Sequence[float] = (0.02, 0.05, 0.1),
    weight_decay: float = 0.0,
    seed: int = 0,
    verbose: bool = False,
) -> GDLoRAFit:
    """Fit LoRA factors with Adam, the standard practice this work replaces.

    The best learning rate on the *demonstration* loss is selected.  No
    held-out data is used for model selection, so the comparison is fair.
    """
    device = head.weight.device
    dtype = head.weight.dtype
    h = context_features.to(device=device, dtype=dtype)
    a = context_actions.to(device=device, dtype=dtype)
    w0 = head.weight.detach()
    _residual = a - h @ w0.T

    best: GDLoRAFit | None = None
    t_start = time.perf_counter()
    for lr in lr_grid:
        torch.manual_seed(seed)
        adapter = LoRAAdapter(
            head.d_in, head.d_out, rank, dtype=dtype, device=device
        )
        optimizer = torch.optim.Adam(adapter.parameters(), lr=lr, weight_decay=weight_decay)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=steps)
        history: list[float] = []
        for step in range(steps):
            pred = h @ w0.T + h @ adapter.delta().T
            loss = F.mse_loss(pred, a)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(adapter.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            history.append(float(loss.item()))
        with torch.no_grad():
            final_mse = float(F.mse_loss(h @ (w0 + adapter.delta()).T, a).item())
        factors = LoRAFactors(adapter.A.detach(), adapter.B.detach())
        fit = GDLoRAFit(
            factors=factors,
            train_mse=final_mse,
            best_lr=float(lr),
            steps=steps,
            time_ms=0.0,
            history=history,
        )
        if best is None or fit.train_mse < best.train_mse:
            best = fit
        if verbose:
            print(f"[gd-lora] lr={lr:.3f} final_mse={final_mse:.6f}")
    assert best is not None
    best.time_ms = (time.perf_counter() - t_start) * 1000.0
    return best


class LongContextICL:
    """A per-task ridge reader that stores the full demonstration context.

    Two prediction modes are exposed:

    * ``predict`` precomputes a ``d_in x d_out`` reader (amortised, exact ridge);
    * ``attention_predict`` performs normalised linear attention over the raw
      context for every query, which is the long-context ICL cost model.

    The memory/query-cost gap between these modes and a merged rank-r adapter is
    the edge deployment argument measured in the benchmark.
    """

    def __init__(self, ridge: float = 1e-6):
        self.ridge = ridge
        self.features: torch.Tensor | None = None
        self.actions: torch.Tensor | None = None
        self.reader: torch.Tensor | None = None
        self.adapt_ms: float = 0.0

    def adapt(self, features: torch.Tensor, actions: torch.Tensor) -> None:
        t0 = time.perf_counter()
        self.features = features.detach()
        self.actions = actions.detach()
        self.reader = ridge_weights(features, actions, self.ridge)
        self.adapt_ms = (time.perf_counter() - t0) * 1000.0

    def predict(self, query: torch.Tensor) -> torch.Tensor:
        if self.reader is None:
            raise RuntimeError("call adapt() first")
        return query @ self.reader

    def attention_predict(self, query: torch.Tensor) -> torch.Tensor:
        if self.features is None or self.actions is None:
            raise RuntimeError("call adapt() first")
        return normalized_attention_predict(self.features, self.actions, query)

    def footprint_bytes(self) -> int:
        tensors = [t for t in (self.features, self.actions, self.reader) if t is not None]
        return tensor_bytes(*tensors)


def zero_shot_predict(head: LinearActionHead, query: torch.Tensor) -> torch.Tensor:
    return head(query)


def analytic_predict(
    translator: ICLToLoRATranslator, query: torch.Tensor, result
) -> torch.Tensor:
    return translator.predict(query, result)


def full_ridge_predict(
    head: LinearActionHead,
    context_features: torch.Tensor,
    context_actions: torch.Tensor,
    query: torch.Tensor,
    *,
    ridge: float = 1e-6,
) -> torch.Tensor:
    """Full-rank closed-form adaptation (the unconstrained upper bound)."""
    translator = ICLToLoRATranslator(head, rank=min(head.d_in, head.d_out), ridge=ridge)
    result = translator.adapt(context_features, context_actions, method="full")
    return translator.predict(query, result)
