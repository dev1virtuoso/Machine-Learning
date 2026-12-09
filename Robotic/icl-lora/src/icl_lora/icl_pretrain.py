"""Offline meta-training of a small linear-attention ICL model.

This is the only place in the project that uses gradient descent.  It exists to
show that the frozen backbone really has in-context least-squares behaviour;
inference-time adaptation in ``translation.py`` never calls ``backward()``.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn.functional as F

from .linear_attention import (
    MiniICLTransformer,
    one_step_gd_predict,
    ridge_predict,
    sample_regression_tasks,
)
from .utils import set_seed


@dataclass
class ICLTrainConfig:
    d_in: int = 8
    n_support: int = 16
    n_query: int = 8
    d_model: int = 64
    n_heads: int = 4
    n_layers: int = 6
    steps: int = 2500
    batch_size: int = 64
    lr: float = 2e-3
    weight_decay: float = 0.01
    noise: float = 0.05
    eval_every: int = 250
    eval_batch: int = 256
    seed: int = 0
    device: str = "cpu"


def _zero_predict(y: torch.Tensor) -> torch.Tensor:
    return y.mean(dim=1, keepdim=True)


def evaluate_icl(
    model: MiniICLTransformer,
    *,
    d_in: int,
    n_support: int,
    n_query: int,
    noise: float,
    n_tasks: int = 256,
    seed: int = 1234,
    device: str = "cpu",
) -> dict[str, float]:
    """Compare the learned reader with closed-form and one-step baselines.

    The ridge baseline uses the best ``lambda`` from a small grid evaluated on
    the same tasks (an oracle-tuned upper bound).  The one-step baseline uses
    the best learning rate from a grid.  This makes the comparison conservative
    for the learned model.
    """
    model.eval()
    gen = torch.Generator(device="cpu").manual_seed(seed)
    batch = sample_regression_tasks(
        n_tasks, n_support, n_query, d_in, noise=noise, generator=gen, device=device
    )
    x, y, xq, yq = batch["x"], batch["y"], batch["xq"], batch["yq"]
    with torch.no_grad():
        pred = model(x, y, xq)
        mse_model = F.mse_loss(pred, yq).item()
        mse_zero = F.mse_loss(_zero_predict(y).expand_as(yq), yq).item()

        ridge_grid = (1e-4, 1e-3, 1e-2, 1e-1, 1.0)
        best_ridge = (float("inf"), None)
        for lam in ridge_grid:
            p = ridge_predict(x, y.unsqueeze(-1), xq, ridge=lam).squeeze(-1)
            m = F.mse_loss(p, yq).item()
            if m < best_ridge[0]:
                best_ridge = (m, lam)

        gd_grid = (0.05, 0.1, 0.25, 0.5, 1.0)
        best_gd = (float("inf"), None)
        for lr in gd_grid:
            p = one_step_gd_predict(x, y.unsqueeze(-1), xq, lr=lr).squeeze(-1)
            m = F.mse_loss(p, yq).item()
            if m < best_gd[0]:
                best_gd = (m, lr)

    return {
        "mse_model": mse_model,
        "mse_ridge": best_ridge[0],
        "ridge_lambda": float(best_ridge[1]),
        "mse_one_step_gd": best_gd[0],
        "one_step_lr": float(best_gd[1]),
        "mse_zero": mse_zero,
        "n_support": n_support,
        "n_query": n_query,
        "d_in": d_in,
        "noise": noise,
        "n_tasks": n_tasks,
    }


def train_icl(
    config: ICLTrainConfig | None = None,
    *,
    verbose: bool = True,
) -> tuple[MiniICLTransformer, dict[str, Any]]:
    """Train a small linear-attention ICL model and return it with metadata."""
    cfg = config or ICLTrainConfig()
    set_seed(cfg.seed)
    device = torch.device(cfg.device)
    model = MiniICLTransformer(
        cfg.d_in,
        d_model=cfg.d_model,
        n_heads=cfg.n_heads,
        n_layers=cfg.n_layers,
    ).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cfg.steps)
    gen = torch.Generator(device="cpu").manual_seed(cfg.seed + 1)

    history: list[dict[str, float]] = []
    t0 = time.perf_counter()
    for step in range(1, cfg.steps + 1):
        model.train()
        batch = sample_regression_tasks(
            cfg.batch_size,
            cfg.n_support,
            cfg.n_query,
            cfg.d_in,
            noise=cfg.noise,
            generator=gen,
            device=device,
        )
        pred = model(batch["x"], batch["y"], batch["xq"])
        loss = F.mse_loss(pred, batch["yq"])
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        scheduler.step()

        if step % cfg.eval_every == 0 or step == 1 or step == cfg.steps:
            metrics = evaluate_icl(
                model,
                d_in=cfg.d_in,
                n_support=cfg.n_support,
                n_query=cfg.n_query,
                noise=cfg.noise,
                n_tasks=max(64, cfg.eval_batch // 2),
                seed=cfg.seed + 99,
                device=cfg.device,
            )
            row = {
                "step": float(step),
                "train_loss": float(loss.item()),
                "elapsed_s": time.perf_counter() - t0,
                **metrics,
            }
            history.append(row)
            if verbose:
                print(
                    f"[icl] step {step:5d}  train {loss.item():.4f}  "
                    f"model {metrics['mse_model']:.4f}  ridge {metrics['mse_ridge']:.4f}  "
                    f"1-step {metrics['mse_one_step_gd']:.4f}  zero {metrics['mse_zero']:.4f}"
                )

    final = evaluate_icl(
        model,
        d_in=cfg.d_in,
        n_support=cfg.n_support,
        n_query=cfg.n_query,
        noise=cfg.noise,
        n_tasks=512,
        seed=cfg.seed + 7,
        device=cfg.device,
    )
    meta = {
        "config": cfg.__dict__,
        "history": history,
        "final": final,
        "train_seconds": time.perf_counter() - t0,
    }
    return model, meta


def support_size_sweep(
    model: MiniICLTransformer,
    *,
    d_in: int,
    support_sizes: tuple[int, ...] = (2, 4, 8, 16, 32, 64),
    n_query: int = 8,
    noise: float = 0.05,
    n_tasks: int = 256,
    seed: int = 2024,
    device: str = "cpu",
) -> list[dict[str, float]]:
    """Evaluate the same model as the number of in-context examples grows."""
    rows = []
    for n in support_sizes:
        metrics = evaluate_icl(
            model,
            d_in=d_in,
            n_support=n,
            n_query=n_query,
            noise=noise,
            n_tasks=n_tasks,
            seed=seed,
            device=device,
        )
        rows.append(metrics)
    return rows
