"""Train/inspect the algebra head on cached Qwen features (no backbone load).

This is a small, fast diagnostic used when the Qwen backbone is too expensive to
reload. It reads `results/qwen_sst2/hidden_cache_*.pt`, trains the operator
projection + GNS readout + head on the cached hidden states, and reports:

  * mean-pooled linear-probe accuracy (diagnostic: do the features carry the label?)
  * algebra-head accuracy (ordered product of exp(skew) token operators)
  * a no-composition ablation (sum of token operators)

Usage:
    python scripts/qwen_head_from_cache.py --cache results/qwen_sst2/hidden_cache_800_300_48.pt
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from ncalg.algebras.registry import build_algebra
from ncalg.nn.compose import CommutativeComposer, OrderedComposer
from ncalg.nn.models import MLPHead
from ncalg.nn.operators import ProjectedOperatorMap
from ncalg.nn.readout import AlgebraReadout


def pool(hidden: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    w = mask.unsqueeze(-1).float()
    return (hidden * w).sum(1) / w.sum(1).clamp_min(1.0)


def linear_probe(h_tr, m_tr, y_tr, h_va, m_va, y_va, steps: int = 300, lr: float = 1e-2):
    x_tr, x_va = pool(h_tr, m_tr), pool(h_va, m_va)
    probe = nn.Linear(x_tr.shape[-1], 2)
    opt = torch.optim.AdamW(probe.parameters(), lr=lr, weight_decay=1e-3)
    for _ in range(steps):
        opt.zero_grad()
        F.cross_entropy(probe(x_tr), y_tr).backward()
        opt.step()
    with torch.no_grad():
        return float((probe(x_va).argmax(-1) == y_va).float().mean())


def train_head(
    h_tr, m_tr, y_tr, h_va, m_va, y_va, algebra_spec: str,
    *, compose: str = "ordered", readout_mode: str = "state_flat",
    steps: int = 2500, lr: float = 5e-3, batch_size: int = 32, init_std: float = 0.1,
    seed: int = 0,
):
    torch.manual_seed(seed)
    alg = build_algebra(algebra_spec)
    d = h_tr.shape[-1]
    norm = nn.LayerNorm(d)
    op_map = ProjectedOperatorMap(d, alg, mode="unitary", init_std=init_std)
    composer = OrderedComposer(alg) if compose == "ordered" else CommutativeComposer(alg, mode="sum")
    readout = AlgebraReadout(alg, readout_mode)
    head = MLPHead(readout.out_dim, 128, 2, dropout=0.1)
    params = list(norm.parameters()) + list(op_map.parameters()) + list(readout.parameters()) + list(head.parameters())
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps)

    def forward(hidden, mask):
        ops = op_map(norm(hidden))
        element = composer(ops, mask)
        return head(readout(element))

    n = len(h_tr)
    step = 0
    while step < steps:
        perm = torch.randperm(n)
        for start in range(0, n, batch_size):
            idx = perm[start : start + batch_size]
            opt.zero_grad(set_to_none=True)
            loss = F.cross_entropy(forward(h_tr[idx], m_tr[idx]), y_tr[idx])
            loss.backward()
            nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            sched.step()
            step += 1
            if step >= steps:
                break
    with torch.no_grad():
        val = float((forward(h_va, m_va).argmax(-1) == y_va).float().mean())
        train = float((forward(h_tr[:400], m_tr[:400]).argmax(-1) == y_tr[:400]).float().mean())
    return val, train, {"params": sum(p.numel() for p in params)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", default="results/qwen_sst2/hidden_cache_800_300_48.pt")
    ap.add_argument("--algebra", default="matrix:3")
    ap.add_argument("--steps", type=int, default=2500)
    ap.add_argument("--out", default="results/qwen_sst2/metrics_algebra_head.json")
    args = ap.parse_args()

    payload = torch.load(args.cache, map_location="cpu", weights_only=False)
    h_tr, m_tr, y_tr = payload["train"]
    h_va, m_va, y_va = payload["val"]
    print(f"features: train={tuple(h_tr.shape)} val={tuple(h_va.shape)}")

    probe = linear_probe(h_tr, m_tr, y_tr, h_va, m_va, y_va)
    print(f"linear probe: {probe:.4f}")

    results = {"linear_probe_val_accuracy": probe, "algebra": args.algebra, "steps": args.steps}
    for compose in ("ordered", "sum"):
        val, train, info = train_head(
            h_tr, m_tr, y_tr, h_va, m_va, y_va, args.algebra, compose=compose, steps=args.steps
        )
        print(f"algebra head ({compose:7s}): val={val:.4f} train={train:.4f} params={info['params']:,}")
        results[f"{compose}_val_accuracy"] = val
        results[f"{compose}_train_accuracy"] = train
        results[f"{compose}_head_params"] = info["params"]

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(results, indent=2))
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
