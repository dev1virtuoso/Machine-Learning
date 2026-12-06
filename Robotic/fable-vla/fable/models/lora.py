"""Low-rank adapters that can change rank *online*.

FABLE needs one property that vanilla (factorised) LoRA does not have: the exact
applied weight update must be known *before* it is committed, and the rank of the
accumulated adapter must be changeable at any step without re-initialisation.
Both fall out of optimising the update directly in weight space and enforcing the
low-rank constraint by projection:

    W_eff = W_0 + D,     D = U_r S_r V_r^T,   rank(D) <= r.

This is the same set of reachable functions as "LoRA with rank r" (a rank-r additive
update), only parameterised by the dense factor ``D`` instead of ``B A``.  The
memory cost is ``m * d`` floats per adapted layer.  For the action decoder of a VLA
this is a few KiB; :class:`AdapterStack` also reports the exact footprint so the
memory guard can account for it.

Keeping ``D`` explicit buys three things the scheduler relies on:

1. ``delta`` *is* the quantity that enters the forgetting identity,
2. an optimiser step can be projected to any rank in closed form (an SVD),
3. the rank cap can be lowered at any time by truncating ``D`` in place.
"""

from __future__ import annotations

from typing import Dict, List, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

__all__ = ["ProjectedLoRA", "AdapterStack", "truncate_rank_np", "truncate_rank_torch"]


def truncate_rank_torch(mat: torch.Tensor, rank: int) -> torch.Tensor:
    """Best rank-``rank`` approximation of ``mat`` (Eckart-Young) on the CPU/GPU."""
    if rank <= 0:
        return torch.zeros_like(mat)
    m, n = mat.shape
    if rank >= min(m, n):
        return mat
    U, S, Vt = torch.linalg.svd(mat, full_matrices=False)
    return (U[:, :rank] * S[:rank]) @ Vt[:rank]


def truncate_rank_np(mat: np.ndarray, rank: int) -> np.ndarray:
    """NumPy version of :func:`truncate_rank_torch`."""
    mat = np.asarray(mat, dtype=np.float64)
    if rank <= 0:
        return np.zeros_like(mat)
    if rank >= min(mat.shape):
        return mat
    U, S, Vt = np.linalg.svd(mat, full_matrices=False)
    return (U[:, :rank] * S[:rank]) @ Vt[:rank]


class ProjectedLoRA(nn.Module):
    """Frozen linear layer plus a trainable, rank-capped additive update ``D``."""

    def __init__(self, base: nn.Linear, rank_cap: int = 8, name: str = "adapter") -> None:
        super().__init__()
        if rank_cap <= 0:
            raise ValueError("rank_cap must be positive")
        self.name = name
        self.base = base
        for p in self.base.parameters():
            p.requires_grad_(False)
        self.rank_cap = int(rank_cap)
        self.delta = nn.Parameter(torch.zeros_like(base.weight))
        self.out_features = int(base.weight.shape[0])
        self.in_features = int(base.weight.shape[1])

    # -- dense views ---------------------------------------------------------------------
    @property
    def effective_weight(self) -> torch.Tensor:
        return self.base.weight + self.delta

    def effective_numpy(self) -> np.ndarray:
        return self.effective_weight.detach().float().cpu().numpy().astype(np.float64)

    def delta_numpy(self) -> np.ndarray:
        return self.delta.detach().float().cpu().numpy().astype(np.float64)

    def base_numpy(self) -> np.ndarray:
        return self.base.weight.detach().float().cpu().numpy().astype(np.float64)

    def delta_rank(self) -> int:
        if float(self.delta.detach().abs().sum()) == 0.0:
            return 0
        s = torch.linalg.svdvals(self.delta.detach().float())
        return int((s > s[0] * 1e-5).sum())

    # -- forward -------------------------------------------------------------------------
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.linear(x, self.base.weight + self.delta, self.base.bias)

    # -- rank control --------------------------------------------------------------------
    @torch.no_grad()
    def project(self, rank: Optional[int] = None) -> int:
        """Truncate ``D`` to ``rank`` (default: the current cap) in place."""
        r = int(self.rank_cap if rank is None else min(rank, self.rank_cap))
        self.delta.copy_(truncate_rank_torch(self.delta.detach(), r))
        return r

    @torch.no_grad()
    def set_rank_cap(self, rank: int, apply_now: bool = True) -> int:
        self.rank_cap = int(max(1, rank))
        if apply_now:
            self.project(self.rank_cap)
        return self.rank_cap

    # -- misc -----------------------------------------------------------------------------
    def extra_repr(self) -> str:  # pragma: no cover - cosmetic
        return f"in={self.in_features}, out={self.out_features}, rank_cap={self.rank_cap}"

    def n_parameters(self) -> int:
        return int(self.delta.numel())


class AdapterStack(nn.Module):
    """Named collection of :class:`ProjectedLoRA` layers."""

    def __init__(self) -> None:
        super().__init__()
        self.layers = nn.ModuleDict()

    # -- construction --------------------------------------------------------------------
    def add(self, name: str, layer: ProjectedLoRA) -> ProjectedLoRA:
        self.layers[name] = layer
        return layer

    # -- iteration -----------------------------------------------------------------------
    def names(self) -> List[str]:
        return list(self.layers.keys())

    def items(self):
        return self.layers.items()

    def __len__(self) -> int:
        return len(self.layers)

    def __getitem__(self, name: str) -> ProjectedLoRA:
        return self.layers[name]

    def parameters(self, recurse: bool = True):  # type: ignore[override]
        return super().parameters(recurse=recurse)

    # -- dense views ---------------------------------------------------------------------
    def effective_weights(self) -> Dict[str, np.ndarray]:
        return {n: layer.effective_numpy() for n, layer in self.layers.items()}

    def deltas(self) -> Dict[str, np.ndarray]:
        return {n: layer.delta_numpy() for n, layer in self.layers.items()}

    def base_weights(self) -> Dict[str, np.ndarray]:
        return {n: layer.base_numpy() for n, layer in self.layers.items()}

    def rank_caps(self) -> Dict[str, int]:
        return {n: layer.rank_cap for n, layer in self.layers.items()}

    def delta_ranks(self) -> Dict[str, int]:
        return {n: layer.delta_rank() for n, layer in self.layers.items()}

    def set_rank_caps(self, rank: int, apply_now: bool = True) -> None:
        for layer in self.layers.values():
            layer.set_rank_cap(rank, apply_now=apply_now)

    def project_all(self, rank: Optional[int] = None) -> None:
        for layer in self.layers.values():
            layer.project(rank)

    def memory_mb(self, dtype_bytes: int = 4) -> float:
        """Footprint of the adapters (deltas only) in MiB."""
        total = sum(layer.delta.numel() for layer in self.layers.values())
        return total * dtype_bytes / (1024.0**2)

    def n_parameters(self) -> int:
        return int(sum(p.numel() for p in self.parameters() if p.requires_grad))
