"""LoRA factors, a linear action head, and an adapter bank.

The reference policy head is deliberately bias-free: a constant feature is part
of the input vector, so the whole affine map is a single weight matrix and the
low-rank update is mathematically a matrix problem.  This keeps the bridge to
linear regression exact.
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
from typing import Iterator

import torch
import torch.nn as nn
import torch.nn.functional as F

from .utils import tensor_bytes


@dataclass
class LoRAFactors:
    """A low-rank weight delta ``B @ A``.

    Attributes:
        A: ``(rank, d_in)`` down-projection.
        B: ``(d_out, rank)`` up-projection.
    """

    A: torch.Tensor
    B: torch.Tensor

    @property
    def rank(self) -> int:
        return int(self.A.shape[0])

    @property
    def d_in(self) -> int:
        return int(self.A.shape[1])

    @property
    def d_out(self) -> int:
        return int(self.B.shape[0])

    def delta(self) -> torch.Tensor:
        return self.B @ self.A

    def to(self, device: torch.device | str, dtype: torch.dtype | None = None) -> "LoRAFactors":
        return LoRAFactors(
            self.A.to(device=device, dtype=dtype),
            self.B.to(device=device, dtype=dtype),
        )

    def clone(self) -> "LoRAFactors":
        return LoRAFactors(self.A.clone(), self.B.clone())

    def footprint_bytes(self) -> int:
        return tensor_bytes(self.A, self.B)


def spectral_truncate(delta: torch.Tensor, rank: int) -> torch.Tensor:
    """Best rank-``rank`` approximation of ``delta`` in Frobenius norm."""
    if rank < 0:
        raise ValueError("rank must be non-negative")
    if rank == 0:
        return torch.zeros_like(delta)
    max_rank = min(delta.shape)
    r = min(rank, max_rank)
    u, s, vh = torch.linalg.svd(delta, full_matrices=False)
    return (u[:, :r] * s[:r]) @ vh[:r, :]


def factorize_delta(delta: torch.Tensor, rank: int | None = None) -> LoRAFactors:
    """Factorise ``delta`` into ``B @ A`` with rank at most ``rank``.

    If ``rank`` is omitted the full rank is used.  The factorisation is
    balanced (``A = sqrt(S) V^T``, ``B = U sqrt(S)``), which keeps both factors
    well scaled and makes the result easy to inspect.
    """
    d_out, d_in = delta.shape
    max_rank = min(d_out, d_in)
    r = max_rank if rank is None else min(int(rank), max_rank)
    if r <= 0:
        return LoRAFactors(
            torch.zeros(0, d_in, dtype=delta.dtype, device=delta.device),
            torch.zeros(d_out, 0, dtype=delta.dtype, device=delta.device),
        )
    u, s, vh = torch.linalg.svd(delta, full_matrices=False)
    root = s[:r].clamp_min(0).sqrt()
    A = root.unsqueeze(-1) * vh[:r, :]
    B = u[:, :r] * root.unsqueeze(0)
    return LoRAFactors(A, B)


class LoRAAdapter(nn.Module):
    """Trainable LoRA factors in the usual ``B @ A`` parameterisation."""

    def __init__(
        self,
        d_in: int,
        d_out: int,
        rank: int,
        *,
        init_scale: float | None = None,
        dtype: torch.dtype = torch.float32,
        device: torch.device | str = "cpu",
    ):
        super().__init__()
        if rank <= 0:
            raise ValueError("rank must be positive")
        self.d_in = d_in
        self.d_out = d_out
        self.rank = rank
        scale = init_scale if init_scale is not None else 1.0 / max(1, d_in) ** 0.5
        self.A = nn.Parameter(torch.randn(rank, d_in, dtype=dtype, device=device) * scale)
        self.B = nn.Parameter(torch.zeros(d_out, rank, dtype=dtype, device=device))

    def delta(self) -> torch.Tensor:
        return self.B @ self.A

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply only the low-rank update to ``x``."""
        return F.linear(F.linear(x, self.A), self.B)

    @classmethod
    def from_factors(
        cls,
        factors: LoRAFactors,
        *,
        dtype: torch.dtype = torch.float32,
        device: torch.device | str = "cpu",
    ) -> "LoRAAdapter":
        module = cls(
            factors.d_in, factors.d_out, max(1, factors.rank), dtype=dtype, device=device
        )
        with torch.no_grad():
            if factors.rank == 0:
                module.A.data = torch.zeros(0, factors.d_in, dtype=dtype, device=device)
                module.B.data = torch.zeros(factors.d_out, 0, dtype=dtype, device=device)
                module.rank = 0
            else:
                module.A.data.copy_(factors.A.to(dtype=dtype, device=device))
                module.B.data.copy_(factors.B.to(dtype=dtype, device=device))
        return module


class LinearActionHead(nn.Module):
    """A bias-free linear action head ``a = W h``.

    The input feature vector is expected to contain a constant ``1`` when an
    affine map is desired.
    """

    def __init__(
        self,
        d_in: int,
        d_out: int,
        *,
        weight: torch.Tensor | None = None,
        dtype: torch.dtype = torch.float32,
        device: torch.device | str = "cpu",
    ):
        super().__init__()
        self.d_in = d_in
        self.d_out = d_out
        if weight is None:
            weight = torch.zeros(d_out, d_in, dtype=dtype, device=device)
        else:
            if tuple(weight.shape) != (d_out, d_in):
                raise ValueError(f"expected weight shape {(d_out, d_in)}, got {tuple(weight.shape)}")
            weight = weight.to(dtype=dtype, device=device)
        self.weight = nn.Parameter(weight.clone())

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        return F.linear(h, self.weight)

    @torch.no_grad()
    def copy_weight_(self, weight: torch.Tensor) -> None:
        if tuple(weight.shape) != tuple(self.weight.shape):
            raise ValueError("weight shape mismatch")
        self.weight.copy_(weight)

    @torch.no_grad()
    def add_delta_(self, delta: torch.Tensor) -> None:
        self.weight.add_(delta)

    @torch.no_grad()
    def subtract_delta_(self, delta: torch.Tensor) -> None:
        self.weight.sub_(delta)


class LoRABank:
    """A small adapter bank for sequential task switching.

    Adapters are stored unmerged.  ``activate`` merges exactly one adapter into
    the shared head, removing the previous one first.  ``swap_time_ms`` reports
    the measured cost of a swap, which is the edge-deployment analogue of an
    adapter hot-swap.
    """

    def __init__(self, head: LinearActionHead):
        self.head = head
        self._adapters: dict[str, LoRAFactors] = {}
        self._active: str | None = None

    def add(self, name: str, factors: LoRAFactors) -> None:
        if factors.d_in != self.head.d_in or factors.d_out != self.head.d_out:
            raise ValueError("adapter shape does not match head")
        self._adapters[name] = factors.to(self.head.weight.device, self.head.weight.dtype)

    def get(self, name: str) -> LoRAFactors:
        return self._adapters[name]

    @property
    def names(self) -> list[str]:
        return list(self._adapters)

    @property
    def active(self) -> str | None:
        return self._active

    @torch.no_grad()
    def activate(self, name: str) -> None:
        if name not in self._adapters:
            raise KeyError(name)
        if self._active is not None:
            self.head.subtract_delta_(self._adapters[self._active].delta())
        self.head.add_delta_(self._adapters[name].delta())
        self._active = name

    @torch.no_grad()
    def deactivate(self) -> None:
        if self._active is not None:
            self.head.subtract_delta_(self._adapters[self._active].delta())
            self._active = None

    def footprint_bytes(self) -> int:
        return sum(f.footprint_bytes() for f in self._adapters.values())

    @contextmanager
    def using(self, name: str) -> Iterator[LinearActionHead]:
        previous = self._active
        self.activate(name)
        try:
            yield self.head
        finally:
            if previous is None:
                self.deactivate()
            else:
                self.activate(previous)
