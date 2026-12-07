"""Low-rank building blocks: the action projection ``P`` and LoRA adapters.

Two distinct low-rank objects live here and it is important not to conflate them:

``LowRankProjection``
    :math:`P = U V^\\top` with ``rank(P) <= r_p``.  It maps the canonical action
    ``z`` (6-D twist) into the target embodiment's joint space.  It has a
    *physical* initialisation: the truncated SVD of the target arm's home-pose
    inverse Jacobian.

``LoRALinear`` / ``LowRankResidual``
    Standard LoRA (Hu et al., 2021) :math:`W_0 + \\tfrac{\\alpha}{r} B A`, with
    ``B`` zero-initialised so adaptation starts from the frozen model.  The
    head-level residual is the object the theory's rank-budget bound is about.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn

__all__ = [
    "LowRankProjection",
    "LoRALinear",
    "LowRankResidual",
    "inject_lora",
    "mark_only_lora_trainable",
    "lora_parameter_count",
    "projection_parameter_count",
]


class LowRankProjection(nn.Module):
    """``a = P z`` with ``P = U V^T`` and ``rank(P) <= rank``.

    The factorisation makes the rank constraint structural rather than a
    penalty: the singular values of ``P`` are the singular values of
    ``U @ V.T``, and ``rank`` can be zero (the projection is then identically
    zero, which is the ``r_p = 0`` ablation).
    """

    def __init__(self, n_in: int, n_out: int, rank: int, init_matrix: torch.Tensor | None = None):
        super().__init__()
        self.n_in = int(n_in)
        self.n_out = int(n_out)
        self.rank = int(rank)
        if self.rank > 0:
            self.U = nn.Parameter(torch.zeros(n_out, self.rank))
            self.V = nn.Parameter(torch.zeros(n_in, self.rank))
            if init_matrix is not None:
                self.init_from(init_matrix)
            else:
                nn.init.normal_(self.U, std=0.02)
                nn.init.normal_(self.V, std=0.02)
        else:
            self.register_parameter("U", None)
            self.register_parameter("V", None)

    @torch.no_grad()
    def init_from(self, matrix: torch.Tensor, eps: float = 1e-8) -> None:
        """Best rank-``r`` truncation of ``matrix`` (shape ``[n_out, n_in]``)."""
        assert matrix.shape == (self.n_out, self.n_in), (matrix.shape, (self.n_out, self.n_in))
        U, S, Vh = torch.linalg.svd(matrix.double(), full_matrices=False)
        r = min(self.rank, S.numel())
        self.U.zero_()
        self.V.zero_()
        if r > 0:
            self.U[:, :r] = (U[:, :r] * S[:r].sqrt()).float()
            self.V[:, :r] = (Vh[:r, :].T * S[:r].sqrt()).float()

    def weight(self) -> torch.Tensor:
        if self.rank == 0:
            return torch.zeros(self.n_out, self.n_in, device=self._device())
        return self.U @ self.V.T

    def _device(self) -> torch.device:
        return self.U.device if self.rank > 0 else torch.device("cpu")

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        if self.rank == 0:
            return torch.zeros(*z.shape[:-1], self.n_out, device=z.device, dtype=z.dtype)
        return (z @ self.V) @ self.U.T


class LoRALinear(nn.Module):
    """``W0 x + scale * B A x`` with a frozen ``W0``."""

    def __init__(self, base: nn.Linear, rank: int, alpha: float | None = None):
        super().__init__()
        assert rank > 0
        self.base = base
        for p in self.base.parameters():
            p.requires_grad_(False)
        self.rank = int(rank)
        self.scale = float(alpha if alpha is not None else rank) / float(rank)
        self.lora_A = nn.Parameter(torch.zeros(rank, base.in_features))
        self.lora_B = nn.Parameter(torch.zeros(base.out_features, rank))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        # B stays zero -> the adapted model starts exactly at the frozen model.

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base(x)
        delta = (x @ self.lora_A.T) @ self.lora_B.T
        return out + self.scale * delta


class LowRankResidual(nn.Module):
    """Head-level additive correction ``delta = B A phi`` of rank ``<= r``.

    This is the term that the joint rank-budget theorem refers to: together with
    ``P W_c`` it forms the hypothesis class ``{P W_c + B A}``.
    """

    def __init__(self, n_in: int, n_out: int, rank: int, alpha: float | None = None):
        super().__init__()
        self.rank = int(rank)
        self.n_in = int(n_in)
        self.n_out = int(n_out)
        self.scale = float(alpha if alpha is not None else rank) / max(rank, 1)
        if rank > 0:
            self.A = nn.Parameter(torch.zeros(rank, n_in))
            self.B = nn.Parameter(torch.zeros(n_out, rank))
            nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))
        else:
            self.register_parameter("A", None)
            self.register_parameter("B", None)

    def forward(self, phi: torch.Tensor) -> torch.Tensor:
        if self.rank == 0:
            return torch.zeros(*phi.shape[:-1], self.n_out, device=phi.device, dtype=phi.dtype)
        return self.scale * ((phi @ self.A.T) @ self.B.T)

    def weight(self) -> torch.Tensor:
        if self.rank == 0:
            return torch.zeros(self.n_out, self.n_in)
        return self.scale * (self.B @ self.A)


def inject_lora(module: nn.Module, targets: tuple[str, ...], rank: int) -> int:
    """Replace matching ``nn.Linear`` children with :class:`LoRALinear`.

    Returns the number of replaced layers.  ``targets`` match the *attribute
    name* (``qkv``, ``proj``, ``fc1``, ``fc2``, ``head``...), which keeps the
    configuration readable.
    """
    replaced = 0
    for name, child in list(module.named_children()):
        if isinstance(child, nn.Linear) and name in targets:
            setattr(module, name, LoRALinear(child, rank))
            replaced += 1
        else:
            replaced += inject_lora(child, targets, rank)
    return replaced


def mark_only_lora_trainable(module: nn.Module) -> None:
    """Freeze everything except parameters inside LoRA / projection modules."""
    for name, p in module.named_parameters():
        keep = any(k in name for k in ("lora_A", "lora_B", "U", "V"))
        p.requires_grad_(bool(keep))


def lora_parameter_count(module: nn.Module) -> int:
    return sum(
        p.numel() for n, p in module.named_parameters() if "lora_A" in n or "lora_B" in n
    )


def projection_parameter_count(projection: LowRankProjection) -> int:
    if projection.rank == 0:
        return 0
    return int(projection.U.numel() + projection.V.numel())
