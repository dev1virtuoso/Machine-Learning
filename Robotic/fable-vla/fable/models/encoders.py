"""Frozen encoders for the MiniVLA proxy.

Two design choices matter for this benchmark, and both are about *localisation*:

* **No global average pooling.**  A GAP tower is translation invariant, so a linear
  action head on top of it cannot compute ``object_position - gripper_position``.
  The tower instead returns a flattened ``6 x 6`` spatial descriptor, which keeps
  position information and therefore keeps the closed-loop task learnable.
* **CoordConv input.**  Two normalised coordinate channels are appended to the RGB
  image so that "where" is representable by a *linear* readout of pooled features.

Both encoders are frozen after pretraining; the continual stream may only move the
low-rank adapter on the action decoder.  That is what makes the linear-regression
theory exact -- features are stationary across tasks and only a linear readout moves.
"""

from __future__ import annotations


import torch
import torch.nn as nn

__all__ = ["SmallVisionEncoder", "InstructionEncoder", "freeze_module"]


def freeze_module(module: nn.Module) -> nn.Module:
    for p in module.parameters():
        p.requires_grad_(False)
    return module


class ConvBlock(nn.Module):
    def __init__(self, c_in: int, c_out: int, kernel: int = 3, stride: int = 2) -> None:
        super().__init__()
        pad = kernel // 2
        self.conv = nn.Conv2d(c_in, c_out, kernel, stride=stride, padding=pad, bias=False)
        self.norm = nn.GroupNorm(num_groups=min(8, c_out), num_channels=c_out)
        self.act = nn.GELU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(self.norm(self.conv(x)))


def _coord_channels(x: torch.Tensor) -> torch.Tensor:
    """Append normalised x/y coordinate channels (CoordConv)."""
    b, _, h, w = x.shape
    ys = torch.linspace(-1.0, 1.0, h, device=x.device, dtype=x.dtype).view(1, 1, h, 1)
    xs = torch.linspace(-1.0, 1.0, w, device=x.device, dtype=x.dtype).view(1, 1, 1, w)
    return torch.cat([x, xs.expand(b, 1, h, w), ys.expand(b, 1, h, w)], dim=1)


class SmallVisionEncoder(nn.Module):
    """``3 x H x W`` image -> ``feat_dim`` spatial descriptor (4 strided conv blocks)."""

    def __init__(
        self,
        width: int = 32,
        feat_dim: int = 128,
        image_size: int = 96,
        in_channels: int = 3,
    ) -> None:
        super().__init__()
        c1, c2, c3, c4 = width, width * 2, width * 4, width * 2
        self.blocks = nn.Sequential(
            ConvBlock(in_channels + 2, c1, kernel=5, stride=2),
            ConvBlock(c1, c2, kernel=3, stride=2),
            ConvBlock(c2, c3, kernel=3, stride=2),
            ConvBlock(c3, c4, kernel=3, stride=2),
        )
        self.grid = max(image_size // 16, 1)
        self.spatial_dim = c4 * self.grid * self.grid
        self.proj = nn.Linear(self.spatial_dim, feat_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = (x - 0.5) / 0.5  # images arrive in [0, 1]
        h = self.blocks(_coord_channels(x))
        h = h.flatten(1)
        return self.proj(h)


class InstructionEncoder(nn.Module):
    """Instruction slot -> a learned frozen embedding (a language-instruction analogue)."""

    def __init__(self, vocab_size: int, feat_dim: int = 128, seed: int = 0) -> None:
        super().__init__()
        gen = torch.Generator().manual_seed(seed)
        table = torch.randn(vocab_size, feat_dim, generator=gen) * 0.05
        self.table = nn.Parameter(table, requires_grad=False)

    def forward(self, slots: torch.Tensor) -> torch.Tensor:
        return torch.nn.functional.embedding(slots, self.table)
