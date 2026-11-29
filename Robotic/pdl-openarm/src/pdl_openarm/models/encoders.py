"""Small convolutional encoders used in place of a frozen VLM/VLA backbone.

The report's PDL is architecture-agnostic: it shapes whatever encoder produces
``z``.  Here the encoder is a compact CNN trained from scratch on the contact
benchmark, so that the experiment isolates the *geometry* of the representation
from the (unavailable) pretrained backbone.  The interface -- ``encode(images)
-> z`` -- matches what a ViT/VLA backbone would expose, so swapping in a real
backbone only requires changing this module.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn

from pdl_openarm.config import ModelConfig


class ImageEncoder(nn.Module):
    """Conv trunk + projection head; ``forward`` returns the latent ``z``."""

    def __init__(self, in_channels: int = 6, width: int = 20, latent_dim: int = 64):
        super().__init__()
        self.in_channels = in_channels
        self.width = width
        self.latent_dim = latent_dim
        w = width
        self.features = nn.Sequential(
            nn.Conv2d(in_channels, w, 5, stride=2, padding=2),
            nn.GroupNorm(4, w),
            nn.GELU(),
            nn.Conv2d(w, 2 * w, 3, stride=2, padding=1),
            nn.GroupNorm(4, 2 * w),
            nn.GELU(),
            nn.Conv2d(2 * w, 4 * w, 3, stride=2, padding=1),
            nn.GroupNorm(4, 4 * w),
            nn.GELU(),
            nn.Conv2d(4 * w, 8 * w, 3, stride=2, padding=1),
            nn.GroupNorm(4, 8 * w),
            nn.GELU(),
            # 4x4 (not 3x3): MPS requires divisible adaptive-pool sizes
            nn.AdaptiveAvgPool2d(4),
        )
        self.proj = nn.Sequential(
            nn.Flatten(),
            nn.Linear(8 * w * 16, 192),
            nn.GELU(),
            nn.Linear(192, latent_dim),
        )

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        return self.proj(self.features(images))


class ForceInjectedEncoder(nn.Module):
    """Modality-injection baseline: the force reading is an extra input channel.

    This mirrors ForceVLA-style injection (report Section 6.3): the force is not
    organised in the latent space, it is *appended* to the input, so it is
    available only when a force sensor is present at inference time.
    """

    def __init__(self, base: ImageEncoder, latent_dim: int = 64):
        super().__init__()
        self.base = base
        self.force_mlp = nn.Sequential(nn.Linear(1, 16), nn.GELU(), nn.Linear(16, 16), nn.GELU())
        self.fuse = nn.Linear(latent_dim + 16, latent_dim)

    def forward(self, images: torch.Tensor, force: torch.Tensor | None = None) -> torch.Tensor:
        z = self.base(images)
        if force is None:
            force = torch.zeros(images.shape[0], 1, device=images.device, dtype=z.dtype)
        else:
            force = force.reshape(-1, 1)
            # standardise with a fixed scale: ln(1 + F) keeps the input bounded
            force = torch.log1p(force.clamp_min(0.0))
        return self.fuse(torch.cat([z, self.force_mlp(force)], dim=-1))


def build_encoder(cfg: ModelConfig) -> ImageEncoder | ForceInjectedEncoder:
    in_channels = 3 * cfg.n_frames
    base = ImageEncoder(in_channels=in_channels, width=cfg.width, latent_dim=cfg.latent_dim)
    if cfg.force_input:
        return ForceInjectedEncoder(base, latent_dim=cfg.latent_dim)
    return base


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


@dataclass
class ModelBundle:
    """Encoder + directions + metadata, saved as a single checkpoint."""

    encoder: nn.Module
    cfg: ModelConfig
    variant: str
    extra: dict | None = None
