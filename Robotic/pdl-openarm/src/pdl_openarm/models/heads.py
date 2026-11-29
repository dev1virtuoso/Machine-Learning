"""Light-weight heads on top of the latent representation."""
from __future__ import annotations

import torch
import torch.nn as nn


class OnsetHead(nn.Module):
    """Contact-onset classifier: the task every encoder is trained on."""

    def __init__(self, latent_dim: int):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(latent_dim, 64), nn.GELU(), nn.Linear(64, 1))

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return self.net(z).squeeze(-1)


class ForceHead(nn.Module):
    """Absolute log-force regressor (the supervised information ceiling)."""

    def __init__(self, latent_dim: int):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(latent_dim, 64), nn.GELU(), nn.Linear(64, 1))

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return self.net(z).squeeze(-1)
