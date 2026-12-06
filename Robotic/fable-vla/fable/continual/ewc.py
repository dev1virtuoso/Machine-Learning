"""Online elastic weight consolidation over the dense adapters (baseline).

This is the standard empirical regulariser that FABLE is compared against: after
each task, estimate a diagonal Fisher information over the *adapted parameters* and
keep a quadratic penalty towards the current values.  It needs no replay buffer
either, but it comes with no guarantee and with a cost that is invisible here:
the Fisher is over an ``m x d`` delta per layer, i.e. the same order as the adapter.
"""

from __future__ import annotations

from typing import Dict

import numpy as np
import torch
import torch.nn.functional as F

from ..models.minivla import MiniVLA

__all__ = ["OnlineEWC"]


class OnlineEWC:
    def __init__(
        self,
        lam: float = 50.0,
        n_batches: int = 8,
        gamma: float = 1.0,
        device: torch.device = torch.device("cpu"),
    ) -> None:
        self.lam = float(lam)
        self.n_batches = int(n_batches)
        self.gamma = float(gamma)
        self.device = device
        self.fisher: Dict[str, np.ndarray] = {}
        self.anchor: Dict[str, np.ndarray] = {}

    @property
    def active(self) -> bool:
        return bool(self.fisher) and self.lam > 0

    # -- estimation ----------------------------------------------------------------------
    @torch.no_grad()
    def _to_tensor(self, array: np.ndarray) -> torch.Tensor:
        return torch.from_numpy(array).to(self.device)

    def update(self, model: MiniVLA, dataset, batch_size: int = 32, seed: int = 0) -> None:
        """Estimate the diagonal Fisher on ``dataset`` and memorise the anchor."""
        model.eval()
        model.zero_grad(set_to_none=True)
        fisher = {name: np.zeros_like(layer.delta.detach().cpu().numpy()) for name, layer in model.adapters.items()}
        seen = 0
        rng = np.random.default_rng(seed)
        for i, (images, actions, slots) in enumerate(dataset.batches(batch_size, shuffle=True, rng=rng)):
            if i >= self.n_batches:
                break
            x = self._to_tensor(images)
            y = self._to_tensor(actions)
            s = self._to_tensor(slots)
            pred, _ = model(x, s)
            loss = F.mse_loss(pred, y)
            for layer in model.adapters.layers.values():
                layer.delta.grad = None
            loss.backward()
            for name, layer in model.adapters.items():
                if layer.delta.grad is not None:
                    fisher[name] += (layer.delta.grad.detach().float().cpu().numpy() ** 2) * len(images)
            seen += len(images)
        if seen:
            for name in fisher:
                fisher[name] /= seen
                if name in self.fisher:
                    fisher[name] = self.gamma * self.fisher[name] + fisher[name]
        self.fisher = fisher
        self.anchor = {name: layer.delta.detach().float().cpu().numpy().copy() for name, layer in model.adapters.items()}
        model.zero_grad(set_to_none=True)
        model.train()

    # -- penalty -------------------------------------------------------------------------
    def penalty(self, model: MiniVLA) -> torch.Tensor:
        """``lambda/2 * sum_i F_i (theta_i - theta*_i)^2``."""
        if not self.active:
            return torch.zeros((), device=self.device)
        total = torch.zeros((), device=self.device)
        for name, layer in model.adapters.items():
            if name not in self.fisher:
                continue
            f = torch.as_tensor(self.fisher[name], device=self.device, dtype=layer.delta.dtype)
            anchor = torch.as_tensor(self.anchor[name], device=self.device, dtype=layer.delta.dtype)
            total = total + torch.sum(f * (layer.delta - anchor) ** 2)
        return 0.5 * self.lam * total

    # -- introspection -------------------------------------------------------------------
    def fisher_mass(self) -> float:
        return float(sum(float(np.sum(v)) for v in self.fisher.values()))
