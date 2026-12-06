"""Closed-loop evaluation: task success, supervised loss, and the features the theory
needs for calibration.

Task success is measured in the simulator, not by regression error: a policy is rolled
out for a fixed horizon and an episode succeeds when the object ends up in the goal bin
(and is still held, for ``grasp`` tasks).  The initial states are fixed per (task,
seed), so every method is evaluated on exactly the same episodes.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from ..config import ExperimentConfig
from ..data.spec import TaskSpec
from ..data.sim import TabletopSim
from ..data.tasks import TaskDataset
from ..models.minivla import MiniVLA

__all__ = ["TaskEval", "Evaluator"]


@dataclass
class TaskEval:
    task: str
    success: float
    grip_fraction: float
    mean_distance: float
    supervised_mse: float

    def to_dict(self) -> Dict[str, float]:
        return {
            "task": self.task,
            "success": round(self.success, 4),
            "grip_fraction": round(self.grip_fraction, 4),
            "mean_distance": round(self.mean_distance, 4),
            "supervised_mse": round(self.supervised_mse, 6),
        }


class Evaluator:
    def __init__(
        self,
        model: MiniVLA,
        cfg: ExperimentConfig,
        device: torch.device,
        memory=None,
    ) -> None:
        self.model = model
        self.cfg = cfg
        self.device = device
        self.memory = memory
        self.image_size = cfg.model.image_size

    # -- policy --------------------------------------------------------------------------
    @torch.no_grad()
    def act(self, images: np.ndarray, slot: int) -> np.ndarray:
        """Batched policy: ``(B, 3, S, S)`` images -> ``(B, horizon, 3)`` actions."""
        self.model.eval()
        x = torch.from_numpy(np.ascontiguousarray(images)).to(self.device)
        s = torch.full((images.shape[0],), int(slot), dtype=torch.long, device=self.device)
        actions, _ = self.model(x, s)
        return actions.float().cpu().numpy()

    # -- task metrics --------------------------------------------------------------------
    def evaluate_task(self, spec: TaskSpec, n_episodes: Optional[int] = None, seed: int = 1234) -> TaskEval:
        n_episodes = int(n_episodes or self.cfg.eval.episodes)
        sim = TabletopSim(
            spec,
            success_tol=self.cfg.eval.success_tol,
            max_steps=self.cfg.eval.max_steps,
        )
        rng = np.random.default_rng(seed)
        result = sim.rollout(
            lambda imgs, slot: self.act(imgs, slot),
            n_episodes=n_episodes,
            rng=rng,
            image_size=self.image_size,
        )
        mse = 0.0
        if self.memory is not None:
            self.memory.sample()
        return TaskEval(
            task=spec.name,
            success=result.success,
            grip_fraction=result.grip_fraction,
            mean_distance=float(result.final_distance.mean()),
            supervised_mse=mse,
        )

    @torch.no_grad()
    def supervised_mse(self, dataset: TaskDataset, batch_size: int = 64) -> float:
        self.model.eval()
        total, count = 0.0, 0
        for images, actions, slots in dataset.batches(batch_size, shuffle=False):
            x = torch.from_numpy(np.ascontiguousarray(images)).to(self.device)
            y = torch.from_numpy(np.ascontiguousarray(actions)).to(self.device)
            s = torch.from_numpy(np.ascontiguousarray(slots)).to(self.device)
            pred, _ = self.model(x, s)
            total += float(F.mse_loss(pred, y, reduction="sum"))
            count += y.numel()
        return total / max(count, 1)

    @torch.no_grad()
    def features_and_targets(self, dataset: TaskDataset, batch_size: int = 64) -> Tuple[np.ndarray, np.ndarray]:
        """Decoder inputs ``h`` (N, d) and flattened targets ``y`` (N, m).

        Used by the theory-calibration experiment to compute empirical losses exactly.
        """
        self.model.eval()
        feats: List[np.ndarray] = []
        targets: List[np.ndarray] = []
        for images, actions, slots in dataset.batches(batch_size, shuffle=False):
            x = torch.from_numpy(np.ascontiguousarray(images)).to(self.device)
            s = torch.from_numpy(np.ascontiguousarray(slots)).to(self.device)
            _, h = self.model(x, s, return_features=True)
            feats.append(h.float().cpu().numpy())
            targets.append(actions.reshape(len(actions), -1))
        return np.concatenate(feats, 0), np.concatenate(targets, 0)
