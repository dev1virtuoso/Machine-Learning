"""Torch datasets, tensor batching and checkpoint / metrics helpers."""

from __future__ import annotations

import json
import os
import random
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import Dataset

__all__ = [
    "EpisodeDataset",
    "set_seed",
    "resolve_device",
    "stack_observations",
    "save_json",
    "load_json",
    "ensure_dir",
]


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_device(name: str = "auto") -> torch.device:
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def ensure_dir(path: str | Path) -> Path:
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p


def save_json(path: str | Path, obj: Any) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, sort_keys=True, default=_jsonable)


def load_json(path: str | Path) -> Any:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _jsonable(o: Any) -> Any:
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, torch.Tensor):
        return o.detach().cpu().tolist()
    raise TypeError(type(o))


class EpisodeDataset(Dataset):
    """Batched behaviour-cloning dataset over recorded episodes."""

    def __init__(self, arrays: dict[str, np.ndarray], indices: np.ndarray | None = None):
        self.arrays = arrays
        self.indices = (
            np.arange(len(arrays["dq"])) if indices is None else np.asarray(indices, dtype=np.int64)
        )
        self.image_mean = 0.5
        self.image_std = 0.5

    def __len__(self) -> int:
        return int(len(self.indices))

    def __getitem__(self, i: int) -> dict[str, torch.Tensor]:
        j = int(self.indices[i])
        img = self.arrays["image"][j].astype(np.float32) / 255.0
        img = (img - self.image_mean) / self.image_std
        return {
            "image": torch.from_numpy(img).permute(2, 0, 1).contiguous(),
            "proprio": torch.from_numpy(self.arrays["proprio"][j].astype(np.float32)),
            "tokens": torch.from_numpy(self.arrays["tokens"][j].astype(np.int64)),
            "token_mask": torch.from_numpy(self.arrays["token_mask"][j].astype(bool)),
            "dq": torch.from_numpy(self.arrays["dq"][j].astype(np.float32)),
            "gripper": torch.tensor(float(self.arrays["gripper"][j]), dtype=torch.float32),
            "z": torch.from_numpy(self.arrays["z"][j].astype(np.float32)),
            "target": torch.from_numpy(self.arrays["target"][j].astype(np.float32)),
        }

    def split_by_episode(self, frac: float, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
        """Return ``(train_indices, val_indices)`` split at the *episode* level."""
        eps = np.unique(self.arrays["episode"][self.indices])
        rng = np.random.default_rng(seed)
        rng.shuffle(eps)
        n_val = max(1, int(round(len(eps) * frac)))
        val_eps = set(eps[:n_val].tolist())
        mask = np.array([e in val_eps for e in self.arrays["episode"][self.indices]])
        return self.indices[~mask], self.indices[mask]


def stack_observations(obs_list) -> dict[str, torch.Tensor]:
    """Stack a list of :class:`~lowrank_vla.sim.scene.Observation` into tensors."""
    imgs = np.stack([o.image for o in obs_list]).astype(np.float32) / 255.0
    imgs = (imgs - 0.5) / 0.5
    return {
        "image": torch.from_numpy(imgs).permute(0, 3, 1, 2).contiguous(),
        "proprio": torch.from_numpy(np.stack([o.proprio for o in obs_list])),
        "tokens": torch.from_numpy(np.stack([o.tokens for o in obs_list])),
        "token_mask": torch.from_numpy(np.stack([o.token_mask for o in obs_list])),
        "target": torch.from_numpy(np.stack([o.target_xyz for o in obs_list])).float(),
    }
