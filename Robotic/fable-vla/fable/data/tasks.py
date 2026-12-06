"""Dataset construction for the procedural tabletop stream.

A dataset is generated *procedurally and deterministically* from a task spec: no
downloads, no assets, no simulator binary.  Each sample is a
``(image, instruction_slot, action_chunk)`` triple produced by rolling the scripted
expert from a randomised state.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterator, Optional, Sequence, Tuple

import numpy as np

from .render import render_state
from .sim import SimState, TabletopSim
from .spec import TaskSpec

__all__ = ["TaskDataset", "build_task_dataset", "build_stream_datasets", "sample_eval_states"]


@dataclass
class TaskDataset:
    """A supervision split for one task."""

    spec: TaskSpec
    images: np.ndarray      # (N, 3, S, S) float32 in [0, 1]
    slots: np.ndarray       # (N,) int64 instruction slot
    actions: np.ndarray     # (N, H, 3) float32 in [-1, 1]

    def __len__(self) -> int:
        return int(self.images.shape[0])

    @property
    def horizon(self) -> int:
        return int(self.actions.shape[1])

    def batches(
        self,
        batch_size: int,
        shuffle: bool = True,
        rng: Optional[np.random.Generator] = None,
        drop_last: bool = False,
    ) -> Iterator[Tuple[np.ndarray, np.ndarray, np.ndarray]]:
        n = len(self)
        order = np.arange(n)
        if shuffle:
            rng = rng or np.random.default_rng()
            rng.shuffle(order)
        limit = (n // batch_size) * batch_size if drop_last else n
        for start in range(0, limit, batch_size):
            idx = order[start : start + batch_size]
            yield self.images[idx], self.actions[idx], self.slots[idx]

    def subset(self, n: int, seed: int = 0) -> "TaskDataset":
        if n >= len(self):
            return self
        idx = np.random.default_rng(seed).choice(len(self), size=n, replace=False)
        return TaskDataset(self.spec, self.images[idx], self.slots[idx], self.actions[idx])


def build_task_dataset(
    spec: TaskSpec,
    n: int,
    image_size: int = 64,
    horizon: int = 8,
    seed: int = 0,
    max_prefix: int = 14,
    **sim_kwargs,
) -> TaskDataset:
    """Generate ``n`` demonstrations for ``spec`` by rolling the scripted expert.

    The initial state is randomised, then advanced by a random number of expert steps
    (``max_prefix``) so that the dataset covers the whole expert trajectory instead of
    only its first state -- this matters for closed-loop evaluation.
    """
    rng = np.random.default_rng(seed)
    sim = TabletopSim(spec, **sim_kwargs)
    state = sim.reset(n, rng)
    prefix = rng.integers(0, max_prefix + 1, size=n)
    captured = state.copy()
    for t in range(max_prefix):
        state = sim.step(state, sim.expert_action(state))
        mask = prefix == (t + 1)
        if mask.any():
            captured = captured.merge(state, mask)
    images = render_state(captured, spec, size=image_size)
    chunks = sim.expert_chunk(captured, horizon).transpose(1, 0, 2).astype(np.float32)
    slots = np.full(n, spec.slot, dtype=np.int64)
    return TaskDataset(spec=spec, images=images, slots=slots, actions=chunks)


def build_stream_datasets(
    specs: Sequence[TaskSpec],
    n_train: int,
    n_val: int,
    image_size: int = 64,
    horizon: int = 8,
    seed: int = 0,
) -> Dict[str, Dict[str, TaskDataset]]:
    """Build ``{task_name: {"train": ..., "val": ...}}`` for a contiguous stream."""
    out: Dict[str, Dict[str, TaskDataset]] = {}
    for i, spec in enumerate(specs):
        train = build_task_dataset(spec, n_train, image_size, horizon, seed=seed + 1000 * i)
        val = build_task_dataset(spec, n_val, image_size, horizon, seed=seed + 1000 * i + 501)
        out[spec.name] = {"train": train, "val": val}
    return out


def sample_eval_states(spec: TaskSpec, n: int, seed: int = 12345, **sim_kwargs) -> SimState:
    """Fixed initial states for closed-loop evaluation (identical across methods)."""
    rng = np.random.default_rng(seed)
    sim = TabletopSim(spec, **sim_kwargs)
    return sim.reset(n, rng)


def dataset_summary(dataset: TaskDataset) -> Dict[str, object]:
    return {
        "task": dataset.spec.name,
        "n": len(dataset),
        "horizon": dataset.horizon,
        "image_shape": list(dataset.images.shape[1:]),
        "action_mean": dataset.actions.reshape(-1, 3).mean(axis=0).round(4).tolist(),
        "action_std": dataset.actions.reshape(-1, 3).std(axis=0).round(4).tolist(),
        "grip_fraction": float((dataset.actions[..., 2] > 0).mean()),
    }
