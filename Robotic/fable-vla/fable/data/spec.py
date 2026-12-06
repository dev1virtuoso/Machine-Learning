"""Task specifications for the procedural tabletop stream.

Five sequential manipulation tasks are used by default.  They differ along three
axes that matter for continual adaptation:

* **appearance** (colour / shape / size) -- the visual feature distribution moves,
* **goal location** -- the action target moves,
* **skill mode** -- ``grasp`` (close the gripper, carry) vs ``push`` (never close
  the gripper: the object is too heavy and slips when grasped).

The ``pretrain`` tasks are *different* from the fine-tuning stream: a generic
pick-and-place mixture over all colours/shapes/sizes.  The frozen backbone is
therefore a plausible pre-trained VLA, not a model that has already seen the
downstream tasks (which would make the forgetting experiment vacuous).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

PALETTE: Dict[str, Tuple[float, float, float]] = {
    "red": (0.86, 0.16, 0.16),
    "blue": (0.16, 0.36, 0.88),
    "green": (0.16, 0.72, 0.30),
    "yellow": (0.95, 0.80, 0.12),
    "purple": (0.55, 0.25, 0.75),
    "orange": (0.95, 0.55, 0.10),
}


@dataclass
class TaskSpec:
    """A single manipulation task in the stream."""

    name: str
    slot: int                       # instruction-embedding index
    mode: str = "grasp"             # "grasp" | "push"
    shape: str = "cube"             # "cube" | "sphere" | "cylinder"
    color: str = "red"
    size: float = 0.075             # object half-extent in table units
    goal: Optional[Tuple[float, float]] = (0.80, 0.20)
    mixed: bool = False             # sample appearance/goal per episode (pretraining)
    seed: int = 0
    description: str = ""

    # -- derived ------------------------------------------------------------------------
    @property
    def requires_grip(self) -> bool:
        return self.mode == "grasp"

    @property
    def rgb(self) -> np.ndarray:
        return np.asarray(PALETTE[self.color], dtype=np.float32)

    def to_dict(self) -> Dict[str, object]:
        return {
            "name": self.name,
            "slot": self.slot,
            "mode": self.mode,
            "shape": self.shape,
            "color": self.color,
            "size": self.size,
            "goal": list(self.goal) if self.goal is not None else None,
            "mixed": self.mixed,
            "requires_grip": self.requires_grip,
            "description": self.description,
        }

    def appearance_for(self, rng: np.random.Generator, n: int) -> Tuple[np.ndarray, ...]:
        """Per-episode appearance parameters ``(shape_id, rgb (n,3), size (n,))``."""
        shape_ids = {"cube": 0, "sphere": 1, "cylinder": 2}
        if not self.mixed:
            return (
                np.full(n, shape_ids[self.shape], dtype=np.int64),
                np.tile(self.rgb[None, :], (n, 1)),
                np.full(n, self.size, dtype=np.float32),
            )
        names = list(PALETTE)
        colors = np.stack([PALETTE[names[i]] for i in rng.integers(0, len(names), n)]).astype(np.float32)
        shapes = rng.integers(0, 3, n).astype(np.int64)
        sizes = rng.uniform(0.050, 0.085, n).astype(np.float32)
        return shapes, colors, sizes

    def goal_for(self, rng: np.random.Generator, n: int) -> np.ndarray:
        if self.mixed or self.goal is None:
            return rng.uniform(0.15, 0.85, size=(n, 2)).astype(np.float32)
        return np.tile(np.asarray(self.goal, dtype=np.float32)[None, :], (n, 1))


# --------------------------------------------------------------------------------------
# The downstream stream (order matters: this is what the continual learner sees)
# --------------------------------------------------------------------------------------
STREAM_TASKS: List[TaskSpec] = [
    TaskSpec(
        name="grasp_red_cube",
        slot=0,
        mode="grasp",
        shape="cube",
        color="red",
        size=0.070,
        goal=(0.80, 0.20),
        description="Pick the red cube and place it in the top-right bin.",
    ),
    TaskSpec(
        name="grasp_blue_ball",
        slot=1,
        mode="grasp",
        shape="sphere",
        color="blue",
        size=0.062,
        goal=(0.20, 0.80),
        description="Pick the blue ball and place it in the bottom-left bin.",
    ),
    TaskSpec(
        name="push_green_cylinder",
        slot=2,
        mode="push",
        shape="cylinder",
        color="green",
        size=0.085,
        goal=(0.85, 0.50),
        description="Push the heavy green cylinder to the right-hand bin.",
    ),
    TaskSpec(
        name="grasp_yellow_cube",
        slot=3,
        mode="grasp",
        shape="cube",
        color="yellow",
        size=0.055,
        goal=(0.20, 0.20),
        description="Pick the small yellow cube and place it in the top-left bin.",
    ),
    TaskSpec(
        name="push_red_cube",
        slot=4,
        mode="push",
        shape="cube",
        color="red",
        size=0.085,
        goal=(0.80, 0.80),
        description="Push the heavy red cube to the bottom-right bin.",
    ),
]


def pretrain_tasks(n_slots: int = 5, seed: int = 7) -> List[TaskSpec]:
    """Generic pick-and-place mixture used to build the frozen backbone."""
    rng = np.random.default_rng(seed)
    specs: List[TaskSpec] = []
    for slot in range(n_slots):
        specs.append(
            TaskSpec(
                name=f"pretrain_{slot}",
                slot=slot,
                mode="grasp",
                shape="cube",
                color="red",
                size=0.07,
                goal=(0.5, 0.5),
                mixed=True,
                seed=int(rng.integers(0, 10_000)),
                description="Generic pick-and-place (mixed objects and bins).",
            )
        )
    return specs


def task_names(specs: Sequence[TaskSpec]) -> List[str]:
    return [s.name for s in specs]


def instruction_vocab_size(n_tasks: int, extra: int = 4) -> int:
    """Instruction slots: one per stream task plus spare slots for future skills."""
    return int(n_tasks + extra)
