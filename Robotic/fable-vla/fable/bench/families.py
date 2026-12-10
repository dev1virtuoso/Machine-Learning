"""Semantic-conflict benchmark families for the existing NumPy tabletop simulator.

Why this module exists
----------------------
The v0.1 stream's five tasks differ in *appearance*: a pixel-only policy can tell
them apart, so success there does not demonstrate instruction grounding.  Real
continual-VLA failures are semantic: the same scene with a different instruction
("put the red cube in the sink" vs "put the red cube on the table").

This module builds a declarative suite of conflict families on top of the
**existing** :class:`fable.data.spec.TaskSpec` / :class:`fable.data.sim.TabletopSim`
/ :func:`fable.data.render.render_state` code -- nothing in the simulator is forked:

``appearance``
    The v0.1 regime: visual appearance and skill (grasp/push) move together, so
    the tasks are pixel-separable.  It is the *baseline family* that the semantic
    families are contrasted with.
``goal``
    IDENTICAL scene, objects, colours, sizes and initial states; the two tasks
    differ **only** in the instruction and in which of two visually identical
    receptacles counts as success.  The renderer's built-in target ring is
    suppressed and two fixed receptacle markers are drawn instead, so the initial
    observations are pixel-identical (verified by a test with RMS difference 0).
``sequence``
    Same final arrangement, different order of the two objects.  A thin
    :class:`DualObjectTabletopSim` subclass reuses the base physics/expert for the
    *active* object and requires both objects to end in their bins, with the
    order enforced by construction (the inactive object is stationary and cannot
    be moved until the first one is placed).
``distractor``
    Extra, visually salient but task-irrelevant objects are rendered on the table.
    The target and success criterion are unchanged; this family measures whether
    a policy grounds the instruction instead of latching onto salient pixels.
``heldout``
    Compositional combinations never seen in the training stream (push x ball,
    grasp x purple cylinder, sink x orange sphere); evaluated only *after* the
    stream to measure transfer.

Integration with the stock runner
---------------------------------
``fable.continual.stream.run_stream`` builds datasets and evaluates through the
stock ``TabletopSim`` / ``render_state``.  :func:`semantic_benchmark_mode` is a
documented, exception-safe context manager that temporarily installs this
module's sim factory and observation renderer in ``fable.data.tasks`` and
``fable.continual.evaluator``, and records each rollout's per-episode success so
the benchmark can compute paired, episode-level statistics.  Every patched
attribute is restored on exit; existing files are never edited.
"""

from __future__ import annotations

import contextlib
from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import yaml

from ..data.render import GOAL_RGB, render_scene
from ..data.render import render_state as _base_render_state
from ..data.sim import SimState, TabletopSim
from ..data.spec import PALETTE, TaskSpec

__all__ = [
    "SUITE_NAME",
    "Distractor",
    "SemanticTaskSpec",
    "DualSimState",
    "DualObjectTabletopSim",
    "ConflictFamily",
    "BenchmarkSuite",
    "classic_tasks",
    "goal_tasks",
    "sequence_tasks",
    "distractor_tasks",
    "heldout_tasks",
    "build_suite",
    "load_suite",
    "save_suite",
    "make_tabletop_sim",
    "render_observation",
    "semantic_benchmark_mode",
    "EpisodeRecorder",
    "calibrate_suite",
]

SUITE_NAME = "semantic_conflict"

#: Receptacle positions used by the goal-conflict family and the heldout goal task.
RECEPTACLES: Tuple[Tuple[str, float, float], ...] = (
    ("sink", 0.18, 0.22),
    ("table", 0.82, 0.78),
)

_OFFSCREEN = np.asarray([-4.0, -4.0], dtype=np.float32)
_SHAPE_IDS = {"cube": 0, "sphere": 1, "cylinder": 2}
_BASE_TABLETOP = TabletopSim  # captured before the benchmark context can patch anything


# ======================================================================================
# Declarative spec additions
# ======================================================================================
@dataclass(frozen=True)
class Distractor:
    """A rendered-only object: visually salient, physically irrelevant."""

    shape: str = "sphere"
    color: str = "blue"
    xy: Tuple[float, float] = (0.45, 0.35)
    size: float = 0.060

    def __post_init__(self) -> None:
        if self.shape not in _SHAPE_IDS:
            raise ValueError(f"distractor shape must be one of {sorted(_SHAPE_IDS)}, got {self.shape!r}")
        if self.color not in PALETTE:
            raise ValueError(f"distractor color must be one of {sorted(PALETTE)}, got {self.color!r}")
        object.__setattr__(self, "xy", (float(self.xy[0]), float(self.xy[1])))

    @property
    def rgb(self) -> np.ndarray:
        return np.asarray(PALETTE[self.color], dtype=np.float32)

    def to_dict(self) -> Dict[str, object]:
        return {"shape": self.shape, "color": self.color, "xy": list(self.xy), "size": self.size}

    @classmethod
    def from_dict(cls, raw: Dict[str, Any]) -> "Distractor":
        return cls(
            shape=str(raw.get("shape", "sphere")),
            color=str(raw.get("color", "blue")),
            xy=tuple(raw.get("xy", (0.45, 0.35))),  # type: ignore[arg-type]
            size=float(raw.get("size", 0.060)),
        )


@dataclass
class SemanticTaskSpec(TaskSpec):
    """A :class:`TaskSpec` plus the declarative bits a semantic family needs.

    It remains a ``TaskSpec`` subclass on purpose: the stock simulator, dataset
    builder, evaluator and ``run_stream`` all keep working unchanged.  ``goal`` is
    still the success location used by the stock physics/success predicate; the
    extra fields only affect rendering (receptacle markers, distractors) and, for
    ``sequence``, the dual-object mechanics.
    """

    family: str = ""
    instruction: str = ""
    conflict_axis: str = ""
    scene_seed: int = 0
    receptacles: Tuple[Tuple[str, float, float], ...] = ()
    target_receptacle: str = ""
    distractors: Tuple[Distractor, ...] = ()
    # -- sequence family only ---------------------------------------------------------
    second_shape: str = "sphere"
    second_color: str = "blue"
    second_size: float = 0.062
    second_goal: Optional[Tuple[float, float]] = None
    first_object: int = 0
    # -- heldout family only ----------------------------------------------------------
    heldout_of: str = ""
    notes: str = ""

    def __post_init__(self) -> None:
        if not self.instruction:
            self.instruction = self.description or self.name
        if not self.description:
            self.description = self.instruction
        if self.goal is not None:
            self.goal = (float(self.goal[0]), float(self.goal[1]))
        if self.second_goal is not None:
            self.second_goal = (float(self.second_goal[0]), float(self.second_goal[1]))
        self.receptacles = tuple(
            (str(r[0]), float(r[1]), float(r[2])) for r in (self.receptacles or ())
        )
        self.distractors = tuple(
            d if isinstance(d, Distractor) else Distractor.from_dict(d) for d in (self.distractors or ())
        )
        if self.family == "sequence" and self.second_goal is None:
            raise ValueError(f"sequence task {self.name!r} needs second_goal")

    def to_dict(self) -> Dict[str, object]:
        d = super().to_dict()
        d.update(
            {
                "family": self.family,
                "instruction": self.instruction,
                "conflict_axis": self.conflict_axis,
                "scene_seed": int(self.scene_seed),
                "receptacles": [list(r) for r in self.receptacles],
                "target_receptacle": self.target_receptacle,
                "distractors": [x.to_dict() for x in self.distractors],
                "second_shape": self.second_shape,
                "second_color": self.second_color,
                "second_size": float(self.second_size),
                "second_goal": list(self.second_goal) if self.second_goal is not None else None,
                "first_object": int(self.first_object),
                "heldout_of": self.heldout_of,
                "notes": self.notes,
            }
        )
        return d

    @classmethod
    def from_dict(cls, raw: Dict[str, Any]) -> "SemanticTaskSpec":
        known = {f.name for f in fields(cls)}
        kwargs: Dict[str, Any] = {}
        for key, value in dict(raw).items():
            if key not in known:
                if key in {"requires_grip"}:  # derived property, not a field
                    continue
                raise KeyError(f"unknown semantic task field {key!r}")
            if key == "receptacles":
                value = tuple(tuple(r) for r in (value or ()))
            elif key == "distractors":
                value = tuple(Distractor.from_dict(d) for d in (value or ()))
            elif key in {"goal", "second_goal"} and value is not None:
                value = tuple(float(v) for v in value)
            kwargs[key] = value
        return cls(**kwargs)


# ======================================================================================
# Observation renderer (shared by datasets and evaluation)
# ======================================================================================
def _tile_offscreen(batch: int) -> np.ndarray:
    return np.tile(_OFFSCREEN[None, :], (batch, 1))


def _scene(
    state: Any,
    spec: TaskSpec,
    size: int,
    *,
    goal_xy: np.ndarray,
    obj: Optional[np.ndarray] = None,
    grip: Optional[np.ndarray] = None,
    gripped: Optional[np.ndarray] = None,
    shape_ids: Optional[np.ndarray] = None,
    rgb: Optional[np.ndarray] = None,
    object_size: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Render one :func:`render_scene` layer for ``state`` with an explicit goal ring."""
    return render_scene(
        state.grip if grip is None else grip,
        state.obj if obj is None else obj,
        goal_xy,
        state.gripped if gripped is None else gripped,
        spec,
        size=size,
        shape_ids=shape_ids if shape_ids is not None else getattr(state, "shape_ids", None),
        object_rgb=rgb if rgb is not None else getattr(state, "rgb", None),
        object_size=object_size if object_size is not None else getattr(state, "size", None),
    )


def _ring_masks(center: Sequence[float], size: int, ss: int = 2) -> Tuple[np.ndarray, np.ndarray]:
    """Antialiased ring / cross alpha masks, matching the stock renderer geometry."""
    n = int(size) * int(ss)
    coords = (np.arange(n, dtype=np.float32) + 0.5) / n
    ys, xs = np.meshgrid(coords, coords, indexing="ij")
    gdx = xs - float(center[0])
    gdy = ys - float(center[1])
    gd = np.sqrt(gdx * gdx + gdy * gdy)
    ring = ((gd < 0.105) & (gd > 0.085)).astype(np.float32)
    cross = (
        ((np.abs(gdx) < 0.006) & (np.abs(gdy) < 0.05))
        | ((np.abs(gdy) < 0.006) & (np.abs(gdx) < 0.05))
    ).astype(np.float32)
    ring = ring.reshape(size, ss, size, ss).mean(axis=(1, 3))
    cross = cross.reshape(size, ss, size, ss).mean(axis=(1, 3))
    return ring, cross


def _overlay_ring(img: np.ndarray, center: Sequence[float], size: int) -> np.ndarray:
    """Draw one receptacle marker (ring + cross) on an ``(B, 3, S, S)`` image batch."""
    ring, cross = _ring_masks(center, size)
    out = img * (1.0 - ring)[None, None] + GOAL_RGB[None, :, None, None] * ring[None, None]
    out = out * (1.0 - cross)[None, None] + (GOAL_RGB * 0.88)[None, :, None, None] * cross[None, None]
    return out


def _overlay_object(
    img: np.ndarray, xy: Sequence[float], shape: str, rgb: np.ndarray, obj_size: float, spec: TaskSpec, size: int
) -> np.ndarray:
    """Draw a static (rendered-only) object by diffing two renders of the stock renderer."""
    batch = int(img.shape[0])
    off = _tile_offscreen(batch)
    empty = np.zeros(batch, dtype=bool)
    background = render_scene(off, off, off, empty, spec, size=size)
    layer = render_scene(
        off,
        np.tile(np.asarray(xy, dtype=np.float32)[None, :], (batch, 1)),
        off,
        empty,
        spec,
        size=size,
        shape_ids=np.full(batch, _SHAPE_IDS[shape], dtype=np.int64),
        object_rgb=np.tile(np.asarray(rgb, dtype=np.float32)[None, :], (batch, 1)),
        object_size=np.full(batch, float(obj_size), dtype=np.float32),
    )
    diff = np.abs(layer - background).sum(axis=1) > 1e-6
    return np.where(diff[:, None, :, :], layer, img)


def render_observation(state: Any, spec: TaskSpec, size: int = 64, **kwargs: Any) -> np.ndarray:
    """Family-aware observation renderer; drops in for ``render_scene``/``render_state``.

    Only tasks carrying a semantic ``family`` are special-cased; every other spec
    is rendered by the stock renderer, so pretraining data and legacy tasks are
    unaffected.
    """
    family = getattr(spec, "family", "") or ""
    if family == "goal":
        batch = int(np.asarray(state.grip).shape[0])
        img = _scene(state, spec, size, goal_xy=_tile_offscreen(batch))
        for _name, x, y in spec.receptacles:
            img = _overlay_ring(img, (x, y), size)
        return np.clip(img, 0.0, 1.0).astype(np.float32)
    if family == "distractor":
        img = _base_render_state(state, spec, size=size, **kwargs)
        for distractor in spec.distractors:
            img = _overlay_object(img, distractor.xy, distractor.shape, distractor.rgb,
                                  distractor.size, spec, size)
        return np.clip(img, 0.0, 1.0).astype(np.float32)
    if family == "sequence":
        batch = int(np.asarray(state.grip).shape[0])
        img = _scene(state, spec, size, goal_xy=_tile_offscreen(batch))
        if batch:
            img = _overlay_sequence_object(img, state, spec, size)
            # sequence tasks share one final arrangement, so all samples share the same
            # two goal rings; drawing them from the first sample is exact.
            img = _overlay_ring(img, state.goal[0], size)
            img = _overlay_ring(img, state.goal2[0], size)
        return np.clip(img, 0.0, 1.0).astype(np.float32)
    return _base_render_state(state, spec, size=size, **kwargs)


def _overlay_sequence_object(
    img: np.ndarray, state: DualSimState, spec: SemanticTaskSpec, size: int
) -> np.ndarray:
    """Overlay the second object for a batch of dual-object states."""
    batch = int(img.shape[0])
    off = _tile_offscreen(batch)
    empty = np.zeros(batch, dtype=bool)
    background = render_scene(off, off, off, empty, spec, size=size)
    layer = render_scene(
        off,
        state.obj2,
        off,
        empty,
        spec,
        size=size,
        shape_ids=state.shape_ids2,
        object_rgb=state.rgb2,
        object_size=state.size2,
    )
    diff = np.abs(layer - background).sum(axis=1) > 1e-6
    return np.where(diff[:, None, :, :], layer, img)


# ======================================================================================
# Dual-object simulator for the sequence family
# ======================================================================================
@dataclass
class DualSimState(SimState):
    """``SimState`` for two graspable objects plus the sequence progress flag."""

    obj2: np.ndarray                # (B, 2)
    goal2: np.ndarray               # (B, 2)
    gripped2: np.ndarray            # (B,) bool
    shape_ids2: np.ndarray          # (B,)
    rgb2: np.ndarray                # (B, 3)
    size2: np.ndarray               # (B,)
    phase: np.ndarray               # (B,) 0 = acting on ``first_object``, 1 = second
    released: np.ndarray            # (B,) bool, first object placed

    def copy(self) -> "DualSimState":
        return DualSimState(
            grip=self.grip.copy(), obj=self.obj.copy(), goal=self.goal.copy(),
            gripped=self.gripped.copy(), shape_ids=self.shape_ids.copy(), rgb=self.rgb.copy(),
            size=self.size.copy(), obj2=self.obj2.copy(), goal2=self.goal2.copy(),
            gripped2=self.gripped2.copy(), shape_ids2=self.shape_ids2.copy(),
            rgb2=self.rgb2.copy(), size2=self.size2.copy(), phase=self.phase.copy(),
            released=self.released.copy(),
        )

    def take(self, idx: np.ndarray) -> "DualSimState":
        return DualSimState(
            grip=self.grip[idx], obj=self.obj[idx], goal=self.goal[idx],
            gripped=self.gripped[idx], shape_ids=self.shape_ids[idx], rgb=self.rgb[idx],
            size=self.size[idx], obj2=self.obj2[idx], goal2=self.goal2[idx],
            gripped2=self.gripped2[idx], shape_ids2=self.shape_ids2[idx], rgb2=self.rgb2[idx],
            size2=self.size2[idx], phase=self.phase[idx], released=self.released[idx],
        )

    def merge(self, other: "DualSimState", mask: np.ndarray) -> "DualSimState":
        m = mask[:, None]
        out = self.copy()
        out.grip = np.where(m, other.grip, self.grip)
        out.obj = np.where(m, other.obj, self.obj)
        out.goal = np.where(m, other.goal, self.goal)
        out.gripped = np.where(mask, other.gripped, self.gripped)
        out.obj2 = np.where(m, other.obj2, self.obj2)
        out.goal2 = np.where(m, other.goal2, self.goal2)
        out.gripped2 = np.where(mask, other.gripped2, self.gripped2)
        out.phase = np.where(mask, other.phase, self.phase)
        out.released = np.where(mask, other.released, self.released)
        out.shape_ids = np.where(mask, other.shape_ids, self.shape_ids)
        out.rgb = np.where(m, other.rgb, self.rgb)
        out.size = np.where(mask, other.size, self.size)
        out.shape_ids2 = np.where(mask, other.shape_ids2, self.shape_ids2)
        out.rgb2 = np.where(m, other.rgb2, self.rgb2)
        out.size2 = np.where(mask, other.size2, self.size2)
        return out


class DualObjectTabletopSim(TabletopSim):
    """Two-object tabletop: reuse the stock single-object physics for the active object.

    The robot acts on one object at a time.  ``phase == 0`` means "work on
    ``spec.first_object``", ``phase == 1`` means "work on the other one".  The
    inactive object is held stationary, so the order encoded by the instruction is
    enforced by construction: object two cannot move before object one is placed.
    Final success = both objects in their bins **and** the first object completed,
    which makes the two sequence tasks share an identical final arrangement but
    different success predicates.
    """

    def __init__(self, spec: SemanticTaskSpec, **kwargs: Any) -> None:
        if spec.family != "sequence":
            raise ValueError("DualObjectTabletopSim is only for sequence-family specs")
        if spec.mode != "grasp":
            raise ValueError("sequence family requires mode='grasp'")
        super().__init__(spec, **kwargs)
        self.spec: SemanticTaskSpec = spec

    # -- construction -----------------------------------------------------------------
    def reset(
        self,
        n: int,
        rng: Optional[np.random.Generator] = None,
        goal: Optional[np.ndarray] = None,
        grip: Optional[np.ndarray] = None,
        obj: Optional[np.ndarray] = None,
        spread: Tuple[float, float] = (0.25, 0.75),
    ) -> DualSimState:
        rng = rng or np.random.default_rng()
        base = super().reset(n, rng=rng, goal=goal, grip=grip, obj=obj, spread=spread)
        # second object: sample deterministically from the same rng stream
        obj2 = rng.uniform(*spread, size=(n, 2)).astype(np.float32)
        for _ in range(12):
            bad = (np.linalg.norm(obj2 - base.grip, axis=1) < 0.20) | (
                np.linalg.norm(obj2 - base.obj, axis=1) < 0.20
            )
            if not bad.any():
                break
            obj2[bad] = rng.uniform(*spread, size=(int(bad.sum()), 2)).astype(np.float32)
        goals2 = np.tile(np.asarray(self.spec.second_goal, dtype=np.float32)[None, :], (n, 1))
        return DualSimState(
            grip=base.grip.astype(np.float32),
            obj=base.obj.astype(np.float32),
            goal=base.goal.astype(np.float32),
            gripped=base.gripped.copy(),
            shape_ids=base.shape_ids.copy(),
            rgb=base.rgb.copy(),
            size=base.size.copy(),
            obj2=obj2.astype(np.float32),
            goal2=goals2.astype(np.float32),
            gripped2=np.zeros(n, dtype=bool),
            shape_ids2=np.full(n, _SHAPE_IDS[self.spec.second_shape], dtype=np.int64),
            rgb2=np.tile(np.asarray(PALETTE[self.spec.second_color], dtype=np.float32)[None, :], (n, 1)),
            size2=np.full(n, float(self.spec.second_size), dtype=np.float32),
            phase=np.zeros(n, dtype=np.int64),
            released=np.zeros(n, dtype=bool),
        )

    # -- helpers ----------------------------------------------------------------------
    def _active_view(self, state: DualSimState) -> Tuple[SimState, np.ndarray]:
        """A stock single-object state for the object the robot may currently move."""
        first = int(self.spec.first_object)
        phase = np.asarray(state.phase).reshape(-1)
        active = np.where(phase == 0, first, 1 - first)
        is_first = active == 0
        view = SimState(
            grip=state.grip,
            obj=np.where(is_first[:, None], state.obj, state.obj2),
            goal=np.where(is_first[:, None], state.goal, state.goal2),
            gripped=np.where(is_first, state.gripped, state.gripped2),
            shape_ids=np.where(is_first, state.shape_ids, state.shape_ids2),
            rgb=np.where(is_first[:, None], state.rgb, state.rgb2),
            size=np.where(is_first, state.size, state.size2),
        )
        return view, active

    # -- dynamics ---------------------------------------------------------------------
    def step(self, state: DualSimState, actions: np.ndarray) -> DualSimState:
        view, active = self._active_view(state)
        out = super().step(view, actions)
        new = state.copy()
        is_first = active == 0
        new.grip = out.grip
        new.obj = np.where(is_first[:, None], out.obj, state.obj)
        new.obj2 = np.where(is_first[:, None], state.obj2, out.obj)
        new.gripped = np.where(is_first, out.gripped, state.gripped)
        new.gripped2 = np.where(is_first, state.gripped2, out.gripped)
        done = np.linalg.norm(out.obj - view.goal, axis=1) < self.success_tol
        advance = (np.asarray(state.phase).reshape(-1) == 0) & done
        new.phase = np.where(advance, 1, state.phase)
        new.released = np.where(advance, True, state.released)
        new.gripped = np.where(advance, False, new.gripped)
        new.gripped2 = np.where(advance, False, new.gripped2)
        return new

    def expert_action(self, state: DualSimState) -> np.ndarray:
        view, _active = self._active_view(state)
        return super().expert_action(view)

    def success(self, state: DualSimState) -> np.ndarray:
        d1 = np.linalg.norm(state.obj - state.goal, axis=1) < self.success_tol
        d2 = np.linalg.norm(state.obj2 - state.goal2, axis=1) < self.success_tol
        return d1 & d2 & (np.asarray(state.phase).reshape(-1) == 1) & state.released


def make_tabletop_sim(spec: TaskSpec, **kwargs: Any) -> TabletopSim:
    """Factory installed into ``tasks.py``/``evaluator.py`` for the benchmark run."""
    if getattr(spec, "family", "") == "sequence":
        return DualObjectTabletopSim(spec, **kwargs)  # type: ignore[arg-type]
    return _BASE_TABLETOP(spec, **kwargs)


# ======================================================================================
# Suite definition
# ======================================================================================
@dataclass
class ConflictFamily:
    """One conflict axis, its tasks, and the thing it is meant to expose."""

    name: str
    conflict_axis: str
    description: str
    tasks: List[SemanticTaskSpec] = field(default_factory=list)
    heldout: bool = False

    def to_dict(self) -> Dict[str, object]:
        return {
            "name": self.name,
            "conflict_axis": self.conflict_axis,
            "description": self.description,
            "heldout": bool(self.heldout),
            "tasks": [t.to_dict() for t in self.tasks],
        }


@dataclass
class BenchmarkSuite:
    """A named collection of families, stream tasks, heldout tasks and calibration tasks."""

    name: str
    families: List[ConflictFamily]
    tasks: List[SemanticTaskSpec]
    calibration_tasks: List[SemanticTaskSpec] = field(default_factory=list)
    heldout_tasks: List[SemanticTaskSpec] = field(default_factory=list)
    description: str = ""
    version: str = "0.2"
    seeds: Tuple[int, ...] = (0, 1, 2)

    # -- views -------------------------------------------------------------------------
    @property
    def task_names(self) -> List[str]:
        return [t.name for t in self.tasks]

    @property
    def slot_count(self) -> int:
        slots = [t.slot for t in self.tasks + self.heldout_tasks + self.calibration_tasks]
        return (max(slots) + 1) if slots else 0

    def family_of(self, task_name: str) -> Optional[ConflictFamily]:
        for family in self.families:
            if any(t.name == task_name for t in family.tasks):
                return family
        return None

    def subset(self, families: Optional[Sequence[str]] = None, tasks_per_family: Optional[int] = None) -> "BenchmarkSuite":
        """A deterministic, smaller suite (used by the quick benchmark)."""
        chosen = [f for f in self.families if families is None or f.name in set(families)]
        if not chosen:
            raise ValueError(f"no families left after filtering by {families!r}")
        new_families: List[ConflictFamily] = []
        for family in chosen:
            tasks = list(family.tasks)
            if tasks_per_family is not None:
                tasks = tasks[: int(tasks_per_family)]
            new_families.append(
                ConflictFamily(family.name, family.conflict_axis, family.description,
                               tasks, heldout=family.heldout)
            )
        stream_tasks = [t for f in new_families if not f.heldout for t in f.tasks]
        heldout = [t for f in new_families if f.heldout for t in f.tasks]
        if not heldout:  # keep the heldout family even when filtering by name
            for family in self.families:
                if family.heldout:
                    new_families.append(
                        ConflictFamily(family.name, family.conflict_axis, family.description,
                                       list(family.tasks), heldout=True)
                    )
                    heldout = list(family.tasks)
                    break
        calibration = list(self.calibration_tasks)
        suite = BenchmarkSuite(
            name=self.name, families=new_families, tasks=stream_tasks,
            calibration_tasks=calibration, heldout_tasks=heldout,
            description=self.description, version=self.version, seeds=self.seeds,
        )
        _assign_slots(suite)
        return suite

    def summary(self) -> Dict[str, object]:
        return {
            "name": self.name,
            "version": self.version,
            "description": self.description,
            "n_families": len(self.families),
            "n_tasks": len(self.tasks),
            "n_heldout": len(self.heldout_tasks),
            "n_calibration": len(self.calibration_tasks),
            "slot_count": self.slot_count,
            "seeds": list(self.seeds),
            "families": [
                {
                    "name": f.name,
                    "conflict_axis": f.conflict_axis,
                    "heldout": f.heldout,
                    "tasks": [t.name for t in f.tasks],
                    "instructions": [t.instruction for t in f.tasks],
                }
                for f in self.families
            ],
            "tasks": [t.name for t in self.tasks],
            "heldout_tasks": [t.name for t in self.heldout_tasks],
        }

    def to_dict(self) -> Dict[str, object]:
        return {
            "name": self.name,
            "version": self.version,
            "description": self.description,
            "seeds": list(self.seeds),
            "families": [f.to_dict() for f in self.families],
            "calibration": [t.to_dict() for t in self.calibration_tasks],
        }


def _assign_slots(suite: BenchmarkSuite) -> None:
    """Deterministic instruction-slot assignment: stream, then calibration, then heldout."""
    slot = 0
    for task in suite.tasks:
        task.slot = slot
        slot += 1
    for task in suite.calibration_tasks:
        task.slot = slot
        slot += 1
    for task in suite.heldout_tasks:
        task.slot = slot
        slot += 1


# --------------------------------------------------------------------------------------
# Task builders
# --------------------------------------------------------------------------------------
def _task(name: str, instruction: str, family: str, axis: str, **kwargs: Any) -> SemanticTaskSpec:
    kwargs.setdefault("description", instruction)
    kwargs.setdefault("slot", 0)  # re-assigned deterministically by _assign_slots
    return SemanticTaskSpec(name=name, family=family, instruction=instruction, conflict_axis=axis, **kwargs)


def classic_tasks() -> ConflictFamily:
    """The v0.1 regime: appearance moves together with the required skill."""
    axis = (
        "appearance-only conflict: colour/shape/size and the grasp-vs-push skill co-vary, "
        "so a pixel-only policy can separate the tasks. This is the v0.1 weakness."
    )
    tasks = [
        _task(
            "appearance_grasp_red_cube",
            "Pick up the red cube and place it in the top-right bin.",
            "appearance", axis,
            mode="grasp", shape="cube", color="red", size=0.070, goal=(0.80, 0.20),
            scene_seed=101,
        ),
        _task(
            "appearance_push_green_cylinder",
            "Push the heavy green cylinder into the right-hand bin.",
            "appearance", axis,
            mode="push", shape="cylinder", color="green", size=0.085, goal=(0.85, 0.50),
            scene_seed=102,
        ),
        _task(
            "appearance_grasp_blue_ball",
            "Pick up the blue ball and place it in the bottom-left bin.",
            "appearance", axis,
            mode="grasp", shape="sphere", color="blue", size=0.062, goal=(0.20, 0.80),
            scene_seed=103,
        ),
    ]
    return ConflictFamily(
        name="appearance",
        conflict_axis=axis,
        description="v0.1-style tasks: visually distinguishable, skill changes with appearance.",
        tasks=tasks,
    )


def goal_tasks() -> ConflictFamily:
    """Identical scene, different instructed receptacle -> only the instruction disambiguates."""
    axis = (
        "semantic goal conflict: identical objects, colours, sizes, initial state and rendering; "
        "the instruction alone selects which of two visually identical receptacles counts as success."
    )
    tasks = [
        _task(
            "goal_red_cube_sink",
            "Put the red cube in the sink.",
            "goal", axis,
            mode="grasp", shape="cube", color="red", size=0.070,
            goal=(RECEPTACLES[0][1], RECEPTACLES[0][2]),
            receptacles=RECEPTACLES, target_receptacle="sink", scene_seed=201,
        ),
        _task(
            "goal_red_cube_table",
            "Put the red cube on the table.",
            "goal", axis,
            mode="grasp", shape="cube", color="red", size=0.070,
            goal=(RECEPTACLES[1][1], RECEPTACLES[1][2]),
            receptacles=RECEPTACLES, target_receptacle="table", scene_seed=201,
        ),
    ]
    return ConflictFamily(
        name="goal",
        conflict_axis=axis,
        description="Pixel-identical scenes; the instruction determines the goal bin (the semantic conflict).",
        tasks=tasks,
    )


def sequence_tasks() -> ConflictFamily:
    """Same final arrangement, different order of the two objects."""
    axis = (
        "sequence conflict: identical scene, identical final arrangement, identical success "
        "locations; the instruction alone specifies which object must be moved first."
    )
    common = dict(
        mode="grasp", shape="cube", color="red", size=0.070,
        goal=(RECEPTACLES[0][1], RECEPTACLES[0][2]),
        second_shape="sphere", second_color="blue", second_size=0.062,
        second_goal=(RECEPTACLES[1][1], RECEPTACLES[1][2]),
        receptacles=RECEPTACLES, scene_seed=301,
    )
    tasks = [
        _task(
            "sequence_cube_then_ball",
            "First put the red cube in the left bin, then put the blue ball in the right bin.",
            "sequence", axis, first_object=0, **common,
        ),
        _task(
            "sequence_ball_then_cube",
            "First put the blue ball in the right bin, then put the red cube in the left bin.",
            "sequence", axis, first_object=1, **common,
        ),
    ]
    return ConflictFamily(
        name="sequence",
        conflict_axis=axis,
        description="Two-object ordering: same final state, different required order.",
        tasks=tasks,
    )


def distractor_tasks() -> ConflictFamily:
    """Salient task-irrelevant objects; the target and success criterion are unchanged."""
    axis = (
        "distractor conflict: extra visually salient but task-irrelevant objects are rendered on "
        "the table; the instruction and the success criterion do not change, so success requires "
        "grounding the named object instead of salient pixels."
    )
    base = dict(mode="grasp", shape="cube", color="red", size=0.070, goal=(0.80, 0.20))
    tasks = [
        _task(
            "distractor_clean",
            "Place the red cube in the top-right bin.",
            "distractor", axis, scene_seed=401, **base,
        ),
        _task(
            "distractor_clutter",
            "Ignore the clutter and place the red cube in the top-right bin.",
            "distractor", axis, scene_seed=401,
            distractors=(
                Distractor("sphere", "blue", (0.42, 0.32), 0.060),
                Distractor("cube", "green", (0.55, 0.62), 0.070),
                Distractor("cylinder", "orange", (0.30, 0.70), 0.075),
            ),
            **base,
        ),
        _task(
            "distractor_aliased",
            "Place the red cube, not the red ball, in the top-right bin.",
            "distractor", axis, scene_seed=401,
            distractors=(
                # same colour as the target: only the shape disambiguates it
                Distractor("sphere", "red", (0.50, 0.42), 0.068),
                Distractor("sphere", "yellow", (0.34, 0.30), 0.060),
            ),
            **base,
        ),
    ]
    return ConflictFamily(
        name="distractor",
        conflict_axis=axis,
        description="Clutter and colour aliasing; target unchanged.",
        tasks=tasks,
    )


def heldout_tasks() -> ConflictFamily:
    """Compositional combinations that never occur in the training stream."""
    axis = (
        "heldout transfer: compositional combinations (unseen colour x skill x receptacle) that "
        "are never trained on; evaluated only after the stream to measure forward transfer."
    )
    tasks = [
        _task(
            "heldout_push_blue_ball",
            "Push the blue ball into the top-left bin.",
            "heldout", axis,
            mode="push", shape="sphere", color="blue", size=0.062, goal=(0.20, 0.20),
            heldout_of="appearance", scene_seed=501,
        ),
        _task(
            "heldout_grasp_purple_cylinder",
            "Pick up the purple cylinder and place it in the bottom-right bin.",
            "heldout", axis,
            mode="grasp", shape="cylinder", color="purple", size=0.078, goal=(0.80, 0.80),
            heldout_of="appearance", scene_seed=502,
        ),
        _task(
            "heldout_goal_orange_sphere",
            "Put the orange sphere in the sink.",
            "heldout", axis,
            mode="grasp", shape="sphere", color="orange", size=0.060,
            goal=(RECEPTACLES[0][1], RECEPTACLES[0][2]),
            receptacles=RECEPTACLES, target_receptacle="sink", heldout_of="goal",
            scene_seed=503,
        ),
    ]
    return ConflictFamily(
        name="heldout",
        conflict_axis=axis,
        description="Compositional transfer tasks; never part of the training stream.",
        tasks=tasks,
        heldout=True,
    )


def _calibration_tasks() -> List[SemanticTaskSpec]:
    """Small, easy tasks used to sanity-check the simulator/judge before a run."""
    return [
        _task(
            "calibration_grasp_red_cube",
            "Pick up the red cube and place it in the top-right bin.",
            "calibration", "sanity: the scripted expert must solve these tasks.",
            mode="grasp", shape="cube", color="red", size=0.070, goal=(0.80, 0.20),
            scene_seed=901,
        ),
        _task(
            "calibration_push_green_cylinder",
            "Push the heavy green cylinder into the right-hand bin.",
            "calibration", "sanity: the scripted expert must solve these tasks.",
            mode="push", shape="cylinder", color="green", size=0.085, goal=(0.85, 0.50),
            scene_seed=902,
        ),
    ]


def build_suite(
    name: str = SUITE_NAME,
    families: Optional[Sequence[str]] = None,
    tasks_per_family: Optional[int] = None,
) -> BenchmarkSuite:
    """Build the full semantic-conflict suite (or a deterministic subset of it)."""
    if name != SUITE_NAME:
        raise KeyError(f"unknown suite {name!r}; only {SUITE_NAME!r} is built in")
    full_families = [
        classic_tasks(),
        goal_tasks(),
        sequence_tasks(),
        distractor_tasks(),
        heldout_tasks(),
    ]
    suite = BenchmarkSuite(
        name=SUITE_NAME,
        families=full_families,
        tasks=[],
        calibration_tasks=_calibration_tasks(),
        heldout_tasks=[],
        description=(
            "Semantic-conflict continual-VLA benchmark on the NumPy tabletop simulator: five "
            "conflict families (appearance, goal, sequence, distractor, heldout) with natural-"
            "language instructions, deterministic scene seeds and closed-loop success."
        ),
        version="0.2",
        seeds=(0, 1, 2),
    )
    suite.tasks = [t for f in full_families if not f.heldout for t in f.tasks]
    suite.heldout_tasks = [t for f in full_families if f.heldout for t in f.tasks]
    if families is not None or tasks_per_family is not None:
        suite = suite.subset(families=families, tasks_per_family=tasks_per_family)
    else:
        _assign_slots(suite)
    return suite


# --------------------------------------------------------------------------------------
# YAML (de)serialisation
# --------------------------------------------------------------------------------------
def save_suite(suite: BenchmarkSuite, path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        yaml.safe_dump(suite.to_dict(), sort_keys=False, width=110), encoding="utf-8"
    )
    return path


def load_suite(path: str | Path) -> BenchmarkSuite:
    """Load a declarative suite spec from YAML.

    Instruction slots are re-derived deterministically from the YAML order (stream
    tasks, then calibration, then heldout), so a suite loaded from disk and the
    built-in suite expose the same slot mapping.
    """
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    if "families" not in raw:
        raise KeyError(f"{path} is not a suite spec: missing 'families'")
    families: List[ConflictFamily] = []
    for family_raw in raw["families"]:
        tasks = [SemanticTaskSpec.from_dict(t) for t in family_raw.get("tasks", [])]
        families.append(
            ConflictFamily(
                name=str(family_raw["name"]),
                conflict_axis=str(family_raw.get("conflict_axis", "")),
                description=str(family_raw.get("description", "")),
                tasks=tasks,
                heldout=bool(family_raw.get("heldout", False)),
            )
        )
    calibration = [SemanticTaskSpec.from_dict(t) for t in raw.get("calibration", [])]
    if not calibration:
        calibration = _calibration_tasks()
    suite = BenchmarkSuite(
        name=str(raw.get("name", SUITE_NAME)),
        families=families,
        tasks=[t for f in families if not f.heldout for t in f.tasks],
        calibration_tasks=calibration,
        heldout_tasks=[t for f in families if f.heldout for t in f.tasks],
        description=str(raw.get("description", "")),
        version=str(raw.get("version", "0.2")),
        seeds=tuple(int(s) for s in raw.get("seeds", (0, 1, 2))),
    )
    _assign_slots(suite)
    return suite


# ======================================================================================
# Integration context: reuse run_stream/Evaluator without editing them
# ======================================================================================
class EpisodeRecorder:
    """Collects per-episode rollout outcomes from ``Evaluator.evaluate_task`` calls.

    ``run_stream`` evaluates task ``s`` after each stream stage ``t`` in the order
    ``(t=0, s=0), (t=1, s=0,1), ...``.  Recording the ``RolloutResult``'s
    ``success_per_episode`` lets the benchmark report Wilson/bootstrap CIs and
    paired method comparisons from the *actual* evaluation episodes instead of
    point estimates.
    """

    def __init__(self) -> None:
        self.records: List[Dict[str, Any]] = []

    def reset(self) -> None:
        self.records.clear()

    def add(self, task: str, episodes: np.ndarray, success: float) -> None:
        self.records.append(
            {"task": str(task), "episodes": np.asarray(episodes, dtype=np.float64).reshape(-1),
             "success": float(success)}
        )

    def __len__(self) -> int:
        return len(self.records)


_ACTIVE_RECORDER: Optional[EpisodeRecorder] = None


@contextlib.contextmanager
def semantic_benchmark_mode(record: bool = True):
    """Install the semantic sim/renderer for the duration of a benchmark run.

    Patches only module-level *names* used by the stock code paths --
    ``fable.data.sim.render_state`` (used by ``TabletopSim.rollout``),
    ``fable.data.tasks.render_state`` / ``TabletopSim`` (dataset generation) and
    ``fable.continual.evaluator.TabletopSim`` (evaluation) -- plus a recording
    wrapper around ``TabletopSim.rollout``.  All names are restored on exit, also
    on error.  Existing files are not modified.

    Yields
    ------
    EpisodeRecorder
        ``.records`` holds one dict per evaluation rollout; call ``.reset()``
        between methods.
    """
    global _ACTIVE_RECORDER
    if _ACTIVE_RECORDER is not None:
        raise RuntimeError("semantic_benchmark_mode is already active (not re-entrant)")
    import fable.continual.evaluator as evaluator_mod
    import fable.data.sim as sim_mod
    import fable.data.tasks as tasks_mod

    recorder = EpisodeRecorder()
    saved = {
        "sim_render": sim_mod.render_state,
        "tasks_render": tasks_mod.render_state,
        "tasks_sim": tasks_mod.TabletopSim,
        "eval_sim": evaluator_mod.TabletopSim,
        "rollout": sim_mod.TabletopSim.rollout,
    }

    original_rollout = saved["rollout"]

    def recording_rollout(self, policy, n_episodes, rng=None, image_size=64, replan_every=1, max_steps=None):
        result = original_rollout(
            self, policy, n_episodes, rng=rng, image_size=image_size,
            replan_every=replan_every, max_steps=max_steps,
        )
        recorder.add(self.spec.name, result.success_per_episode, result.success)
        return result

    try:
        sim_mod.render_state = render_observation
        tasks_mod.render_state = render_observation
        tasks_mod.TabletopSim = make_tabletop_sim
        evaluator_mod.TabletopSim = make_tabletop_sim
        sim_mod.TabletopSim.rollout = recording_rollout
        _ACTIVE_RECORDER = recorder
        yield recorder
    finally:
        _ACTIVE_RECORDER = None
        sim_mod.render_state = saved["sim_render"]
        tasks_mod.render_state = saved["tasks_render"]
        tasks_mod.TabletopSim = saved["tasks_sim"]
        evaluator_mod.TabletopSim = saved["eval_sim"]
        sim_mod.TabletopSim.rollout = saved["rollout"]


# ======================================================================================
# Calibration
# ======================================================================================
def calibrate_suite(
    suite: BenchmarkSuite,
    n_episodes: int = 16,
    seed: int = 0,
) -> Dict[str, Dict[str, float]]:
    """Check the scripted expert solves every suite task (a judge sanity check).

    Runs inside :func:`semantic_benchmark_mode` (so the sequence/renderer
    mechanics are active) but does not call ``rollout`` -- it steps the expert
    directly, which is fast and render-free.  A task the expert cannot solve means
    the family is mis-specified, not that a method is bad.
    """
    report: Dict[str, Dict[str, float]] = {}
    all_tasks = list(suite.calibration_tasks) + list(suite.tasks) + list(suite.heldout_tasks)
    with semantic_benchmark_mode(record=False):
        for i, spec in enumerate(all_tasks):
            sim = make_tabletop_sim(spec)
            rate = sim.expert_success_rate(int(n_episodes), np.random.default_rng(seed + 7919 * i))
            report[spec.name] = {"expert_success": float(rate), "family": spec.family}
    return report
