"""A tiny, fully vectorised 2-D tabletop contact simulator.

The simulator exists so that "task success" is a closed-loop number rather than a
regression error: a policy is rolled out for a fixed number of steps, the object is
moved by grasping or by contact pushing, and an episode succeeds when the object
rests inside the goal bin (and is still held, for ``grasp`` tasks).

Everything is batched over episodes, so evaluating all five tasks costs a handful
of small matrix multiplications.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass
from typing import Callable, Optional, Tuple

import numpy as np

from .render import render_state
from .spec import TaskSpec

__all__ = ["TabletopSim", "SimState", "RolloutResult"]


def _unit(v: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    n = np.linalg.norm(v, axis=-1, keepdims=True)
    return v / np.maximum(n, eps)


@dataclass
class SimState:
    """Batched simulator state."""

    grip: np.ndarray        # (B, 2)
    obj: np.ndarray         # (B, 2)
    goal: np.ndarray        # (B, 2)
    gripped: np.ndarray     # (B,) bool
    shape_ids: np.ndarray   # (B,) int64
    rgb: np.ndarray         # (B, 3) float32
    size: np.ndarray        # (B,) float32

    def copy(self) -> "SimState":
        return SimState(
            grip=self.grip.copy(),
            obj=self.obj.copy(),
            goal=self.goal.copy(),
            gripped=self.gripped.copy(),
            shape_ids=self.shape_ids.copy(),
            rgb=self.rgb.copy(),
            size=self.size.copy(),
        )

    def __len__(self) -> int:
        return int(self.grip.shape[0])

    def take(self, idx: np.ndarray) -> "SimState":
        return SimState(
            self.grip[idx],
            self.obj[idx],
            self.goal[idx],
            self.gripped[idx],
            self.shape_ids[idx],
            self.rgb[idx],
            self.size[idx],
        )

    def merge(self, other: "SimState", mask: np.ndarray) -> "SimState":
        """Return a state where rows with ``mask`` are taken from ``other``."""
        m = mask[:, None]
        out = self.copy()
        out.grip = np.where(m, other.grip, self.grip)
        out.obj = np.where(m, other.obj, self.obj)
        out.goal = np.where(m, other.goal, self.goal)
        out.gripped = np.where(mask, other.gripped, self.gripped)
        out.shape_ids = np.where(mask, other.shape_ids, self.shape_ids)
        out.rgb = np.where(m, other.rgb, self.rgb)
        out.size = np.where(mask, other.size, self.size)
        return out


@dataclass
class RolloutResult:
    success: float
    success_per_episode: np.ndarray
    final_distance: np.ndarray
    grip_fraction: float
    steps: int


class TabletopSim:
    """Vectorised tabletop dynamics + scripted expert."""

    def __init__(
        self,
        spec: TaskSpec,
        step_scale: float = 0.10,
        grip_radius: float = 0.07,
        push_radius: float = 0.055,
        push_gain: float = 1.0,
        success_tol: float = 0.08,
        max_steps: int = 24,
        grip_close_distance: float = 0.075,
    ) -> None:
        self.spec = spec
        self.step_scale = float(step_scale)
        self.grip_radius = float(grip_radius)
        self.push_radius = float(push_radius)
        self.push_gain = float(push_gain)
        self.success_tol = float(success_tol)
        self.max_steps = int(max_steps)
        self.grip_close_distance = float(grip_close_distance)

    # -- construction -------------------------------------------------------------------
    def reset(
        self,
        n: int,
        rng: Optional[np.random.Generator] = None,
        goal: Optional[np.ndarray] = None,
        grip: Optional[np.ndarray] = None,
        obj: Optional[np.ndarray] = None,
        spread: Tuple[float, float] = (0.25, 0.75),
    ) -> SimState:
        rng = rng or np.random.default_rng()
        shape_ids, rgb, size = self.spec.appearance_for(rng, n)
        goals = self.spec.goal_for(rng, n) if goal is None else np.asarray(goal, dtype=np.float32)
        grip_xy = (
            rng.uniform(*spread, size=(n, 2)).astype(np.float32)
            if grip is None
            else np.asarray(grip, dtype=np.float32).reshape(n, 2)
        )
        obj_xy = (
            rng.uniform(*spread, size=(n, 2)).astype(np.float32)
            if obj is None
            else np.asarray(obj, dtype=np.float32).reshape(n, 2)
        )
        # guarantee a non-trivial initial separation
        for _ in range(8):
            far = np.linalg.norm(obj_xy - grip_xy, axis=1) < 0.16
            if not far.any():
                break
            obj_xy[far] = rng.uniform(*spread, size=(int(far.sum()), 2)).astype(np.float32)
        if self.spec.mode == "push":
            # A push starts with the gripper already behind the object: the skill that
            # must be learned is the direction of the push, not the rendezvous.
            direction = _unit(obj_xy - goals)  # points from the goal to the object
            grip_xy = obj_xy + 0.18 * direction + rng.normal(0.0, 0.02, size=(n, 2)).astype(np.float32)
            grip_xy = np.clip(grip_xy, 0.03, 0.97)
        return SimState(
            grip=grip_xy.astype(np.float32),
            obj=obj_xy.astype(np.float32),
            goal=goals.astype(np.float32),
            gripped=np.zeros(n, dtype=bool),
            shape_ids=shape_ids,
            rgb=rgb,
            size=size,
        )

    # -- dynamics -----------------------------------------------------------------------
    def step(self, state: SimState, actions: np.ndarray) -> SimState:
        """Advance one control step.  ``actions`` is ``(B, 3)``: ``dx, dy, grip``."""
        a = np.asarray(actions, dtype=np.float32).reshape(-1, 3)
        a = np.clip(a, -1.0, 1.0)
        out = state.copy()
        grip = np.clip(state.grip + a[:, :2] * self.step_scale, 0.02, 0.98)
        close = a[:, 2] > 0.0

        dist = np.linalg.norm(grip - state.obj, axis=1)
        can_grip = dist < self.grip_radius
        grip_new = close & (state.gripped | can_grip)
        # released when the gripper opens
        grip_new = np.where(close, grip_new, False)

        # heavy objects slip out of the gripper: only ``grasp`` tasks can carry
        carried = grip_new & (self.spec.mode == "grasp")
        contact = (dist < self.push_radius) & ~grip_new & (self.spec.mode == "push")
        obj = np.where(
            carried[:, None],
            grip,
            np.where(contact[:, None], state.obj + self.push_gain * a[:, :2] * self.step_scale, state.obj),
        )
        out.grip = grip
        out.obj = np.clip(obj, 0.03, 0.97).astype(np.float32)
        out.gripped = grip_new
        return out

    # -- expert -------------------------------------------------------------------------
    def expert_action(self, state: SimState) -> np.ndarray:
        """Scripted expert action ``(B, 3)`` for the current state."""
        B = len(state)
        if self.spec.mode == "grasp":
            dist_to_obj = np.linalg.norm(state.obj - state.grip, axis=1)
            want_grip = state.gripped | (dist_to_obj < self.grip_close_distance)
            target = np.where(state.gripped[:, None], state.goal, state.obj)
        else:
            direction = _unit(state.goal - state.obj)
            along = np.sum((state.grip - state.obj) * direction, axis=1)  # > 0: goal side
            behind = state.obj - 0.10 * direction
            contact_target = state.obj + 0.045 * direction
            in_position = along < 0.0
            target = np.where(in_position[:, None], contact_target, behind)
            want_grip = np.zeros(B, dtype=bool)
            arrived = np.linalg.norm(state.obj - state.goal, axis=1) < 0.045
            target = np.where(arrived[:, None], state.grip, target)
        delta = np.clip((target - state.grip) * 4.0, -1.0, 1.0)
        grip_cmd = np.where(want_grip, 1.0, -1.0)
        return np.concatenate([delta.astype(np.float32), grip_cmd[:, None].astype(np.float32)], axis=1)

    def expert_chunk(self, state: SimState, horizon: int) -> np.ndarray:
        """Expert action chunk ``(horizon, B, 3)`` from ``state`` (state is not mutated)."""
        st = state.copy()
        chunks = np.zeros((horizon, len(state), 3), dtype=np.float32)
        for t in range(horizon):
            a = self.expert_action(st)
            chunks[t] = a
            st = self.step(st, a)
        return chunks

    # -- evaluation ---------------------------------------------------------------------
    def success(self, state: SimState) -> np.ndarray:
        dist = np.linalg.norm(state.obj - state.goal, axis=1)
        ok = dist < self.success_tol
        if self.spec.requires_grip:
            ok = ok & state.gripped
        return ok

    def rollout(
        self,
        policy: Callable[[np.ndarray, int], np.ndarray],
        n_episodes: int,
        rng: Optional[np.random.Generator] = None,
        image_size: int = 64,
        replan_every: int = 1,
        max_steps: Optional[int] = None,
    ) -> RolloutResult:
        """Closed-loop evaluation of ``policy(images, slot) -> (B, horizon, 3)``."""
        n_steps = max_steps or self.max_steps
        state = self.reset(n_episodes, rng)
        grip_actions = 0.0
        horizon = 1
        for t in range(n_steps):
            images = render_state(state, self.spec, size=image_size)
            actions = policy(images, self.spec.slot)
            actions = np.asarray(actions, dtype=np.float32)
            horizon = actions.shape[1]
            a = actions[:, 0]
            grip_actions += float((a[:, 2] > 0).mean())
            state = self.step(state, a)
        success = self.success(state)
        return RolloutResult(
            success=float(success.mean()),
            success_per_episode=success,
            final_distance=np.linalg.norm(state.obj - state.goal, axis=1),
            grip_fraction=grip_actions / max(n_steps, 1),
            steps=n_steps,
        )

    def expert_success_rate(self, n_episodes: int = 32, rng: Optional[np.random.Generator] = None) -> float:
        """Sanity check: the scripted expert must solve the task almost always."""
        rng = rng or np.random.default_rng(0)
        state = self.reset(n_episodes, rng)
        for _ in range(self.max_steps):
            state = self.step(state, self.expert_action(state))
        return float(self.success(state).mean())
