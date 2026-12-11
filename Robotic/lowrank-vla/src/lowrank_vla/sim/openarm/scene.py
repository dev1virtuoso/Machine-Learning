"""The OpenArm Cell reach task: goal pools, environment and episode recording.

Task
----
Two 4 cm objects sit on the white sheet of the standard OpenArm Cell: a
*``target``* and a *``distractor``*, differing in colour and shape.  The
instruction names the target by attributes.  The active arm (right by default)
must drive the grasp point to the target object; success is a final grasp-point
distance below 2 cm **and** a closed gripper command.

Everything physical comes from the official OpenArm v2 MJCF: the arm is stepped
with MuJoCo (position or torque control), collisions with the table and objects
are resolved by the physics engine, and observations are rendered from the
official Cell camera.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ..expert import ExpertConfig, TaskSpaceExpert
from ..kinematics import rot_error
from ..language import VOCAB, make_instruction
from ..scene import Observation, proprio_vector
from .model import OpenArmModel
from .spec import TASK_GRASP_OFFSET, TASK_OBJECT_HALF_HEIGHT, TASK_SURFACE_Z

__all__ = [
    "TASK_GOAL_Z",
    "TASK_OBJECT_CENTER_Z",
    "OpenArmCellEnv",
    "build_openarm_goal_pool",
    "expert_rollout",
]

TASK_OBJECT_CENTER_Z = TASK_SURFACE_Z + TASK_OBJECT_HALF_HEIGHT
TASK_GOAL_Z = TASK_OBJECT_CENTER_Z + TASK_GRASP_OFFSET

_COLORS = ("red", "blue")
_SHAPES = ("cube", "cylinder")


def _workspace(arm: OpenArmModel) -> tuple[float, float, float, float]:
    x0, x1, y0, y1 = arm.cfg.crop
    # Keep the objects inside the rendered crop with a small margin.
    mx = 0.02 * (x1 - x0)
    my = 0.02 * (y1 - y0)
    return (x0 + mx, x1 - mx, y0 + my, y1 - my)


# ---------------------------------------------------------------- expert check
def expert_rollout(
    arm: OpenArmModel,
    target: np.ndarray,
    cfg: ExpertConfig,
    horizon: int = 60,
    q0: np.ndarray | None = None,
    check_collision: bool = True,
) -> dict[str, np.ndarray | float]:
    """Roll the task-space expert out in the MuJoCo twin and record statistics."""
    arm.reset(q=arm.home if q0 is None else q0, gripper_signal=0.0)
    task_rot = arm.task_rotation
    q = arm.q.copy()
    dists, ees, collided, sat = [], [], 0.0, 0.0
    grip = 0.0
    for _ in range(int(horizon)):
        p, R = arm.fk(q)
        err = np.asarray(target, dtype=np.float64) - p
        dist = float(np.linalg.norm(err))
        z = np.concatenate([cfg.kp * err, cfg.kw * rot_error(task_rot, R)])
        dq = arm.twist_to_joint_velocity(q, z)
        dq = np.clip(dq, -cfg.dq_max, cfg.dq_max)
        q = arm.clip(q + dq)
        grip = 1.0 if dist < cfg.grip_dist else 0.0
        info = arm.step_targets(q, arm.gripper_target(grip))
        q = arm.q.copy()
        p2, _ = arm.fk(q)
        dists.append(float(np.linalg.norm(np.asarray(target) - p2)))
        ees.append(p2)
        collided = max(collided, float(info.get("collision", 0.0)))
        sat = max(sat, float(info.get("actuator_saturation", 0.0)))
    p_final, _ = arm.fk(arm.q)
    return {
        "dist": float(np.linalg.norm(np.asarray(target) - p_final)),
        "dists": np.asarray(dists),
        "ee": np.asarray(ees),
        "collision": collided,
        "saturation": sat,
        "gripper": float(grip),
    }


def build_openarm_goal_pool(
    arm: OpenArmModel,
    n_goals: int = 240,
    seed: int = 0,
    expert_cfg: ExpertConfig | None = None,
    cache_dir: str | Path | None = "data",
    horizon: int = 60,
    max_tries: int = 8000,
) -> np.ndarray:
    """Sample reachable, collision-free grasp points on the Cell sheet."""
    cache_path = None
    name = (
        f"goals_{arm.name}_img{arm.cfg.image_size}_z{int(TASK_GOAL_Z * 1000)}"
        f"_n{n_goals}_seed{seed}.npz"
    )
    if cache_dir is not None:
        cache_dir = Path(cache_dir)
        cache_dir.mkdir(parents=True, exist_ok=True)
        cache_path = cache_dir / name
        if cache_path.exists():
            with np.load(cache_path) as data:
                if int(data["n"]) >= n_goals:
                    return np.asarray(data["goals"])[:n_goals]

    cfg = expert_cfg or ExpertConfig(kp=2.0, kw=1.5, dq_max=0.10)
    rng = np.random.default_rng(seed)
    x0, x1, y0, y1 = _workspace(arm)
    xs = np.arange(x0, x1 + 1e-9, 0.035)
    ys = np.arange(y0, y1 + 1e-9, 0.035)
    candidates = [
        (float(x + rng.uniform(-0.008, 0.008)), float(y + rng.uniform(-0.008, 0.008)))
        for x in xs
        for y in ys
    ]
    rng.shuffle(candidates)
    goals: list[np.ndarray] = []
    tries = 0
    while len(goals) < n_goals and tries < max_tries:
        if tries < len(candidates):
            x, y = candidates[tries]
        else:
            x = float(rng.uniform(x0, x1))
            y = float(rng.uniform(y0, y1))
        tries += 1
        if not (x0 <= x <= x1 and y0 <= y <= y1):
            continue
        goal = np.array([x, y, TASK_GOAL_Z], dtype=np.float64)
        if any(np.linalg.norm(goal - g) < 0.035 for g in goals):
            continue
        res = expert_rollout(arm, goal, cfg, horizon=max(int(horizon), 60))
        if res["dist"] < 0.015 and res["collision"] < 0.5:
            goals.append(goal)
    if len(goals) < n_goals:
        raise RuntimeError(
            f"only found {len(goals)}/{n_goals} feasible OpenArm goals after {tries} "
            f"tries; check openarm.crop / sim gains"
        )
    out = np.stack(goals)
    if cache_path is not None:
        np.savez(cache_path, goals=out, n=len(out), seed=seed, arm=arm.name)
    return out


# ---------------------------------------------------------------------- scene
@dataclass
class _Scene:
    target_xy: np.ndarray
    distractor_xy: np.ndarray
    target_color: str
    target_shape: str
    distractor_color: str
    distractor_shape: str
    instruction: str
    tokens: np.ndarray
    token_mask: np.ndarray


class OpenArmCellEnv:
    """A minimal episodic environment around one OpenArm + its Cell twin."""

    def __init__(
        self,
        arm: OpenArmModel,
        goals: np.ndarray,
        expert_cfg: ExpertConfig | None = None,
        horizon: int = 60,
        seed: int = 0,
        init_jitter: float = 0.20,
        image_size: int | None = None,
        success_tol: float = 0.02,
        target_pose: bool = False,
        domain_randomization: bool = False,
    ) -> None:
        self.arm = arm
        self.goals = np.asarray(goals, dtype=np.float64).reshape(-1, 3)
        self.cfg = expert_cfg or ExpertConfig(kp=2.0, kw=1.5, dq_max=0.10)
        self.horizon = int(horizon)
        self.rng = np.random.default_rng(seed)
        self.init_jitter = float(init_jitter)
        self.image_size = int(arm.cfg.image_size if image_size is None else image_size)
        self.success_tol = float(success_tol)
        self.target_pose = bool(target_pose)
        self.domain_randomization = bool(domain_randomization)
        self._expert = TaskSpaceExpert(arm, self.cfg)
        self.scene: _Scene | None = None
        self.goal = np.zeros(3)
        self.t = 0
        self.done = False
        self._last_render_backend = "uninitialised"

    # ------------------------------------------------------------------ reset
    def reset(self, goal_index: int | None = None) -> Observation:
        idx = int(self.rng.integers(len(self.goals))) if goal_index is None else int(goal_index)
        self.goal = self.goals[idx].copy()
        self.scene = self._sample_scene(self.goal)
        q0 = self.arm.clip(
            self.arm.home
            + self.rng.normal(0.0, self.init_jitter, size=self.arm.n_joints)
        )
        self.arm.reset(q=q0, gripper_signal=0.0)
        self.arm.place_object("target", self.goal[:2], self.scene.target_shape, self.scene.target_color)
        self.arm.place_object(
            "distractor", self.scene.distractor_xy, self.scene.distractor_shape,
            self.scene.distractor_color,
        )
        self.arm.settle()
        self.t = 0
        self.done = False
        return self._obs()

    def _sample_scene(self, goal: np.ndarray) -> _Scene:
        x0, x1, y0, y1 = _workspace(self.arm)
        for _ in range(200):
            xy = np.array(
                [self.rng.uniform(x0, x1), self.rng.uniform(y0, y1)], dtype=np.float64
            )
            if np.linalg.norm(xy - goal[:2]) >= 0.12:
                break
        color = _COLORS[int(self.rng.integers(len(_COLORS)))]
        shape = _SHAPES[int(self.rng.integers(len(_SHAPES)))]
        other_colors = [c for c in _COLORS if c != color]
        d_color = other_colors[int(self.rng.integers(len(other_colors)))]
        d_shape = _SHAPES[int(self.rng.integers(len(_SHAPES)))]
        text = make_instruction(color, shape, self.rng)
        tokens, mask = VOCAB.encode(text)
        return _Scene(
            target_xy=goal[:2].copy(),
            distractor_xy=xy,
            target_color=color,
            target_shape=shape,
            distractor_color=d_color,
            distractor_shape=d_shape,
            instruction=text,
            tokens=tokens,
            token_mask=mask,
        )

    # -------------------------------------------------------------------- obs
    def _obs(self) -> Observation:
        assert self.scene is not None
        rng = self.rng if self.domain_randomization else None
        img = self.arm.render_observation(self.image_size, rng=rng)
        self._last_render_backend = self.arm.render_backend
        if self.arm.render_backend == "numpy":
            # Mild sensor noise keeps the fallback from being unrealistically clean.
            img = np.clip(
                img.astype(np.float32) + self.rng.normal(0.0, 2.0, img.shape), 0, 255
            ).astype(np.uint8)
        q = self.arm.q
        p, _ = self.arm.fk(q)
        return Observation(
            image=img,
            proprio=proprio_vector(self.arm, q),
            tokens=self.scene.tokens,
            token_mask=self.scene.token_mask,
            q=q.copy(),
            ee=p,
            target_xyz=self.goal.copy(),
        )

    # ------------------------------------------------------------------- step
    def step(self, dq: np.ndarray, gripper: float) -> tuple[Observation, dict]:
        dq = np.clip(np.asarray(dq, dtype=np.float64).reshape(self.arm.n_joints),
                     -self.cfg.dq_max, self.cfg.dq_max)
        q_target = self.arm.clip(self.arm.q + dq)
        grip_target = self.arm.gripper_target(float(gripper))
        info = self.arm.step_targets(q_target, grip_target)
        self.t += 1
        p, _ = self.arm.fk(self.arm.q)
        dist = float(np.linalg.norm(p - self.goal))
        success = dist < self.success_tol and float(gripper) > 0.5
        info.update(
            {
                "dist": dist,
                "success": success,
                "gripper": float(gripper),
                "ee": p,
                "q": self.arm.q.copy(),
                "t": self.t,
                "done": self.t >= self.horizon,
                "render_backend": self._last_render_backend,
            }
        )
        if self.t >= self.horizon:
            self.done = True
        return self._obs(), info

    def expert_action(self) -> tuple[np.ndarray, float, np.ndarray]:
        assert self.scene is not None
        q = self.arm.q
        p, R = self.arm.fk(q)
        err = self.goal - p
        z = np.concatenate([self.cfg.kp * err, self.cfg.kw * rot_error(self.arm.task_rotation, R)])
        dq = self.arm.twist_to_joint_velocity(q, z)
        dq = np.clip(dq, -self.cfg.dq_max, self.cfg.dq_max)
        p, _ = self.arm.fk(self.arm.clip(q + dq))
        grip = 1.0 if float(np.linalg.norm(self.goal - p)) < self.cfg.grip_dist else 0.0
        return dq, grip, z

    # ------------------------------------------------------------- properties
    def task_instruction(self) -> str:
        return "" if self.scene is None else self.scene.instruction

    def metadata(self) -> dict:
        return {
            "env": "openarm_cell",
            "arm": self.arm.name,
            "arm_side": self.arm.side,
            "control_mode": self.arm.control_mode,
            "control_dt": self.arm.cfg.control_dt,
            "timestep": self.arm.timestep,
            "substeps": self.arm.substeps,
            "camera": self.arm.cfg.camera,
            "render_backend": self._last_render_backend,
            "image_size": self.image_size,
            "goal_z": TASK_GOAL_Z,
            "success_tol": self.success_tol,
            "horizon": self.horizon,
            "use_target_pose": self.target_pose,
        }


def save_env_meta(path: str | Path, meta: dict) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(meta, indent=2, sort_keys=True), encoding="utf-8")
