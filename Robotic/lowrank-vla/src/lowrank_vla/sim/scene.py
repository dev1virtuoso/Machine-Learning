"""Tabletop task, goal pools, environment and episode generation.

Task
----
A goal point lives on the table plane ``z = 0.10``.  Two objects are rendered:
the *target* (at the goal) and a *distractor* (elsewhere), differing in colour
and shape.  The instruction names the target by attributes, so the policy has to
ground language in the image.

The expert drives the end-effector to the goal with a rate-limited task-space
controller.  Success is a final end-effector distance below ``2 cm``; the
gripper channel must additionally be closed.

Why this is the right testbed for the theory
--------------------------------------------
The only thing that changes between the source and target embodiment is the
*embodiment operator* ``J^+(q)``: the task, the canonical action semantics
(a 6-D end-effector twist) and the language are shared.  Any adaptation cost is
therefore attributable to the action-space geometry, which is exactly the object
the low-rank projection ``P`` is designed to absorb.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .embodiments import DOWN_ROTATION, SerialArm
from .expert import ExpertConfig, TaskSpaceExpert
from .language import VOCAB, make_instruction
from .render import Camera, render_scene

__all__ = [
    "WORKSPACE",
    "PROPRIO_DIM",
    "Goal",
    "Observation",
    "TabletopEnv",
    "build_goal_pool",
    "generate_episodes",
    "proprio_vector",
]

#: Sampling box for goals and distractor objects (metres).
WORKSPACE = {
    "x": (0.26, 0.62),
    "y": (-0.22, 0.22),
    "z": 0.10,
    "min_sep": 0.10,
}

#: 7 joint sin/cos + 7 joint mask + ee position + ee z + ee x
PROPRIO_DIM = 7 * 2 + 7 + 3 + 3 + 3

_SHAPES = ("cube", "cylinder")
_COLORS = ("red", "blue")


def proprio_vector(arm: SerialArm, q: np.ndarray) -> np.ndarray:
    """Embodiment-aware proprioception, zero-padded to 7 joints."""
    n = arm.n_joints
    j = np.zeros(7, dtype=np.float64)
    j[:n] = np.asarray(q, dtype=np.float64)
    mask = np.zeros(7, dtype=np.float64)
    mask[:n] = 1.0
    p, R = arm.fk(q)
    return np.concatenate(
        [
            np.sin(j),
            np.cos(j),
            mask,
            p,
            R[:, 2],
            R[:, 0],
        ]
    ).astype(np.float32)


@dataclass
class Goal:
    """A reachable goal plus the scene that realises it."""

    xyz: np.ndarray
    target_color: str
    target_shape: str
    distractor_xy: np.ndarray
    distractor_color: str
    distractor_shape: str
    instruction: str
    tokens: np.ndarray
    token_mask: np.ndarray


@dataclass
class Observation:
    """A single timestep.  Privileged fields are excluded from the model input."""

    image: np.ndarray          # (H, W, 3) uint8
    proprio: np.ndarray        # (PROPRIO_DIM,) float32
    tokens: np.ndarray         # (T,) int64
    token_mask: np.ndarray     # (T,) bool
    q: np.ndarray              # privileged
    ee: np.ndarray             # privileged
    target_xyz: np.ndarray     # privileged

    def model_inputs(self) -> dict[str, np.ndarray]:
        return {
            "image": self.image,
            "proprio": self.proprio,
            "tokens": self.tokens,
            "token_mask": self.token_mask,
        }


def _sample_xy(rng: np.random.Generator) -> np.ndarray:
    return np.array(
        [
            rng.uniform(*WORKSPACE["x"]),
            rng.uniform(*WORKSPACE["y"]),
        ],
        dtype=np.float64,
    )


def build_goal_pool(
    arm: SerialArm,
    n_goals: int = 240,
    seed: int = 0,
    expert_cfg: ExpertConfig | None = None,
    cache_dir: str | Path | None = "data",
    horizon: int = 40,
    max_tries: int = 20000,
) -> np.ndarray:
    """Sample goals that the expert can reach, with on-disk caching.

    A candidate is accepted when a full expert rollout from the home pose ends
    within ``5 mm`` of it.  This removes kinematically infeasible goals, so
    measured failures are attributable to the learned policy rather than to an
    impossible task.  The acceptance rate is low (the fixed tool-down
    orientation is restrictive), hence the cache.
    """
    cache_path = None
    if cache_dir is not None:
        cache_dir = Path(cache_dir)
        cache_dir.mkdir(parents=True, exist_ok=True)
        cache_path = cache_dir / f"goals_{arm.name}_n{n_goals}_seed{seed}.npz"
        if cache_path.exists():
            data = np.load(cache_path)
            if int(data["n"]) >= n_goals:
                return data["goals"][:n_goals]

    cfg = expert_cfg or ExpertConfig()
    expert = TaskSpaceExpert(arm, cfg)
    rng = np.random.default_rng(seed)

    # Grid + jitter proposals: each spatial cell is probed once, so the sampler
    # neither wastes rollouts on duplicates nor collapses onto a corner.
    xs = np.arange(WORKSPACE["x"][0], WORKSPACE["x"][1] + 1e-9, 0.03)
    ys = np.arange(WORKSPACE["y"][0], WORKSPACE["y"][1] + 1e-9, 0.03)
    candidates = [
        (float(x + rng.uniform(-0.008, 0.008)), float(y + rng.uniform(-0.008, 0.008)))
        for x in xs
        for y in ys
    ]
    rng.shuffle(candidates)
    goals: list[np.ndarray] = []
    for (x, y) in candidates:
        if len(goals) >= n_goals:
            break
        xyz = np.array([x, y, WORKSPACE["z"]], dtype=np.float64)
        if not (WORKSPACE["x"][0] <= x <= WORKSPACE["x"][1]):
            continue
        if not (WORKSPACE["y"][0] <= y <= WORKSPACE["y"][1]):
            continue
        if any(np.linalg.norm(xyz - g) < 0.024 for g in goals):
            continue
        traj = expert.rollout(arm.home.copy(), xyz, horizon)
        if float(np.linalg.norm(traj["ee"][-1] - xyz)) < 0.005:
            goals.append(xyz)
    tries = len(candidates)
    if len(goals) < n_goals:
        # Fall back to random proposals if the grid is too coarse.
        while len(goals) < n_goals and tries < max_tries:
            tries += 1
            p = _sample_xy(rng)
            xyz = np.array([p[0], p[1], WORKSPACE["z"]])
            if any(np.linalg.norm(xyz - g) < 0.024 for g in goals):
                continue
            traj = expert.rollout(arm.home.copy(), xyz, horizon)
            if float(np.linalg.norm(traj["ee"][-1] - xyz)) < 0.005:
                goals.append(xyz)
    if len(goals) < n_goals:
        raise RuntimeError(
            f"only found {len(goals)}/{n_goals} feasible goals for {arm.name} "
            f"after {tries} proposals; widen WORKSPACE or lower the threshold"
        )
    out = np.stack(goals)
    if cache_path is not None:
        np.savez(cache_path, goals=out, n=len(out), seed=seed, arm=arm.name)
    return out


def _sample_scene(goal_xyz: np.ndarray, rng: np.random.Generator) -> Goal:
    gxy = goal_xyz[:2]
    for _ in range(200):
        dxy = _sample_xy(rng)
        if np.linalg.norm(dxy - gxy) >= WORKSPACE["min_sep"]:
            break
    color = _COLORS[int(rng.integers(len(_COLORS)))]
    shape = _SHAPES[int(rng.integers(len(_SHAPES)))]
    other_colors = [c for c in _COLORS if c != color]
    d_color = other_colors[int(rng.integers(len(other_colors)))]
    d_shape = _SHAPES[int(rng.integers(len(_SHAPES)))]
    text = make_instruction(color, shape, rng)
    tokens, mask = VOCAB.encode(text)
    return Goal(
        xyz=np.asarray(goal_xyz, dtype=np.float64),
        target_color=color,
        target_shape=shape,
        distractor_xy=dxy,
        distractor_color=d_color,
        distractor_shape=d_shape,
        instruction=text,
        tokens=tokens,
        token_mask=mask,
    )


class TabletopEnv:
    """A minimal episodic environment around one embodiment."""

    def __init__(
        self,
        arm: SerialArm,
        goals: np.ndarray,
        expert_cfg: ExpertConfig | None = None,
        horizon: int = 40,
        seed: int = 0,
        cam: Camera | None = None,
        init_jitter: float = 0.20,
        noise: float = 0.0,
    ) -> None:
        self.arm = arm
        self.goals = np.asarray(goals, dtype=np.float64)
        self.cfg = expert_cfg or ExpertConfig()
        self.expert = TaskSpaceExpert(arm, self.cfg)
        self.horizon = int(horizon)
        self.cam = cam or Camera()
        self.rng = np.random.default_rng(seed)
        self.init_jitter = float(init_jitter)
        self.noise = float(noise)
        self.q = arm.home.copy()
        self.goal: Goal | None = None
        self.t = 0
        self.done = False

    # ------------------------------------------------------------------ reset
    def reset(self, goal_index: int | None = None) -> Observation:
        idx = int(self.rng.integers(len(self.goals))) if goal_index is None else int(goal_index)
        self.goal = _sample_scene(self.goals[idx], self.rng)
        self.q = self.arm.clip(self.arm.home + self.rng.normal(0.0, self.init_jitter, self.arm.n_joints))
        self.t = 0
        self.done = False
        return self._obs()

    def _obs(self) -> Observation:
        assert self.goal is not None
        img = render_scene(
            self.arm,
            self.q,
            self.goal.xyz[:2],
            self.goal.target_color,
            self.goal.target_shape,
            self.goal.distractor_xy,
            self.goal.distractor_color,
            self.goal.distractor_shape,
            cam=self.cam,
            rng=self.rng,
        )
        if self.noise > 0:
            img = np.clip(
                img.astype(np.float32) + self.rng.normal(0, self.noise, img.shape), 0, 255
            ).astype(np.uint8)
        p, _ = self.arm.fk(self.q)
        return Observation(
            image=img,
            proprio=proprio_vector(self.arm, self.q),
            tokens=self.goal.tokens,
            token_mask=self.goal.token_mask,
            q=self.q.copy(),
            ee=p,
            target_xyz=self.goal.xyz.copy(),
        )

    # ------------------------------------------------------------------- step
    def step(self, dq: np.ndarray, gripper: float) -> tuple[Observation, dict]:
        dq = np.asarray(dq, dtype=np.float64).reshape(self.arm.n_joints)
        dq = np.clip(dq, -self.cfg.dq_max, self.cfg.dq_max)
        self.q = self.arm.clip(self.q + dq)
        self.t += 1
        p, _ = self.arm.fk(self.q)
        dist = float(np.linalg.norm(p - self.goal.xyz))  # type: ignore[union-attr]
        success = dist < 0.02 and float(gripper) > 0.5
        info = {
            "dist": dist,
            "success": success,
            "gripper": float(gripper),
            "ee": p,
            "q": self.q.copy(),
            "t": self.t,
            "done": self.t >= self.horizon,
        }
        if self.t >= self.horizon:
            self.done = True
        return self._obs(), info

    def expert_action(self) -> tuple[np.ndarray, float, np.ndarray]:
        assert self.goal is not None
        return self.expert.command(self.q, self.goal.xyz, DOWN_ROTATION)


# ---------------------------------------------------------------- datasets
def generate_episodes(
    arm: SerialArm,
    goals: np.ndarray,
    n_episodes: int,
    horizon: int = 40,
    seed: int = 0,
    expert_cfg: ExpertConfig | None = None,
    init_jitter: float = 0.20,
    noise: float = 0.0,
    stop_on_convergence: bool = True,
    min_steps: int = 8,
    hold_steps: int = 3,
    converge_tol: float = 0.005,
) -> dict[str, np.ndarray]:
    """Roll the expert out and record ``(observation, action)`` tuples.

    With ``stop_on_convergence`` the episode is truncated shortly after the
    expert reaches the goal.  This matters: an un-truncated 40-step rollout is
    ~66% near-zero actions after convergence, and a behaviour-cloning policy
    then minimises the loss by predicting zero and never moving.
    """
    cfg = expert_cfg or ExpertConfig()
    env = TabletopEnv(arm, goals, cfg, horizon=horizon, seed=seed, init_jitter=init_jitter, noise=noise)
    rows: dict[str, list] = {
        k: []
        for k in (
            "image",
            "proprio",
            "tokens",
            "token_mask",
            "dq",
            "gripper",
            "z",
            "episode",
            "step",
            "target",
            "ee",
        )
    }
    lengths = []
    for ep in range(n_episodes):
        obs = env.reset()
        hold = 0
        for t in range(horizon):
            dq, grip, z = env.expert_action()
            rows["image"].append(obs.image)
            rows["proprio"].append(obs.proprio)
            rows["tokens"].append(obs.tokens)
            rows["token_mask"].append(obs.token_mask)
            rows["dq"].append(dq.astype(np.float32))
            rows["gripper"].append(np.float32(grip))
            rows["z"].append(z.astype(np.float32))
            rows["episode"].append(np.int32(ep))
            rows["step"].append(np.int16(t))
            rows["target"].append(obs.target_xyz.astype(np.float32))
            rows["ee"].append(obs.ee.astype(np.float32))
            obs, info = env.step(dq, grip)
            if stop_on_convergence and (t + 1) >= min_steps and info["dist"] < converge_tol:
                hold += 1
                if hold >= hold_steps:
                    break
            else:
                hold = 0
        lengths.append(t + 1)
    out = {
        "image": np.stack(rows["image"]),
        "proprio": np.stack(rows["proprio"]),
        "tokens": np.stack(rows["tokens"]),
        "token_mask": np.stack(rows["token_mask"]),
        "dq": np.stack(rows["dq"]),
        "gripper": np.asarray(rows["gripper"], dtype=np.float32),
        "z": np.stack(rows["z"]),
        "episode": np.asarray(rows["episode"], dtype=np.int32),
        "step": np.asarray(rows["step"], dtype=np.int16),
        "target": np.stack(rows["target"]),
        "ee": np.stack(rows["ee"]),
        "lengths": np.asarray(lengths, dtype=np.int32),
        "meta": np.array(
            json.dumps(
                {
                    "arm": arm.name,
                    "n_episodes": n_episodes,
                    "horizon": horizon,
                    "seed": seed,
                    "init_jitter": init_jitter,
                    "noise": noise,
                    "dq_max": cfg.dq_max,
                    "stop_on_convergence": stop_on_convergence,
                }
            )
        ),
    }
    return out


def save_episodes(path: str | Path, data: dict[str, np.ndarray]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **data)


def load_episodes(path: str | Path) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as f:
        return {k: f[k] for k in f.files}
