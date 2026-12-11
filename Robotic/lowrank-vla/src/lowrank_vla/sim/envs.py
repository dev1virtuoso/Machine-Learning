"""Unified environment construction and episode recording.

The same behaviour-cloning data format is produced for the analytic arms and for
the OpenArm MuJoCo twin.  Only the environment constructor and the observation
renderer change; the learning code, the theory and the analysis are untouched.
"""

from __future__ import annotations

import json
from typing import Any

import numpy as np

from ..config import OpenArmCfg, SimCfg
from .expert import ExpertConfig
from .render import Camera
from .scene import TabletopEnv

__all__ = [
    "make_env",
    "generate_episodes",
    "expert_config_from_sim",
    "env_metadata",
]


def expert_config_from_sim(sim: SimCfg) -> ExpertConfig:
    return ExpertConfig(
        kp=sim.kp,
        kw=sim.kw,
        dq_max=sim.dq_max,
        grip_dist=sim.grip_dist,
    )


def make_env(
    arm: Any,
    goals: np.ndarray,
    sim: SimCfg | None = None,
    *,
    expert_cfg: ExpertConfig | None = None,
    horizon: int = 60,
    seed: int = 0,
    init_jitter: float = 0.20,
    noise: float = 0.0,
    image_size: int | None = None,
    use_target_pose: bool = False,
    domain_randomization: bool = False,
):
    """Create the environment that matches the embodiment backend."""
    sim = sim or SimCfg()
    cfg = expert_cfg or expert_config_from_sim(sim)
    if getattr(arm, "kind", "serial") == "mujoco":
        from .openarm.scene import OpenArmCellEnv  # noqa: PLC0415

        return OpenArmCellEnv(
            arm,
            goals,
            expert_cfg=cfg,
            horizon=horizon,
            seed=seed,
            init_jitter=init_jitter,
            image_size=image_size,
            success_tol=sim.success_tol,
            target_pose=use_target_pose,
            domain_randomization=domain_randomization,
        )
    cam = Camera(size=int(image_size or 64))
    return TabletopEnv(
        arm,
        goals,
        cfg,
        horizon=horizon,
        seed=seed,
        cam=cam,
        init_jitter=init_jitter,
        noise=noise,
    )


def generate_episodes(
    arm: Any,
    goals: np.ndarray,
    n_episodes: int,
    horizon: int = 60,
    seed: int = 0,
    sim: SimCfg | None = None,
    expert_cfg: ExpertConfig | None = None,
    init_jitter: float = 0.20,
    noise: float = 0.0,
    image_size: int | None = None,
    use_target_pose: bool = False,
    domain_randomization: bool = False,
    stop_on_convergence: bool = True,
    min_steps: int = 8,
    hold_steps: int = 3,
    converge_tol: float = 0.005,
) -> dict[str, np.ndarray]:
    """Roll the task-space expert out and record ``(observation, action)`` tuples.

    The episode is truncated shortly after convergence so that a behaviour
    cloning policy is not dominated by the near-static tail of a reaching
    trajectory (which otherwise collapses the policy to ``a = 0``).
    """
    sim = sim or SimCfg()
    env = make_env(
        arm,
        goals,
        sim,
        expert_cfg=expert_cfg,
        horizon=horizon,
        seed=seed,
        init_jitter=init_jitter,
        noise=noise,
        image_size=image_size,
        use_target_pose=use_target_pose,
        domain_randomization=domain_randomization,
    )
    rows: dict[str, list] = {
        k: []
        for k in (
            "image", "proprio", "tokens", "token_mask", "dq", "gripper", "z",
            "episode", "step", "target", "ee",
        )
    }
    lengths: list[int] = []
    collisions = 0.0
    saturations = 0.0
    backend = "unknown"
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
            collisions = max(collisions, float(info.get("collision", 0.0)))
            saturations = max(saturations, float(info.get("actuator_saturation", 0.0)))
            backend = str(info.get("render_backend", backend))
            if stop_on_convergence and (t + 1) >= min_steps and info["dist"] < converge_tol:
                hold += 1
                if hold >= hold_steps:
                    break
            else:
                hold = 0
        lengths.append(t + 1)

    meta = {
        "arm": arm.name,
        "kind": getattr(arm, "kind", "serial"),
        "n_episodes": n_episodes,
        "horizon": horizon,
        "seed": seed,
        "init_jitter": init_jitter,
        "noise": noise,
        "dq_max": expert_cfg.dq_max if expert_cfg else sim.dq_max,
        "stop_on_convergence": stop_on_convergence,
        "image_size": int(rows["image"][0].shape[0]) if rows["image"] else 0,
        "use_target_pose": bool(use_target_pose),
        "collision_rate": float(collisions),
        "max_actuator_saturation": float(saturations),
        "render_backend": backend,
    }
    if getattr(arm, "kind", "") == "mujoco":
        meta.update(env.metadata())
    return {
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
        "meta": np.array(json.dumps(meta)),
    }


def env_metadata(arm: Any, **kwargs: Any) -> dict:
    """Metadata dict for a run, without instantiating the environment."""
    if getattr(arm, "kind", "") == "mujoco":
        cfg: OpenArmCfg = arm.cfg
        return {
            "env": "openarm_cell",
            "arm": arm.name,
            "arm_side": cfg.arm_side,
            "control_mode": cfg.control_mode,
            "control_dt": cfg.control_dt,
            "camera": cfg.camera,
            "image_size": cfg.image_size,
            **kwargs,
        }
    return {"env": "tabletop", "arm": arm.name, **kwargs}
