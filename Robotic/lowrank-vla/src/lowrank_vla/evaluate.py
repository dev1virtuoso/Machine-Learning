"""Batched closed-loop evaluation in the kinematic simulator."""

from __future__ import annotations

import numpy as np
import torch

from .config import SimCfg
from .data import stack_observations
from .sim.embodiments import SerialArm
from .sim.expert import ExpertConfig, TaskSpaceExpert
from .sim.scene import Observation, TabletopEnv

__all__ = ["evaluate_policy", "evaluate_expert", "success_metrics"]


def sim_to_expert_cfg(sim: SimCfg) -> ExpertConfig:
    return ExpertConfig(kp=sim.kp, kw=sim.kw, dq_max=sim.dq_max)


def _aggregate(dists: np.ndarray, grips: np.ndarray, tol: float) -> dict[str, float]:
    reach = dists < tol
    success = reach & (grips > 0.5)
    return {
        "success": float(success.mean()),
        "reach": float(reach.mean()),
        "dist_mean": float(dists.mean()),
        "dist_median": float(np.median(dists)),
        "dist_p90": float(np.percentile(dists, 90)),
        "grip_rate": float((grips > 0.5).mean()),
        "n": int(len(dists)),
    }


@torch.no_grad()
def evaluate_policy(
    policy: torch.nn.Module,
    arm: SerialArm,
    goals: np.ndarray,
    sim: SimCfg,
    n_episodes: int = 60,
    seed: int = 0,
    device: torch.device | str = "cpu",
    tol: float = 0.02,
    goal_indices: np.ndarray | None = None,
) -> dict[str, float]:
    """Roll the policy out on ``n_episodes`` held-out goals, in lockstep.

    Stepping all environments together turns 40 sequential forward passes into
    40 batched ones, which is what makes CPU-only evaluation affordable.
    """
    device = torch.device(device)
    policy.eval()
    envs = [
        TabletopEnv(
            arm,
            goals,
            sim_to_expert_cfg(sim),
            horizon=sim.horizon,
            seed=seed + i,
            init_jitter=sim.init_jitter,
            noise=sim.noise,
        )
        for i in range(n_episodes)
    ]
    obs: list[Observation] = []
    for i, env in enumerate(envs):
        gi = None if goal_indices is None else int(goal_indices[i % len(goal_indices)])
        obs.append(env.reset(gi))

    last = [{"dist": np.inf, "gripper": 0.0} for _ in envs]
    for _ in range(sim.horizon):
        batch = stack_observations(obs)
        batch = {k: v.to(device) for k, v in batch.items()}
        out = policy(**batch)
        acts = out["a"].detach().cpu().numpy()
        grips = torch.sigmoid(out["g"]).detach().cpu().numpy()
        new_obs = []
        for i, env in enumerate(envs):
            o, info = env.step(acts[i], float(grips[i]))
            new_obs.append(o)
            last[i] = info
        obs = new_obs

    dists = np.array([d["dist"] for d in last], dtype=np.float64)
    grips = np.array([d["gripper"] for d in last], dtype=np.float64)
    return _aggregate(dists, grips, tol)


def evaluate_expert(
    arm: SerialArm,
    goals: np.ndarray,
    sim: SimCfg,
    n_episodes: int = 60,
    seed: int = 0,
    tol: float = 0.02,
) -> dict[str, float]:
    """Oracle success rate: an upper bound on any policy for this setup."""
    cfg = sim_to_expert_cfg(sim)
    expert = TaskSpaceExpert(arm, cfg)
    dists, grips = [], []
    for i in range(n_episodes):
        idx = i % len(goals)
        q0 = arm.clip(arm.home + np.random.default_rng(seed + i).normal(0, sim.init_jitter, arm.n_joints))
        traj = expert.rollout(q0, goals[idx], sim.horizon)
        dists.append(float(np.linalg.norm(traj["ee"][-1] - goals[idx])))
        grips.append(float(traj["gripper"][-1]))
    return _aggregate(np.array(dists), np.array(grips), tol)


def success_metrics(dists: np.ndarray, grips: np.ndarray, tol: float = 0.02) -> dict[str, float]:
    return _aggregate(np.asarray(dists), np.asarray(grips), tol)
