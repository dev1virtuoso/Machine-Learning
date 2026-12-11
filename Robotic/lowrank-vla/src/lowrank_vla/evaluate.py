"""Closed-loop evaluation in the analytic simulator and the OpenArm twin.

Two different evaluation regimes exist and the difference matters:

* analytic arms are cheap, so all episodes are stepped in lockstep and the
  policy is batched across environments;
* the OpenArm twin owns a MuJoCo state, so episodes are stepped sequentially
  through one environment (the policy is still evaluated closed-loop, with the
  same seeds and the same goal set).

The reported metrics are the same in both cases, plus OpenArm-specific
diagnostics (joint-limit hits, collisions, actuator saturation) which explain
*why* a baseline degrades on the real-embodiment twin.
"""

from __future__ import annotations

import numpy as np
import torch

from .config import SimCfg
from .data import stack_observations
from .projection import home_jacobian_pinv, truncated_projection
from .sim.envs import expert_config_from_sim, make_env
from .sim.scene import Observation

__all__ = [
    "evaluate_policy",
    "evaluate_expert",
    "evaluate_projection",
    "success_metrics",
    "sim_to_expert_cfg",
]


def sim_to_expert_cfg(sim: SimCfg):
    return expert_config_from_sim(sim)


def _aggregate(dists: np.ndarray, grips: np.ndarray, tol: float, extra: dict | None = None) -> dict[str, float]:
    reach = dists < tol
    success = reach & (grips > 0.5)
    out = {
        "success": float(success.mean()),
        "reach": float(reach.mean()),
        "dist_mean": float(dists.mean()),
        "dist_median": float(np.median(dists)),
        "dist_p90": float(np.percentile(dists, 90)),
        "grip_rate": float((grips > 0.5).mean()),
        "n": int(len(dists)),
    }
    if extra:
        for k, v in extra.items():
            out[k] = float(np.asarray(v, dtype=np.float64).mean())
    return out


def _policy_obs_batch(obs: list[Observation], device: torch.device):
    batch = stack_observations(obs)
    return {k: v.to(device) for k, v in batch.items()}


def _policy_goal_indices(goal_indices, i, n_goals):
    if goal_indices is None:
        return None
    return int(goal_indices[i % len(goal_indices)])


def _needs_target(policy) -> bool:
    cfg = getattr(policy, "cfg", None)
    return bool(getattr(cfg, "use_target_pose", True))


def _policy_image_size(policy) -> int | None:
    cfg = getattr(policy, "cfg", None)
    return int(getattr(cfg, "image_size", 0)) or None


@torch.no_grad()
def evaluate_policy(
    policy: torch.nn.Module,
    arm,
    goals: np.ndarray,
    sim: SimCfg,
    n_episodes: int = 60,
    seed: int = 0,
    device: torch.device | str = "cpu",
    tol: float = 0.02,
    goal_indices: np.ndarray | None = None,
    image_size: int | None = None,
) -> dict[str, float]:
    """Roll the policy out on held-out goals and aggregate success metrics."""
    device = torch.device(device)
    policy.eval()
    use_target = _needs_target(policy)
    image_size = image_size or _policy_image_size(policy)
    mujoco = getattr(arm, "kind", "serial") == "mujoco"

    if not mujoco:
        envs = [
            make_env(
                arm, goals, sim,
                horizon=sim.horizon, seed=seed + i,
                init_jitter=sim.init_jitter, noise=sim.noise,
                image_size=image_size, use_target_pose=use_target,
            )
            for i in range(n_episodes)
        ]
        obs = []
        for i, env in enumerate(envs):
            obs.append(env.reset(_policy_goal_indices(goal_indices, i, len(goals))))
        last = [{"dist": np.inf, "gripper": 0.0} for _ in envs]
        for _ in range(sim.horizon):
            batch = _policy_obs_batch(obs, device)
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

    # --- MuJoCo sequential rollout ---------------------------------------
    env = make_env(
        arm, goals, sim,
        horizon=sim.horizon, seed=seed,
        init_jitter=sim.init_jitter, noise=sim.noise,
        image_size=image_size, use_target_pose=use_target,
    )
    dists, grips = [], []
    limit_hits, collisions, saturations = [], [], []
    for i in range(n_episodes):
        obs = env.reset(_policy_goal_indices(goal_indices, i, len(goals)))
        info = {"dist": np.inf, "gripper": 0.0}
        for _ in range(sim.horizon):
            batch = stack_observations([obs])
            batch = {k: v.to(device) for k, v in batch.items()}
            out = policy(**batch)
            dq = out["a"].detach().cpu().numpy()[0]
            grip = float(torch.sigmoid(out["g"]).detach().cpu().numpy()[0])
            obs, info = env.step(dq, grip)
        dists.append(float(info["dist"]))
        grips.append(float(info["gripper"]))
        limit_hits.append(float(info.get("limit_hits", 0.0)))
        collisions.append(float(info.get("collision", 0.0)))
        saturations.append(float(info.get("actuator_saturation", 0.0)))
    return _aggregate(
        np.array(dists), np.array(grips), tol,
        extra={
            "limit_hits": np.array(limit_hits),
            "collision_rate": np.array(collisions),
            "actuator_saturation": np.array(saturations),
        },
    )


def evaluate_expert(
    arm,
    goals: np.ndarray,
    sim: SimCfg,
    n_episodes: int = 60,
    seed: int = 0,
    tol: float = 0.02,
) -> dict[str, float]:
    """Oracle success rate: the task-space expert in the *same* physics."""
    cfg = sim_to_expert_cfg(sim)
    if getattr(arm, "kind", "serial") == "mujoco":
        env = make_env(arm, goals, sim, horizon=sim.horizon, seed=seed, init_jitter=sim.init_jitter)
        dists, grips = [], []
        for i in range(n_episodes):
            env.reset(i % len(goals))
            info = {"dist": np.inf, "gripper": 0.0}
            for _ in range(sim.horizon):
                dq, grip, _ = env.expert_action()
                _, info = env.step(dq, grip)
            dists.append(float(info["dist"]))
            grips.append(float(info["gripper"]))
        return _aggregate(np.array(dists), np.array(grips), tol)

    from .sim.expert import TaskSpaceExpert  # noqa: PLC0415

    expert = TaskSpaceExpert(arm, cfg)
    dists, grips = [], []
    for i in range(n_episodes):
        idx = i % len(goals)
        q0 = arm.clip(arm.home + np.random.default_rng(seed + i).normal(0, sim.init_jitter, arm.n_joints))
        traj = expert.rollout(q0, goals[idx], sim.horizon)
        dists.append(float(np.linalg.norm(traj["ee"][-1] - goals[idx])))
        grips.append(float(traj["gripper"][-1]))
    return _aggregate(np.array(dists), np.array(grips), tol)


# ------------------------------------------------------------ analytic baseline
def evaluate_projection(
    arm,
    goals: np.ndarray,
    sim: SimCfg,
    rank: int = 6,
    n_episodes: int = 60,
    seed: int = 0,
    tol: float = 0.02,
    projection: np.ndarray | None = None,
    image_size: int | None = None,
) -> dict[str, float]:
    """Closed-loop success of the *zero-learning* analytic projection.

    ``a = P z`` where ``P`` is the rank-``rank`` truncation of
    ``J^dagger(q_home)`` and ``z`` is the task-space expert's canonical twist
    (state-aware, but no learning).  This is the "the projector is fine"
    positive control of the paper, re-run on the OpenArm Jacobian.
    """
    cfg = sim_to_expert_cfg(sim)
    if projection is None:
        projection = truncated_projection(home_jacobian_pinv(arm), rank)
    P = np.asarray(projection, dtype=np.float64)
    dists, grips = [], []
    limit_hits, collisions, saturations, dq_max = [], [], [], []
    env = make_env(
        arm, goals, sim,
        horizon=sim.horizon, seed=seed, init_jitter=sim.init_jitter,
        image_size=image_size, use_target_pose=False,
    )
    for i in range(n_episodes):
        env.reset(i % len(goals))
        info = {"dist": np.inf, "gripper": 0.0}
        for _ in range(sim.horizon):
            _, grip, z = env.expert_action()
            dq = P @ np.asarray(z, dtype=np.float64)
            dq = np.clip(dq, -cfg.dq_max, cfg.dq_max)
            _, info = env.step(dq, grip)
            dq_max.append(float(np.max(np.abs(dq))) if dq.size else 0.0)
            limit_hits.append(float(info.get("limit_hits", 0.0)))
            collisions.append(float(info.get("collision", 0.0)))
            saturations.append(float(info.get("actuator_saturation", 0.0)))
        dists.append(float(info["dist"]))
        grips.append(float(info["gripper"]))
    metrics = _aggregate(
        np.array(dists), np.array(grips), tol,
        extra={
            "limit_hits": np.array(limit_hits),
            "collision_rate": np.array(collisions),
            "actuator_saturation": np.array(saturations),
            "dq_fraction": np.array(dq_max) / max(cfg.dq_max, 1e-9),
        },
    )
    metrics.update(
        {
            "rank": int(rank),
            "projection_rank": int(np.linalg.matrix_rank(P)),
            "projection_norm": float(np.linalg.norm(P)),
        }
    )
    return metrics


def success_metrics(dists: np.ndarray, grips: np.ndarray, tol: float = 0.02) -> dict[str, float]:
    return _aggregate(np.asarray(dists), np.asarray(grips), tol)
