"""Planar 2-link arm, task family, demonstrations, and closed-loop rollouts."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable, Sequence

import numpy as np
import torch

from .utils import set_seed
from .vision import (
    LINK_LENGTHS,
    WORLD,
    CoordEncoder,
    encode_states,
    forward_kinematics,
)

ArrayLike = torch.Tensor | np.ndarray
PolicyFn = Callable[[torch.Tensor], torch.Tensor]


@dataclass(frozen=True)
class ControlTask:
    """A task is a gain matrix applied to the Cartesian error.

    The oracle velocity is ``v = G @ (target - ee) + bias``.  Different gains
    produce visibly different closed-loop behaviours (direct, rotated,
    anisotropic, circulating) while remaining exactly linear in the policy
    features -- which is what makes the ICL/LoRA equivalence testable.
    """

    key: str
    instruction: str
    gain: tuple[tuple[float, float], tuple[float, float]]
    split: str = "meta_train"
    bias: tuple[float, float] = (0.0, 0.0)

    @property
    def gain_tensor(self) -> torch.Tensor:
        return torch.tensor(self.gain, dtype=torch.float32)

    @property
    def bias_tensor(self) -> torch.Tensor:
        return torch.tensor(self.bias, dtype=torch.float32)

    def oracle_action(self, delta: torch.Tensor) -> torch.Tensor:
        """``delta`` has shape ``(..., 2)``; returns ``(..., 2)``."""
        gain = self.gain_tensor.to(delta.device, delta.dtype)
        bias = self.bias_tensor.to(delta.device, delta.dtype)
        return delta @ gain.T + bias


def _rot(degrees: float) -> tuple[tuple[float, float], tuple[float, float]]:
    t = math.radians(degrees)
    c, s = math.cos(t), math.sin(t)
    return ((c, -s), (s, c))


TASKS: tuple[ControlTask, ...] = (
    ControlTask("direct", "reach the target directly", ((1.0, 0.0), (0.0, 1.0))),
    ControlTask("rot_cw", "reach with a clockwise rotation", _rot(-30.0)),
    ControlTask("rot_ccw", "reach with a counter-clockwise rotation", _rot(30.0)),
    ControlTask("slow", "reach slowly and carefully", ((0.55, 0.0), (0.0, 0.55))),
    ControlTask("fast", "reach quickly", ((1.35, 0.0), (0.0, 1.35))),
    ControlTask(
        "rot_cw_strong",
        "reach with a strong clockwise curve",
        _rot(-60.0),
        split="heldout",
    ),
    ControlTask(
        "aniso",
        "reach precisely along the horizontal axis",
        ((1.25, 0.0), (0.0, 0.55)),
        split="heldout",
    ),
    ControlTask(
        "orbit",
        "circle the target while approaching",
        ((0.9, -0.45), (0.45, 0.9)),
        split="heldout",
    ),
)

TASKS_BY_KEY = {t.key: t for t in TASKS}
META_TRAIN_TASKS = tuple(t for t in TASKS if t.split == "meta_train")
HELDOUT_TASKS = tuple(t for t in TASKS if t.split == "heldout")


def get_task(key_or_instruction: str) -> ControlTask:
    """Look up by key, or by exact instruction string (case-insensitive)."""
    if key_or_instruction in TASKS_BY_KEY:
        return TASKS_BY_KEY[key_or_instruction]
    needle = key_or_instruction.strip().lower()
    for task in TASKS:
        if task.instruction.lower() == needle:
            return task
    raise KeyError(f"unknown task or instruction: {key_or_instruction!r}")


def task_distance(a: ControlTask, b: ControlTask) -> float:
    return float((a.gain_tensor - b.gain_tensor).norm())


# ---------------------------------------------------------------------------
# Kinematics
# ---------------------------------------------------------------------------


def jacobian(q: torch.Tensor) -> torch.Tensor:
    """Jacobian of the end-effector position w.r.t. joint angles.

    ``q`` shape ``(..., 2)``; returns ``(..., 2, 2)``.
    """
    q1, q2 = q[..., 0], q[..., 1]
    l1, l2 = LINK_LENGTHS
    s1, c1 = torch.sin(q1), torch.cos(q1)
    s12, c12 = torch.sin(q1 + q2), torch.cos(q1 + q2)
    j11 = -l1 * s1 - l2 * s12
    j12 = -l2 * s12
    j21 = l1 * c1 + l2 * c12
    j22 = l2 * c12
    row1 = torch.stack([j11, j12], dim=-1)
    row2 = torch.stack([j21, j22], dim=-1)
    return torch.stack([row1, row2], dim=-2)


def wrap_angles(q: torch.Tensor) -> torch.Tensor:
    return torch.atan2(torch.sin(q), torch.cos(q))


class ArmSimulator:
    """A lightweight planar arm with damped resolved-rate control."""

    def __init__(
        self,
        *,
        dt: float = 0.08,
        v_max: float = 4.0,
        damping: float = 0.02,
        horizon: int = 80,
        success_radius: float = 0.20,
    ):
        self.dt = dt
        self.v_max = v_max
        self.damping = damping
        self.horizon = horizon
        self.success_radius = success_radius

    def clip_action(self, v: torch.Tensor) -> torch.Tensor:
        norm = v.norm(dim=-1, keepdim=True).clamp_min(1e-9)
        scale = (self.v_max / norm).clamp(max=1.0)
        return v * scale

    def step(self, q: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        v = self.clip_action(v)
        j = jacobian(q)
        eye = torch.eye(2, device=q.device, dtype=q.dtype)
        # Damped least squares: J^T (J J^T + lambda I)^-1 v.
        jjt = j @ j.T + self.damping * eye
        dq = j.T @ torch.linalg.solve(jjt, v.unsqueeze(-1)).squeeze(-1)
        return q + self.dt * dq

    def simulate(
        self,
        q0: torch.Tensor,
        target: torch.Tensor,
        policy: PolicyFn,
        *,
        encoder: CoordEncoder | None = None,
        use_vision: bool = True,
        horizon: int | None = None,
        record: bool = False,
    ) -> dict:
        """Roll out one episode.

        ``policy`` receives the ``(1, 3)`` feature vector and returns a ``(1, 2)``
        velocity.  With ``encoder=None`` or ``use_vision=False`` the true
        relative target is used (an oracle-state ablation).
        """
        horizon = self.horizon if horizon is None else horizon
        q = q0.clone()
        traj = []
        actions = []
        min_distance = float("inf")
        for _ in range(horizon):
            ee = forward_kinematics(q.unsqueeze(0))[0]
            delta = target - ee
            if use_vision and encoder is not None:
                _, _, feat = encode_states(
                    encoder, q.unsqueeze(0), target.unsqueeze(0), device=q.device
                )
            else:
                feat = torch.cat(
                    [torch.ones(1, 1, device=q.device), (delta / WORLD).unsqueeze(0)],
                    dim=-1,
                )
            with torch.no_grad():
                v = policy(feat)[0]
            actions.append(v.detach())
            q = self.step(q, v)
            ee = forward_kinematics(q.unsqueeze(0))[0]
            min_distance = min(min_distance, float((ee - target).norm()))
            if record:
                traj.append(ee.detach())
        ee = forward_kinematics(q.unsqueeze(0))[0]
        dist = float((ee - target).norm())
        return {
            "success": min_distance < self.success_radius,
            "final_distance": dist,
            "min_distance": min_distance,
            "q": q.detach(),
            "trajectory": torch.stack(traj) if record else None,
            "actions": torch.stack(actions) if record else None,
        }

    def step_batch(self, q: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        """Batched damped resolved-rate step.  ``q`` is ``(N, 2)``."""
        v = self.clip_action(v)
        j = jacobian(q)
        eye = torch.eye(2, device=q.device, dtype=q.dtype).expand(j.shape[0], 2, 2)
        jjt = j @ j.transpose(-1, -2) + self.damping * eye
        dq = (j.transpose(-1, -2) @ torch.linalg.solve(jjt, v.unsqueeze(-1))).squeeze(-1)
        return q + self.dt * dq

    def simulate_batch(
        self,
        q0: torch.Tensor,
        target: torch.Tensor,
        policy: PolicyFn,
        *,
        encoder: CoordEncoder | None = None,
        use_vision: bool = True,
        horizon: int | None = None,
    ) -> dict:
        """Vectorised rollouts; much faster than looping over episodes."""
        horizon = self.horizon if horizon is None else horizon
        q = q0.clone()
        target = target.expand_as(q)
        n = q.shape[0]
        min_distance = torch.full((n,), float("inf"), device=q.device)
        for _ in range(horizon):
            ee = forward_kinematics(q)
            if use_vision and encoder is not None:
                _, _, feat = encode_states(encoder, q, target, device=q.device)
            else:
                delta = (target - ee) / WORLD
                feat = torch.cat([torch.ones(n, 1, device=q.device), delta], dim=-1)
            with torch.no_grad():
                v = policy(feat)
            q = self.step_batch(q, v)
            ee = forward_kinematics(q)
            min_distance = torch.minimum(min_distance, (ee - target).norm(dim=-1))
        final_distance = (forward_kinematics(q) - target).norm(dim=-1)
        return {
            "success_rate": float((min_distance < self.success_radius).float().mean()),
            "mean_min_distance": float(min_distance.mean()),
            "mean_final_distance": float(final_distance.mean()),
            "min_distance": min_distance,
            "final_distance": final_distance,
            "q": q,
        }

    def track_batch(
        self,
        q0: torch.Tensor,
        target: torch.Tensor,
        policy: PolicyFn,
        oracle_task: ControlTask,
        *,
        horizon: int | None = None,
        ade_success: float = 0.30,
    ) -> dict:
        """Compare a policy's closed-loop path with the task oracle.

        Both rollouts start from the same state and use true relative-target
        features.  This isolates control-policy quality from perception error.
        ``ADE`` is the mean end-effector displacement error against the oracle
        path, a style-sensitive alternative to binary reach success.
        """
        horizon = self.horizon if horizon is None else horizon
        q_policy = q0.clone()
        q_oracle = q0.clone()
        target = target.expand_as(q0)
        n = q0.shape[0]
        ade = torch.zeros(n, device=q0.device)
        for _ in range(horizon):
            ee_policy = forward_kinematics(q_policy)
            ee_oracle = forward_kinematics(q_oracle)
            ade += (ee_policy - ee_oracle).norm(dim=-1)
            feat_policy = torch.cat(
                [torch.ones(n, 1, device=q0.device), (target - ee_policy) / WORLD], dim=-1
            )
            feat_oracle = torch.cat(
                [torch.ones(n, 1, device=q0.device), (target - ee_oracle) / WORLD], dim=-1
            )
            with torch.no_grad():
                v_policy = policy(feat_policy)
            v_oracle = oracle_task.oracle_action(feat_oracle[:, 1:] * WORLD)
            q_policy = self.step_batch(q_policy, v_policy)
            q_oracle = self.step_batch(q_oracle, v_oracle)
        ade = ade / horizon
        final_distance = (forward_kinematics(q_policy) - target).norm(dim=-1)
        reached = final_distance < self.success_radius
        success = reached & (ade < ade_success)
        return {
            "success_rate": float(success.float().mean()),
            "reach_rate": float(reached.float().mean()),
            "mean_ade": float(ade.mean()),
            "mean_final_distance": float(final_distance.mean()),
            "n_episodes": int(n),
        }

    def evaluate(
        self,
        target: torch.Tensor,
        policy: PolicyFn,
        *,
        encoder: CoordEncoder | None = None,
        use_vision: bool = True,
        n_episodes: int = 24,
        seed: int = 0,
        horizon: int | None = None,
    ) -> dict:
        """Evaluate a policy on random initial configurations (batched)."""
        rng = np.random.default_rng(seed)
        q0 = torch.stack([sample_joint_configuration(rng) for _ in range(n_episodes)])
        target_batch = target.unsqueeze(0).expand(n_episodes, 2)
        out = self.simulate_batch(
            q0,
            target_batch,
            policy,
            encoder=encoder,
            use_vision=use_vision,
            horizon=horizon,
        )
        return {
            "success_rate": out["success_rate"],
            "mean_final_distance": out["mean_final_distance"],
            "mean_min_distance": out["mean_min_distance"],
            "n_episodes": n_episodes,
        }


# ---------------------------------------------------------------------------
# Demonstrations
# ---------------------------------------------------------------------------


def sample_joint_configuration(rng: np.random.Generator) -> torch.Tensor:
    """Sample a non-singular joint configuration.

    Keeping ``|q2|`` away from 0 and pi avoids the fully extended / folded
    singularities, which are not the phenomenon under study.
    """
    q1 = rng.uniform(-math.pi, math.pi)
    q2 = rng.uniform(0.45, 2.55) * (1.0 if rng.random() < 0.5 else -1.0)
    return torch.tensor([q1, q2], dtype=torch.float32)


def sample_state(rng: np.random.Generator) -> tuple[torch.Tensor, torch.Tensor]:
    """Sample a random joint configuration and a reachable target."""
    q = sample_joint_configuration(rng).numpy()
    radius = rng.uniform(0.6, 1.7)
    angle = rng.uniform(-math.pi, math.pi)
    target = np.array([radius * math.cos(angle), radius * math.sin(angle)])
    return torch.tensor(q, dtype=torch.float32), torch.tensor(target, dtype=torch.float32)


def state_features(q: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """True-state policy features ``[1, dx/WORLD, dy/WORLD]``."""
    ee = forward_kinematics(q)
    delta = (target - ee) / WORLD
    ones = torch.ones(delta.shape[0], 1, device=delta.device, dtype=delta.dtype)
    return torch.cat([ones, delta], dim=-1)


def collect_pair_demos(
    task: ControlTask,
    n_pairs: int,
    *,
    encoder: CoordEncoder | None,
    seed: int = 0,
    use_vision: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """I.I.D. demonstration pairs ``(h, a)`` for the linear sandbox.

    Returns ``(features, actions, q, target)``.  Features come from the frozen
    vision encoder, so the regression sees the same noisy state estimate at
    adaptation and at evaluation time.
    """
    rng = np.random.default_rng(seed)
    qs, targets = [], []
    for _ in range(n_pairs):
        q, target = sample_state(rng)
        qs.append(q)
        targets.append(target)
    q = torch.stack(qs)
    target = torch.stack(targets)
    ee = forward_kinematics(q)
    delta = target - ee
    actions = task.oracle_action(delta)
    if use_vision and encoder is not None:
        _, _, features = encode_states(encoder, q, target)
    else:
        features = state_features(q, target)
    return features, actions, q, target


def collect_trajectory_demos(
    task: ControlTask,
    n_trajectories: int,
    *,
    encoder: CoordEncoder | None,
    sim: ArmSimulator,
    seed: int = 0,
    use_vision: bool = True,
    pairs_per_demo: int | None = None,
    action_noise: float = 0.0,
) -> tuple[torch.Tensor, torch.Tensor, list[dict]]:
    """Oracle rollouts; each trajectory contributes ``horizon`` pairs.

    Trajectory data is temporally correlated, which is the realistic robot
    case.  The linear sandbox uses i.i.d. pairs; the arm experiment uses these
    trajectories and shows that a handful still suffices.
    """
    rng = np.random.default_rng(seed)
    noise_gen = torch.Generator().manual_seed(seed + 77)
    feats, acts, trajs = [], [], []
    for _ in range(n_trajectories):
        q0, target = sample_state(rng)
        q = q0.clone()
        ep_feats, ep_acts, positions = [], [], []
        for _ in range(sim.horizon):
            ee = forward_kinematics(q.unsqueeze(0))[0]
            delta = target - ee
            v = task.oracle_action(delta)
            if use_vision and encoder is not None:
                _, _, feat = encode_states(encoder, q.unsqueeze(0), target.unsqueeze(0))
            else:
                feat = state_features(q.unsqueeze(0), target.unsqueeze(0))
            ep_feats.append(feat[0])
            ep_acts.append(v)
            positions.append(ee)
            q = sim.step(q, v)
        ep_feats_t = torch.stack(ep_feats)
        ep_acts_t = torch.stack(ep_acts)
        if pairs_per_demo is not None and pairs_per_demo < ep_feats_t.shape[0]:
            idx = torch.linspace(0, ep_feats_t.shape[0] - 1, pairs_per_demo).long()
            ep_feats_t = ep_feats_t[idx]
            ep_acts_t = ep_acts_t[idx]
        if action_noise > 0:
            ep_acts_t = ep_acts_t + action_noise * torch.randn(
                ep_acts_t.shape, generator=noise_gen
            )
        feats.append(ep_feats_t)
        acts.append(ep_acts_t)
        trajs.append({"q0": q0, "target": target, "positions": torch.stack(positions)})
    return torch.cat(feats), torch.cat(acts), trajs
