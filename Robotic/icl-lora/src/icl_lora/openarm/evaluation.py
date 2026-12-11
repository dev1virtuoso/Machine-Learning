"""Evaluation harness for closed-loop tracking on the OpenArm arm.

The target behaviour is the *oracle task law's closed-loop path*, not the
reference trajectory itself.  Two different control laws can both track a
smooth reference well (velocity feed-forward does most of the work) while
producing visibly different approach behaviour during transients.  The metric
that separates them is the path deviation from the oracle rollout started from
the same state -- the same construction used in the planar reference experiment.

Comparisons are paired: every policy is evaluated on exactly the same
(reference, initial-state) pairs, with the same controller and control period.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .controller import ControllerConfig, JointPDController, VelocityIntegrator
from .env import OpenArmSim, TrackingConfig, TrackingResult, run_tracking
from .kinematics import ee_position
from .reference import Reference, sample_min_jerk_reference
from .spec import ArmSpec
from .tasks import ControlTask, wrap_angle


@dataclass(frozen=True)
class EvalEpisode:
    """A reference plus the initial configuration every policy starts from."""

    reference: Reference
    initial_q: np.ndarray

    def __post_init__(self) -> None:
        object.__setattr__(self, "initial_q", np.asarray(self.initial_q, dtype=float).reshape(-1))


@dataclass(frozen=True)
class EvalConfig:
    """Evaluation protocol shared by every policy.

    The initial offset is what makes the error-feedback gain observable: with a
    zero offset the loop starts on the reference and the task law's gain barely
    affects the trajectory.
    """

    n_episodes: int = 8
    duration: float = 2.0
    control_dt: float = 0.01
    seed: int = 90210
    initial_offset_std: float = 0.10
    initial_offset_max: float = 0.22

    def episodes(self, spec: ArmSpec) -> list[EvalEpisode]:
        rng = np.random.default_rng(self.seed)
        episodes = []
        for _ in range(self.n_episodes):
            reference = sample_min_jerk_reference(
                spec, rng, duration=self.duration, control_dt=self.control_dt
            )
            offset = rng.normal(0.0, self.initial_offset_std, spec.n_joints)
            norm = float(np.linalg.norm(offset))
            if norm > self.initial_offset_max:
                offset *= self.initial_offset_max / norm
            initial_q = spec.clamp_joints(reference.q[0] + offset)
            episodes.append(EvalEpisode(reference=reference, initial_q=initial_q))
        return episodes


def make_policy(head: np.ndarray):
    """Turn a dense head ``W`` into the policy callable the runner expects."""
    weight = np.asarray(head, dtype=float)

    def policy(features: np.ndarray) -> np.ndarray:
        return weight @ np.asarray(features, dtype=float)

    return policy


def oracle_rollouts(
    sim: OpenArmSim,
    task: ControlTask,
    episodes: list[EvalEpisode],
    *,
    tracking: TrackingConfig | None = None,
) -> list[TrackingResult]:
    """Closed-loop rollouts of the task's own law (the behaviour to reproduce)."""
    from .env import oracle_policy_for

    policy = oracle_policy_for(task)
    return [
        run_tracking(
            sim,
            task,
            policy,
            episode.reference,
            config=tracking,
            initial_q=episode.initial_q,
            record=True,
        )
        for episode in episodes
    ]


def path_metrics(policy: TrackingResult, oracle: TrackingResult) -> dict:
    """Deviation of a policy's path from the oracle's path, same initial state."""
    if len(policy) != len(oracle):
        raise ValueError("policy and oracle rollouts must have the same length")
    error_joint = np.linalg.norm(wrap_angle(policy.q - oracle.q), axis=-1)
    error_ee = np.linalg.norm(policy.p_ee - oracle.p_ee, axis=-1)
    # Also report how well each rollout tracked the reference itself.
    ref_joint = np.linalg.norm(wrap_angle(policy.q - policy.q_ref), axis=-1)
    ref_ee = np.linalg.norm(policy.p_ee - policy.p_ref, axis=-1)
    return {
        "path_ade_joint": float(np.mean(error_joint)),
        "path_ade_ee": float(np.mean(error_ee)),
        "path_final_joint": float(error_joint[-1]),
        "path_final_ee": float(error_ee[-1]),
        "path_max_ee": float(np.max(error_ee)),
        "ref_ade_joint": float(np.mean(ref_joint)),
        "ref_ade_ee": float(np.mean(ref_ee)),
    }


def evaluate_head(
    sim: OpenArmSim,
    task: ControlTask,
    head: np.ndarray,
    episodes: list[EvalEpisode],
    oracle_results: list[TrackingResult],
    *,
    tracking: TrackingConfig | None = None,
) -> dict:
    """Evaluate one dense head against the oracle rollouts."""
    policy = make_policy(head)
    rows = []
    for episode, oracle in zip(episodes, oracle_results):
        result = run_tracking(
            sim,
            task,
            policy,
            episode.reference,
            config=tracking,
            initial_q=episode.initial_q,
            record=True,
        )
        rows.append(path_metrics(result, oracle))
    return aggregate(rows, task)


def evaluate_policy(
    sim: OpenArmSim,
    task: ControlTask,
    policy,
    episodes: list[EvalEpisode],
    oracle_results: list[TrackingResult],
    *,
    tracking: TrackingConfig | None = None,
) -> dict:
    rows = []
    for episode, oracle in zip(episodes, oracle_results):
        result = run_tracking(
            sim,
            task,
            policy,
            episode.reference,
            config=tracking,
            initial_q=episode.initial_q,
            record=True,
        )
        rows.append(path_metrics(result, oracle))
    return aggregate(rows, task)


def _mean_std(values) -> tuple[float, float]:
    array = np.asarray(values, dtype=float)
    return float(np.nanmean(array)), float(np.nanstd(array))


def aggregate(rows: list[dict], task: ControlTask) -> dict:
    """Aggregate per-episode path metrics into means and standard deviations."""
    if not rows:
        raise ValueError("no rows to aggregate")
    out: dict = {"task": task.key, "kind": task.kind.value, "n_episodes": len(rows)}
    for key in rows[0]:
        mean, std = _mean_std([row[key] for row in rows])
        out[key] = mean
        out[f"{key}_std"] = std
    # A policy "reproduces the behaviour" when it follows the oracle path
    # closely.  The thresholds are set an order of magnitude below the
    # zero-shot deviation of the hardest held-out tasks (see the experiments).
    out["success_rate"] = float(
        np.mean(
            [
                (row["path_ade_ee"] < 0.012 and row["path_ade_joint"] < 0.12)
                for row in rows
            ]
        )
    )
    return out


def static_gravity_sag(
    sim: OpenArmSim,
    poses: np.ndarray,
    *,
    controller: ControllerConfig | None = None,
    hold_time: float = 1.0,
    gravity_compensation: bool = True,
    control_dt: float | None = None,
) -> dict:
    """Measure the steady-state droop when holding a configuration.

    This is the cleanest way to see the effect of gravity compensation: with a
    perfect feed-forward torque the arm should hold the pose within the
    PD/sensor resolution; without it the sag is ``g(q)/kp`` plus the position
    loop lag (in the parity variant).
    """
    spec = sim.spec
    control_dt = sim.control_dt if control_dt is None else float(control_dt)
    config = controller or ControllerConfig.default(
        spec, gravity_compensation=gravity_compensation, soft_start_time=0.0
    )
    pd = JointPDController(spec, config)
    integrator = VelocityIntegrator(spec, dt=control_dt, limit_margin=0.02)
    n_steps = max(1, int(round(hold_time / control_dt)))
    joint_errors = []
    ee_errors = []
    for pose in np.asarray(poses, dtype=float):
        pose = spec.clamp_joints(pose)
        sim.reset(pose)
        pd.reset()
        integrator.reset(pose)
        for _ in range(n_steps):
            if sim.variant == "effort":
                status = pd.compute(sim.q, sim.qd, pose, np.zeros(spec.n_joints), dt=control_dt)
                sim.apply_torque(status.torque)
            else:
                sim.apply_position(pose)
            sim.advance()
        joint_errors.append(float(np.linalg.norm(sim.q - pose)))
        ee_errors.append(float(np.linalg.norm(sim.ee_position - ee_position(spec, pose))))
    joint_errors = np.array(joint_errors)
    ee_errors = np.array(ee_errors)
    return {
        "n_poses": len(joint_errors),
        "mean_joint_droop": float(joint_errors.mean()),
        "max_joint_droop": float(joint_errors.max()),
        "mean_ee_droop": float(ee_errors.mean()),
        "max_ee_droop": float(ee_errors.max()),
        "joint_droop_std": float(joint_errors.std()),
        "ee_droop_std": float(ee_errors.std()),
        "gravity_compensation": bool(config.gravity_compensation),
    }


def sample_static_poses(spec: ArmSpec, n_poses: int, *, seed: int = 0) -> np.ndarray:
    """Joint configurations spread over the limits, away from singularities."""
    rng = np.random.default_rng(seed)
    lo = spec.lower_limits + 0.15
    hi = spec.upper_limits - 0.15
    return rng.uniform(lo, hi, size=(n_poses, spec.n_joints))


def rank_capacity_analysis(delta: np.ndarray, ranks: list[int]) -> list[dict]:
    """How much of a dense delta a rank-``r`` SVD approximation captures."""
    u, s, vh = np.linalg.svd(np.asarray(delta, dtype=float), full_matrices=False)
    energy = np.cumsum(s**2) / max(1e-30, np.sum(s**2))
    rows = []
    for rank in ranks:
        r = min(rank, len(s))
        approx = (u[:, :r] * s[:r]) @ vh[:r, :]
        rows.append(
            {
                "rank": int(rank),
                "captured_energy": float(energy[r - 1]) if r > 0 else 0.0,
                "relative_error": float(
                    np.linalg.norm(approx - delta) / max(1e-30, np.linalg.norm(delta))
                ),
            }
        )
    return rows


@dataclass
class TaskEvaluation:
    """Convenience container for a task's evaluation results across methods."""

    task: ControlTask
    episodes: list[EvalEpisode]
    results: dict[str, dict] = field(default_factory=dict)

    def add(self, method: str, metrics: dict) -> None:
        self.results[method] = metrics

    def to_rows(self) -> list[dict]:
        rows = []
        for method, metrics in self.results.items():
            row = {"task": self.task.key, "method": method}
            row.update(metrics)
            rows.append(row)
        return rows
