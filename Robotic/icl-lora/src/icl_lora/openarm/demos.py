"""Demonstration collection and base-prior fitting for the OpenArm arm.

A demonstration is a short closed-loop rollout of the *oracle* task law in the
simulator, recorded as ``(feature, action)`` pairs.  Two details matter for the
experiments:

* **The feature/action pair is exact by construction.**  The oracle computes the
  action from the very feature vector that is recorded, so the regression
  premise is satisfied.  What the adaptation experiment then measures is the
  rank-``r`` approximation error and the closed-loop consequence, not a label
  mismatch.
* **Demonstrations are not noise-free.**  Real teleoperation has tracking error,
  so we optionally perturb the initial state (to create recovery transients) and
  the applied action (to excite the error-feedback gains).  Without excitation
  the demonstration covariance of the error block is tiny and the gain estimate
  is poorly identified.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Sequence

import numpy as np

from .controller import ControllerConfig, JointPDController, VelocityIntegrator
from .env import OpenArmSim, TrackingConfig, oracle_policy_for
from .reference import Reference, sample_min_jerk_reference
from .spec import ArmSpec
from .tasks import ControlTask


@dataclass
class DemoDataset:
    """A set of demonstration pairs plus provenance."""

    features: np.ndarray
    actions: np.ndarray
    task_key: str
    task_kind: str
    n_episodes: int
    meta: dict = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.features = np.asarray(self.features, dtype=float)
        self.actions = np.asarray(self.actions, dtype=float)
        if self.features.ndim != 2 or self.actions.ndim != 2:
            raise ValueError("features and actions must be 2-D")
        if self.features.shape[0] != self.actions.shape[0]:
            raise ValueError("features and actions must have the same length")

    def __len__(self) -> int:
        return int(self.features.shape[0])

    @property
    def n_features(self) -> int:
        return int(self.features.shape[1])

    @property
    def n_actions(self) -> int:
        return int(self.actions.shape[1])

    def subset(self, n: int | None = None, *, seed: int = 0, stratify: bool = True) -> "DemoDataset":
        """Return a subset with at most ``n`` pairs.

        With ``stratify=True`` the subset is spread evenly over the original
        order (which is time-major within episodes), preserving the mix of
        transients and steady-state samples.
        """
        if n is None or n >= len(self):
            return self
        if n <= 0:
            raise ValueError("n must be positive")
        if stratify:
            index = np.linspace(0, len(self) - 1, int(n)).round().astype(int)
        else:
            rng = np.random.default_rng(seed)
            index = np.sort(rng.choice(len(self), size=int(n), replace=False))
        return DemoDataset(
            features=self.features[index],
            actions=self.actions[index],
            task_key=self.task_key,
            task_kind=self.task_kind,
            n_episodes=self.n_episodes,
            meta={**self.meta, "subset": int(n)},
        )

    def save(self, path: str | Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        import json

        np.savez_compressed(
            path,
            features=self.features,
            actions=self.actions,
            meta=np.array(
                json.dumps(
                    {
                        "task_key": self.task_key,
                        "task_kind": self.task_kind,
                        "n_episodes": self.n_episodes,
                        **self.meta,
                    }
                )
            ),
        )
        return path

    @classmethod
    def load(cls, path: str | Path) -> "DemoDataset":
        import json

        with np.load(Path(path), allow_pickle=False) as archive:
            meta = json.loads(str(archive["meta"].item()))
            return cls(
                features=archive["features"],
                actions=archive["actions"],
                task_key=meta.pop("task_key"),
                task_kind=meta.pop("task_kind"),
                n_episodes=int(meta.pop("n_episodes")),
                meta=meta,
            )


def sample_demo_references(
    spec: ArmSpec,
    task: ControlTask,
    n_episodes: int,
    *,
    seed: int = 0,
    duration: float = 2.0,
    control_dt: float = 0.01,
) -> list[Reference]:
    """References used for demonstration collection (deterministic given seed)."""
    rng = np.random.default_rng(seed)
    return [
        sample_min_jerk_reference(spec, rng, duration=duration, control_dt=control_dt)
        for _ in range(n_episodes)
    ]


def collect_demos(
    sim: OpenArmSim,
    task: ControlTask,
    n_episodes: int,
    *,
    seed: int = 0,
    duration: float = 2.0,
    control_dt: float | None = None,
    action_noise: float = 0.0,
    initial_state_noise: float = 0.02,
    controller: ControllerConfig | None = None,
    gravity_compensation: bool = True,
) -> DemoDataset:
    """Collect ``(feature, action)`` pairs from oracle rollouts.

    Args:
        sim: the MuJoCo environment (effort or position variant).
        task: task whose oracle law is demonstrated.
        n_episodes: number of rollouts.
        seed: reference/noise seed.
        duration: length of each rollout in seconds.
        control_dt: control period; defaults to ``sim.control_dt``.
        action_noise: standard deviation of additive action noise, in action
            units (rad/s for joint tasks, m/s for Cartesian tasks).
        initial_state_noise: standard deviation of the initial joint offset
            (rad), which creates informative recovery transients.
        controller: PD configuration; defaults to the specification's gains.
    """
    control_dt = sim.control_dt if control_dt is None else float(control_dt)
    noise_rng = np.random.default_rng(seed + 7919)
    references = sample_demo_references(
        sim.spec, task, n_episodes, seed=seed, duration=duration, control_dt=control_dt
    )
    controller_config = controller or ControllerConfig.default(sim.spec)
    pd = JointPDController(sim.spec, controller_config)
    integrator = VelocityIntegrator(
        sim.spec,
        dt=control_dt,
        max_velocity_scale=0.75,
        max_accel_scale=0.6,
    )
    features: list[np.ndarray] = []
    actions: list[np.ndarray] = []
    for reference in references:
        reference = reference.resampled(control_dt)
        q0 = reference.q[0]
        if initial_state_noise > 0:
            q0 = sim.spec.clamp_joints(
                q0 + noise_rng.normal(0.0, initial_state_noise, sim.spec.n_joints)
            )
        sim.reset(q0)
        pd.reset()
        integrator.reset(sim.q)
        for step in range(len(reference)):
            state_q = sim.q
            state_qd = sim.qd
            feature = task.features(sim.spec, state_q, reference, step)
            action = task.oracle_action(feature)
            applied = action
            if action_noise > 0:
                applied = action + noise_rng.normal(0.0, action_noise, task.n_actions)
            joint_velocity = task.action_to_joint_velocity(sim.spec, state_q, applied)
            if sim.variant == "effort":
                q_des = integrator.step(joint_velocity, dt=control_dt)
                status = pd.compute(
                    state_q, state_qd, q_des, integrator.qd_des, dt=control_dt
                )
                sim.apply_torque(status.torque)
            else:
                integrator.step(joint_velocity, dt=control_dt)
                sim.apply_position(integrator.q_des)
            features.append(feature)
            actions.append(applied)
            sim.advance()
    return DemoDataset(
        features=np.stack(features),
        actions=np.stack(actions),
        task_key=task.key,
        task_kind=task.kind.value,
        n_episodes=n_episodes,
        meta={
            "seed": seed,
            "duration": duration,
            "control_dt": control_dt,
            "action_noise": action_noise,
            "initial_state_noise": initial_state_noise,
            "gravity_compensation": gravity_compensation,
            "n_features": task.n_features,
            "n_actions": task.n_actions,
        },
    )


def fit_ridge_head(
    datasets: Sequence[DemoDataset],
    *,
    ridge: float = 1e-4,
    dtype=np.float64,
) -> np.ndarray:
    """Pooled ridge fit of a shared linear head over several tasks.

    Returns ``W`` with ``a = W [1, x]``; the first column is the pooled bias.
    """
    if not datasets:
        raise ValueError("at least one dataset is required")
    n_actions = datasets[0].n_actions
    n_features = datasets[0].n_features
    for dataset in datasets:
        if dataset.n_actions != n_actions or dataset.n_features != n_features:
            raise ValueError("datasets have inconsistent dimensions")
    h = np.concatenate([dataset.features for dataset in datasets], axis=0).astype(dtype)
    a = np.concatenate([dataset.actions for dataset in datasets], axis=0).astype(dtype)
    gram = h.T @ h + ridge * np.eye(n_features, dtype=dtype)
    rhs = h.T @ a
    return np.linalg.solve(gram, rhs).T


def fit_base_priors(
    sim: OpenArmSim,
    tasks: Sequence[ControlTask],
    *,
    n_episodes: int = 4,
    seed: int = 0,
    ridge: float = 1e-4,
    **collect_kwargs,
) -> tuple[dict[str, np.ndarray], dict[str, DemoDataset]]:
    """Fit one base head per task kind on the meta-training task suite.

    Returns ``(heads_by_kind, datasets_by_task_key)``.
    """
    datasets: dict[str, DemoDataset] = {}
    for i, task in enumerate(tasks):
        datasets[task.key] = collect_demos(
            sim,
            task,
            n_episodes,
            seed=seed + 1000 + 37 * i,
            **collect_kwargs,
        )
    heads: dict[str, np.ndarray] = {}
    for kind in sorted({task.kind.value for task in tasks}):
        kind_datasets = [d for key, d in datasets.items() if d.task_kind == kind]
        heads[kind] = fit_ridge_head(kind_datasets, ridge=ridge)
    return heads, datasets
