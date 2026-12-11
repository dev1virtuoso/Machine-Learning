"""The deployed policy: a frozen linear head plus a reference provider.

This is the NumPy-only inference path that runs on the robot controller.  It
performs one matrix-vector product per control cycle, plus (for Cartesian tasks)
one damped Jacobian pseudoinverse.  There is no Torch, no autograd, and no
optimisation in this file.

The feature construction is intentionally identical to
:meth:`icl_lora.openarm.tasks.ControlTask.features`; ``tests/test_deploy.py``
checks that the two agree to machine precision so the deployment path cannot
drift away from the adaptation path.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ..openarm.kinematics import damped_pseudoinverse, ee_position, jacobian
from ..openarm.spec import ArmSpec, load_arm
from ..openarm.tasks import wrap_angle
from .checkpoint import AdapterCheckpoint, FeatureConfig, check_compatibility


@dataclass
class ReferenceSample:
    """One sample of the reference the policy is asked to track."""

    q: np.ndarray
    qd: np.ndarray
    p: np.ndarray
    pd: np.ndarray


class ReferenceProvider:
    """Base class for reference sources used by the runtime and the simulator."""

    def at(self, time_s: float) -> ReferenceSample:  # pragma: no cover - interface
        raise NotImplementedError

    def duration(self) -> float | None:
        return None


class HoldReference(ReferenceProvider):
    """Hold one joint configuration (the safest possible deployment reference)."""

    def __init__(self, spec: ArmSpec, q: np.ndarray, *, n_joints: int | None = None):
        self.spec = spec
        self.q = spec.clamp_joints(np.asarray(q, dtype=float).reshape(-1))
        self.p = ee_position(spec, self.q)
        self.n = self.spec.n_joints
        del n_joints

    def at(self, time_s: float) -> ReferenceSample:
        return ReferenceSample(
            q=self.q,
            qd=np.zeros(self.spec.n_joints),
            p=self.p,
            pd=np.zeros(3),
        )


class TrajectoryReference(ReferenceProvider):
    """A pre-planned joint trajectory sampled on a uniform grid.

    The trajectory may be given as a ``.npz`` file with ``q`` (``T x n``) and
    optionally ``qd`` (dense) or ``dt``.  Outside the trajectory the last sample
    is held.
    """

    def __init__(self, spec: ArmSpec, q: np.ndarray, *, dt: float = 0.01, qd: np.ndarray | None = None):
        self.spec = spec
        q = np.asarray(q, dtype=float)
        if q.ndim != 2 or q.shape[1] != spec.n_joints:
            raise ValueError(f"trajectory must be (T, {spec.n_joints})")
        self.q = q
        self.dt = float(dt)
        if qd is None:
            self.qd = np.gradient(q, self.dt, axis=0)
        else:
            qd = np.asarray(qd, dtype=float)
            if qd.shape != q.shape:
                raise ValueError("qd must have the same shape as q")
            self.qd = qd
        self.p = np.stack([ee_position(spec, row) for row in q])
        self.pd = np.gradient(self.p, self.dt, axis=0)

    @classmethod
    def from_file(cls, spec: ArmSpec, path: str | Path) -> "TrajectoryReference":
        with np.load(Path(path), allow_pickle=False) as archive:
            if "q" not in archive:
                raise ValueError(f"{path}: expected a 'q' array")
            q = np.asarray(archive["q"], dtype=float)
            qd = np.asarray(archive["qd"], dtype=float) if "qd" in archive else None
            dt = float(archive["dt"]) if "dt" in archive else 0.01
        return cls(spec, q, dt=dt, qd=qd)

    def duration(self) -> float | None:
        return float((len(self.q) - 1) * self.dt)

    def at(self, time_s: float) -> ReferenceSample:
        index = int(np.clip(round(max(0.0, time_s) / self.dt), 0, len(self.q) - 1))
        return ReferenceSample(
            q=self.q[index],
            qd=self.qd[index],
            p=self.p[index],
            pd=self.pd[index],
        )


class LinearAdapterPolicy:
    """One frozen linear head, applied to features built on the control grid."""

    def __init__(
        self,
        checkpoint: AdapterCheckpoint,
        spec: ArmSpec | None = None,
        *,
        damping: float = 0.08,
        action_limit: np.ndarray | float | None = None,
        verify_compatibility: bool = True,
    ):
        self.checkpoint = checkpoint
        self.spec = spec or load_arm()
        self.damping = float(damping)
        self.action_limit = (
            None if action_limit is None else np.broadcast_to(
                np.asarray(action_limit, dtype=float), (checkpoint.n_actions,)
            ).copy()
        )
        self._weight = checkpoint.effective_head
        self._feature: FeatureConfig = checkpoint.feature
        if verify_compatibility:
            ok, message = check_compatibility(checkpoint, self.spec)
            if not ok:
                raise ValueError(message)
        if self._feature.kind == "joint" and self._feature.n_error_dims != self.spec.n_joints:
            raise ValueError("joint feature dims do not match the arm")

    # ------------------------------------------------------------------
    # Features
    # ------------------------------------------------------------------

    def features(self, q: np.ndarray, reference: ReferenceSample) -> np.ndarray:
        """The normalised feature vector fed to the head."""
        q = np.asarray(q, dtype=float).reshape(-1)
        if self._feature.kind == "joint":
            error = wrap_angle(reference.q - q)
        else:
            error = reference.p - ee_position(self.spec, q)
        velocity = reference.qd if self._feature.kind == "joint" else reference.pd
        return self._feature.features(error, velocity)

    # ------------------------------------------------------------------
    # Inference
    # ------------------------------------------------------------------

    def action(self, q: np.ndarray, reference: ReferenceSample) -> np.ndarray:
        """One linear forward pass: ``a = (W0 + delta) h``."""
        features = self.features(q, reference)
        action = self._weight @ features
        if self.action_limit is not None:
            action = np.clip(action, -self.action_limit, self.action_limit)
        return action

    def joint_velocity(self, q: np.ndarray, reference: ReferenceSample) -> np.ndarray:
        """Action mapped to the joint-velocity command the controller consumes."""
        action = self.action(q, reference)
        if self._feature.kind == "joint":
            return action
        jac = jacobian(self.spec, q)[:3, :]
        return damped_pseudoinverse(jac, damping=self.damping) @ action

    def describe(self) -> dict:
        return {
            "checkpoint": self.checkpoint.meta.get("task", {}),
            "feature": self._feature.to_dict(),
            "n_actions": self.checkpoint.n_actions,
            "rank": self.checkpoint.rank,
            "delta_fro": self.checkpoint.delta_fro,
            "robot": self.checkpoint.meta.get("robot", {}),
        }
