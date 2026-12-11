"""Portable adapter checkpoints.

A checkpoint is the *only* artefact that moves from the adaptation host to the
robot controller.  It is deliberately boring:

* a ``.npz`` archive with a handful of float arrays,
* a JSON metadata block (feature configuration, robot, task, provenance),
* a SHA-256 digest over the arrays so a truncated/scp-mangled file is rejected,
* no pickle, no Torch, no classes -- loading does not execute anything.

The runtime validates the joint names and feature shape against the robot
before a single command is sent, so a checkpoint trained on the left arm cannot
silently drive the right arm.
"""

from __future__ import annotations

import hashlib
import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from ..openarm.spec import ArmSpec

SCHEMA_VERSION = 1
_CORE_ARRAYS = ("head_w0", "delta")


def _sha256_arrays(arrays: dict[str, np.ndarray]) -> str:
    digest = hashlib.sha256()
    for name in sorted(arrays):
        array = np.ascontiguousarray(np.asarray(arrays[name], dtype=np.float64))
        digest.update(name.encode("utf-8"))
        digest.update(str(array.shape).encode("utf-8"))
        digest.update(array.tobytes())
    return digest.hexdigest()


@dataclass
class FeatureConfig:
    """How the runtime turns a state and a reference into a feature vector.

    This mirrors :meth:`icl_lora.openarm.tasks.ControlTask.features`
    exactly; the deployment path reimplements it in NumPy only and a test
    checks that the two agree to machine precision.

    Attributes:
        kind: ``"joint"`` or ``"cartesian"``.
        error_scale: normalisation of the error block.
        velocity_scale: normalisation of the reference-velocity block.
        include_bias: whether the feature vector starts with ``1.0``.
    """

    kind: str
    error_scale: np.ndarray
    velocity_scale: np.ndarray
    include_bias: bool = True

    def __post_init__(self) -> None:
        if self.kind not in ("joint", "cartesian"):
            raise ValueError(f"unknown feature kind {self.kind!r}")
        self.error_scale = np.asarray(self.error_scale, dtype=float).reshape(-1)
        self.velocity_scale = np.asarray(self.velocity_scale, dtype=float).reshape(-1)
        if self.error_scale.shape != self.velocity_scale.shape:
            raise ValueError("error_scale and velocity_scale must have the same size")
        if np.any(self.error_scale <= 0) or np.any(self.velocity_scale <= 0):
            raise ValueError("feature scales must be positive")

    @property
    def n_error_dims(self) -> int:
        return int(self.error_scale.size)

    @property
    def n_features(self) -> int:
        return (1 if self.include_bias else 0) + 2 * self.n_error_dims

    def to_dict(self) -> dict:
        return {
            "kind": self.kind,
            "error_scale": self.error_scale.tolist(),
            "velocity_scale": self.velocity_scale.tolist(),
            "include_bias": self.include_bias,
        }

    @classmethod
    def from_dict(cls, payload: dict) -> "FeatureConfig":
        return cls(
            kind=str(payload["kind"]),
            error_scale=np.asarray(payload["error_scale"], dtype=float),
            velocity_scale=np.asarray(payload["velocity_scale"], dtype=float),
            include_bias=bool(payload.get("include_bias", True)),
        )

    def features(self, error: np.ndarray, velocity: np.ndarray) -> np.ndarray:
        """Assemble ``[1, error/scale, velocity/scale]``."""
        parts = []
        if self.include_bias:
            parts.append(np.array([1.0]))
        parts.append(np.asarray(error, dtype=float).reshape(-1) / self.error_scale)
        parts.append(np.asarray(velocity, dtype=float).reshape(-1) / self.velocity_scale)
        return np.concatenate(parts)


@dataclass
class AdapterCheckpoint:
    """A merged-ready analytic LoRA adapter plus its provenance."""

    head_w0: np.ndarray
    delta: np.ndarray
    feature: FeatureConfig
    meta: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.head_w0 = np.asarray(self.head_w0, dtype=float)
        self.delta = np.asarray(self.delta, dtype=float)
        if self.head_w0.ndim != 2 or self.head_w0.shape != self.delta.shape:
            raise ValueError("head_w0 and delta must be 2-D with identical shapes")
        if self.head_w0.shape[1] != self.feature.n_features:
            raise ValueError(
                f"head has {self.head_w0.shape[1]} input features, "
                f"feature config declares {self.feature.n_features}"
            )

    # ------------------------------------------------------------------
    # Derived quantities
    # ------------------------------------------------------------------

    @property
    def effective_head(self) -> np.ndarray:
        """``W0 + delta`` -- the head the robot actually runs."""
        return self.head_w0 + self.delta

    @property
    def n_actions(self) -> int:
        return int(self.head_w0.shape[0])

    @property
    def n_features(self) -> int:
        return int(self.head_w0.shape[1])

    @property
    def rank(self) -> int:
        return int(np.linalg.matrix_rank(self.delta, tol=1e-9 * max(1.0, np.abs(self.delta).max())))

    @property
    def delta_fro(self) -> float:
        return float(np.linalg.norm(self.delta))

    # ------------------------------------------------------------------
    # Serialisation
    # ------------------------------------------------------------------

    def arrays(self) -> dict[str, np.ndarray]:
        return {
            "head_w0": np.asarray(self.head_w0, dtype=np.float64),
            "delta": np.asarray(self.delta, dtype=np.float64),
        }

    def save(self, path: str | Path, *, extra: dict[str, Any] | None = None) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        arrays = self.arrays()
        metadata = {
            "schema_version": SCHEMA_VERSION,
            "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "feature": self.feature.to_dict(),
            "n_actions": self.n_actions,
            "n_features": self.n_features,
            "rank": self.rank,
            "delta_fro": self.delta_fro,
            "meta": self.meta,
        }
        if extra:
            metadata.update(extra)
        metadata["array_sha256"] = _sha256_arrays(arrays)
        np.savez_compressed(path, meta=np.array(json.dumps(metadata)), **arrays)
        return path

    @classmethod
    def load(cls, path: str | Path, *, verify: bool = True) -> "AdapterCheckpoint":
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(path)
        with np.load(path, allow_pickle=False) as archive:
            if "meta" not in archive or any(name not in archive for name in _CORE_ARRAYS):
                raise ValueError(f"{path} is not an adapter checkpoint (missing fields)")
            metadata = json.loads(str(archive["meta"].item()))
            arrays = {name: np.asarray(archive[name]) for name in _CORE_ARRAYS}
        if int(metadata.get("schema_version", -1)) != SCHEMA_VERSION:
            raise ValueError(
                f"unsupported checkpoint schema {metadata.get('schema_version')!r}; "
                f"this runtime understands version {SCHEMA_VERSION}"
            )
        if verify:
            expected = metadata.get("array_sha256")
            if expected and expected != _sha256_arrays(arrays):
                raise ValueError(f"{path}: checkpoint digest mismatch (corrupted or edited file)")
        meta = dict(metadata.get("meta") or {})
        meta.update({key: value for key, value in metadata.items() if key != "meta"})
        return cls(
            head_w0=arrays["head_w0"],
            delta=arrays["delta"],
            feature=FeatureConfig.from_dict(metadata["feature"]),
            meta=meta,
        )


def save_checkpoint(
    path: str | Path,
    *,
    head_w0: np.ndarray,
    delta: np.ndarray,
    feature: FeatureConfig,
    spec: ArmSpec,
    task: dict[str, Any],
    metrics: dict[str, Any] | None = None,
    method: str = "rrr",
    rank: int = 0,
    ridge: float = 0.0,
    provenance: dict[str, Any] | None = None,
) -> Path:
    """Write a deployment checkpoint in one call (used by the adaptation CLI)."""
    checkpoint = AdapterCheckpoint(
        head_w0=head_w0,
        delta=delta,
        feature=feature,
        meta={
            "task": task,
            "metrics": metrics or {},
            "method": method,
            "rank": int(rank),
            "ridge": float(ridge),
            "robot": {
                "spec_key": spec.key,
                "version": spec.version,
                "side": spec.side,
                "joint_names": list(spec.joint_names),
                "n_joints": spec.n_joints,
            },
            "provenance": provenance or {},
        },
    )
    return checkpoint.save(path)


def check_compatibility(
    checkpoint: AdapterCheckpoint, spec: ArmSpec, *, n_actions: int | None = None
) -> tuple[bool, str]:
    """Check that a checkpoint can drive this robot configuration."""
    robot = checkpoint.meta.get("robot") or {}
    names = tuple(robot.get("joint_names", ()))
    if names and names != tuple(spec.joint_names):
        return False, (
            "checkpoint joint order does not match the robot; "
            f"checkpoint={names} robot={tuple(spec.joint_names)}"
        )
    if robot.get("n_joints") not in (None, spec.n_joints):
        return False, f"checkpoint expects {robot['n_joints']} joints, robot has {spec.n_joints}"
    expected_actions = n_actions if n_actions is not None else checkpoint.n_actions
    if checkpoint.n_actions != expected_actions:
        return False, (
            f"the task requires {expected_actions} actions, "
            f"the checkpoint produces {checkpoint.n_actions}"
        )
    return True, "ok"
