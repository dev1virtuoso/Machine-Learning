"""Checkpoint round-trip, digest, and compatibility tests.

A checkpoint is the only artefact that moves between the adaptation host and the
robot, so these tests are the last line of defence against silently driving the
wrong arm with the wrong head.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from icl_lora.deploy.checkpoint import (
    AdapterCheckpoint,
    FeatureConfig,
    check_compatibility,
    save_checkpoint,
)
from icl_lora.deploy.policy import HoldReference, LinearAdapterPolicy
from icl_lora.openarm.spec import load_arm
from icl_lora.openarm.tasks import JOINT_TASKS

LEFT = load_arm("v2", "left")
RIGHT = load_arm("v2", "right")
TASK = next(task for task in JOINT_TASKS if task.key == "joint_direct")


def make_checkpoint(path: Path, spec=LEFT) -> Path:
    feature = FeatureConfig(
        kind="joint",
        error_scale=np.asarray(TASK.error_scale, dtype=float),
        velocity_scale=np.asarray(TASK.velocity_scale, dtype=float),
    )
    head = TASK.oracle_head()
    return save_checkpoint(
        path,
        head_w0=head,
        delta=np.zeros_like(head),
        feature=feature,
        spec=spec,
        task=TASK.describe(),
        metrics={"synthetic": True},
        method="oracle",
    )


def test_round_trip_preserves_arrays_and_metadata(tmp_path: Path):
    path = make_checkpoint(tmp_path / "cp.npz")
    loaded = AdapterCheckpoint.load(path)
    assert np.allclose(loaded.head_w0, TASK.oracle_head())
    assert loaded.n_actions == LEFT.n_joints
    assert loaded.n_features == TASK.n_features
    assert loaded.feature.kind == "joint"
    assert loaded.meta["robot"]["joint_names"] == list(LEFT.joint_names)
    assert loaded.meta["robot"]["spec_key"] == LEFT.key


def test_saved_file_is_pickle_free_and_digest_is_verified(tmp_path: Path):
    path = make_checkpoint(tmp_path / "cp.npz")
    with np.load(path, allow_pickle=False) as archive:
        assert set(("head_w0", "delta", "meta")).issubset(archive.files)
        metadata = json.loads(str(archive["meta"].item()))
    assert metadata["array_sha256"]
    loaded = AdapterCheckpoint.load(path, verify=True)
    assert loaded.n_actions == LEFT.n_joints


def test_digest_mismatch_is_rejected(tmp_path: Path):
    path = make_checkpoint(tmp_path / "cp.npz")
    with np.load(path, allow_pickle=False) as archive:
        arrays = {name: np.array(archive[name]) for name in archive.files if name != "meta"}
        metadata = str(archive["meta"].item())
    arrays["delta"] = arrays["delta"] + 1.0  # simulate an edited/corrupted file
    with path.open("wb") as handle:
        np.savez_compressed(handle, meta=np.array(metadata), **arrays)
    with pytest.raises(ValueError, match="digest mismatch"):
        AdapterCheckpoint.load(path)


def test_joint_order_mismatch_is_rejected(tmp_path: Path):
    path = make_checkpoint(tmp_path / "left.npz", spec=LEFT)
    checkpoint = AdapterCheckpoint.load(path)
    ok, message = check_compatibility(checkpoint, RIGHT)
    assert ok is False
    assert "joint order" in message
    with pytest.raises(ValueError, match="joint order"):
        LinearAdapterPolicy(checkpoint, RIGHT)


def test_action_count_mismatch_is_rejected(tmp_path: Path):
    checkpoint = AdapterCheckpoint.load(make_checkpoint(tmp_path / "cp.npz"))
    ok, message = check_compatibility(checkpoint, LEFT, n_actions=3)
    assert ok is False
    assert "3 actions" in message


def test_missing_file_raises(tmp_path: Path):
    with pytest.raises(FileNotFoundError):
        AdapterCheckpoint.load(tmp_path / "nope.npz")


def test_policy_reproduces_the_task_head(tmp_path: Path):
    checkpoint = AdapterCheckpoint.load(make_checkpoint(tmp_path / "cp.npz"))
    policy = LinearAdapterPolicy(checkpoint, LEFT)
    q = LEFT.home_q + np.array([0.05, -0.02, 0.0, 0.01, 0.0, 0.0, 0.0])
    reference = HoldReference(LEFT, LEFT.home_q).at(0.0)
    feature = policy.features(q, reference)
    expected = TASK.oracle_action(feature)
    assert np.allclose(policy.action(q, reference), expected, atol=1e-12)
    assert np.allclose(policy.joint_velocity(q, reference), expected, atol=1e-12)


def test_policy_action_limit_is_applied(tmp_path: Path):
    checkpoint = AdapterCheckpoint.load(make_checkpoint(tmp_path / "cp.npz"))
    policy = LinearAdapterPolicy(checkpoint, LEFT, action_limit=0.01)
    q = LEFT.home_q + np.array([0.5, -0.4, 0.3, 0.2, 0.3, -0.2, 0.3])
    action = policy.action(q, HoldReference(LEFT, LEFT.home_q).at(0.0))
    assert np.all(np.abs(action) <= 0.01 + 1e-12)
