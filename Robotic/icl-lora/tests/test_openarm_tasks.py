"""Tests for the OpenArm task family and the feature/oracle contract."""

from __future__ import annotations

import numpy as np
import pytest

from icl_lora.openarm.reference import min_jerk_reference, sample_min_jerk_reference
from icl_lora.openarm.spec import load_arm
from icl_lora.openarm.tasks import (
    ALL_TASKS,
    CARTESIAN_TASKS,
    HELDOUT_TASKS,
    JOINT_TASKS,
    META_TRAIN_TASKS,
    TaskKind,
    get_task,
    task_counts,
    tasks_for_kind,
    wrap_angle,
)


@pytest.fixture(scope="module")
def spec():
    return load_arm("v2", "left")


@pytest.fixture(scope="module")
def reference(spec):
    rng = np.random.default_rng(0)
    return sample_min_jerk_reference(spec, rng, duration=1.0, control_dt=0.01)


def test_task_catalogue_is_consistent():
    counts = task_counts()
    assert counts == {"meta_train": 9, "heldout": 8, "joint": 9, "cartesian": 8}
    assert len(ALL_TASKS) == 17
    keys = [task.key for task in ALL_TASKS]
    assert len(keys) == len(set(keys))
    for task in ALL_TASKS:
        assert task.split in ("meta_train", "heldout")
        assert task.instruction
        assert task.gain.shape == task.feedforward.shape


def test_joint_and_cartesian_dimensions():
    for task in JOINT_TASKS:
        assert task.kind is TaskKind.JOINT
        assert task.n_error_dims == 7
        assert task.n_actions == 7
        assert task.n_features == 15
    for task in CARTESIAN_TASKS:
        assert task.kind is TaskKind.CARTESIAN
        assert task.n_error_dims == 3
        assert task.n_actions == 3
        assert task.n_features == 7


def test_feature_vector_layout(spec, reference):
    task = get_task("joint_direct")
    features = task.features(spec, reference.q[0], reference, 0)
    assert features.shape == (task.n_features,)
    # Bias term.
    assert features[0] == pytest.approx(1.0)
    # Error block: zero because the state equals the reference at index 0.
    assert np.allclose(features[1 : 1 + 7], 0.0, atol=1e-9)
    # Velocity block is the normalised reference velocity.
    assert np.allclose(features[1 + 7 :], reference.qd[0] / task.velocity_scale)


def test_oracle_head_reproduces_the_oracle_action(spec, reference):
    rng = np.random.default_rng(3)
    for task in ALL_TASKS:
        head = task.oracle_head()
        assert head.shape == (task.n_actions, task.n_features)
        for _ in range(5):
            q = rng.uniform(spec.lower_limits + 0.1, spec.upper_limits - 0.1)
            features = task.features(spec, q, reference, 0)
            from_head = head @ features
            from_oracle = task.oracle_action(features)
            assert np.allclose(from_head, from_oracle, atol=1e-12)
            batch = task.oracle_action_batch(np.stack([features, features]))
            assert np.allclose(batch[0], from_oracle, atol=1e-12)


def test_held_out_tasks_are_outside_the_meta_train_range():
    """The prior must not trivially solve the held-out behaviours."""
    def gain_norm(task):
        return float(np.linalg.norm(task.gain))

    meta_gain_norms = np.array([gain_norm(task) for task in META_TRAIN_TASKS])
    heldout_gain_norms = np.array([gain_norm(task) for task in HELDOUT_TASKS])
    assert heldout_gain_norms.max() > meta_gain_norms.max() * 1.15
    # At least one held-out task carries a constant offset.
    assert any(np.linalg.norm(task.bias) > 0 for task in HELDOUT_TASKS)


def test_meta_train_and_heldout_are_disjoint():
    meta = {task.key for task in META_TRAIN_TASKS}
    heldout = {task.key for task in HELDOUT_TASKS}
    assert meta.isdisjoint(heldout)
    assert meta | heldout == {task.key for task in ALL_TASKS}


def test_joint_action_maps_to_itself(spec):
    task = get_task("joint_direct")
    action = np.arange(7.0) * 0.1
    assert np.allclose(task.action_to_joint_velocity(spec, spec.home_q, action), action)


def test_cartesian_action_maps_through_the_jacobian(spec):
    from icl_lora.openarm.kinematics import position_jacobian

    task = get_task("cart_direct")
    action = np.array([0.05, -0.02, 0.03])
    joint_velocity = task.action_to_joint_velocity(spec, spec.home_q, action)
    achieved = position_jacobian(spec, spec.home_q) @ joint_velocity
    # The damped pseudoinverse reproduces well-conditioned twists; the damping
    # term is exactly what keeps the mapping finite near singularities.
    assert np.allclose(achieved, action, atol=8e-3)


def test_tasks_for_kind_and_lookup():
    assert len(tasks_for_kind("joint")) == len(JOINT_TASKS)
    assert len(tasks_for_kind(TaskKind.CARTESIAN, "heldout")) == 4
    assert get_task("joint_curl").split == "heldout"
    with pytest.raises(KeyError):
        get_task("not-a-task")


def test_wrap_angle():
    angles = np.array([0.0, np.pi - 0.1, np.pi + 0.1, -np.pi - 0.1, 3 * np.pi])
    wrapped = wrap_angle(angles)
    assert np.all(wrapped >= -np.pi) and np.all(wrapped < np.pi)
    assert np.allclose(np.sin(wrapped), np.sin(angles))
    assert np.allclose(np.cos(wrapped), np.cos(angles))


def test_reference_resampling_preserves_endpoints(spec, reference):
    resampled = reference.resampled(0.005)
    assert len(resampled) == pytest.approx(2 * len(reference) - 1, abs=2)
    assert np.allclose(resampled.q[0], reference.q[0], atol=1e-6)
    assert np.allclose(resampled.q[-1], reference.q[-1], atol=1e-6)
    assert resampled.pd is not None


def test_min_jerk_reference_properties(spec):
    q0 = spec.home_q
    q1 = spec.home_q + 0.4
    reference = min_jerk_reference(spec, q0, q1, duration=1.0, control_dt=0.01)
    assert len(reference) == 101
    assert np.allclose(reference.q[0], q0)
    assert np.allclose(reference.q[-1], q1, atol=1e-9)
    # One-sided finite differences at the endpoints are small but not exactly
    # zero; compare against the peak reference speed.
    peak = float(np.max(np.linalg.norm(reference.qd, axis=1)))
    assert np.linalg.norm(reference.qd[0]) < 0.02 * peak
    assert np.linalg.norm(reference.qd[-1]) < 0.02 * peak
    assert reference.p.shape == (101, 3)
    assert reference.pd.shape == (101, 3)
