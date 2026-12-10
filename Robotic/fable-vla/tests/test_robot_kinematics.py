"""Tests for the robot kinematics layer (model loading, FK, Jacobian, IK).

These tests exercise :mod:`fable.robot.kinematics` against the real OpenArm v2/v1
arm models checked into ``configs/robots/``.  They verify the geometric claims made
by the module (frame convention, analytic Jacobian, IK convergence, limit
handling) **in software only** — nothing here was measured on a physical arm.  The
on-robot equivalent is ``scripts/openarm_smoke.py --execute``.
"""

from __future__ import annotations

import copy
from pathlib import Path

import numpy as np
import pytest
import yaml

from fable.robot.kinematics import (
    ArmKinematics,
    ArmModel,
    IKResult,
    KinematicsError,
    RobotModelError,
    eef_delta_to_joints,
    load_arm_model,
    numeric_jacobian,
    rpy_to_matrix,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
MODEL_V2 = REPO_ROOT / "configs" / "robots" / "openarm_v2.yaml"
MODEL_V1 = REPO_ROOT / "configs" / "robots" / "openarm_v1.yaml"


@pytest.fixture(scope="module")
def model_v2() -> ArmModel:
    return load_arm_model(MODEL_V2)


@pytest.fixture(scope="module")
def kin_v2(model_v2: ArmModel) -> ArmKinematics:
    return ArmKinematics(model_v2)


@pytest.fixture(scope="module")
def model_v1() -> ArmModel:
    return load_arm_model(MODEL_V1)


def _raw_model(path: Path = MODEL_V2) -> dict:
    return copy.deepcopy(yaml.safe_load(path.read_text(encoding="utf-8")))


# --------------------------------------------------------------------------------------
# Model loading / validation
# --------------------------------------------------------------------------------------
def test_load_openarm_v2_from_yaml(model_v2: ArmModel) -> None:
    assert model_v2.name == "openarm_v2"
    assert model_v2.dof == 7
    assert model_v2.base_frame == "base_link"
    assert model_v2.eef_frame == "arm_end_link"
    assert model_v2.joint_names == tuple(f"joint{i}" for i in range(1, 8))
    assert model_v2.ros_suffixes == tuple(f"joint{i}" for i in range(1, 8))
    assert model_v2.has_gripper and model_v2.workspace is not None
    # axes are unit vectors
    assert np.allclose(np.linalg.norm(model_v2.axes, axis=1), 1.0)
    # limits are consistent
    assert np.all(model_v2.upper_limits > model_v2.lower_limits)
    assert np.all(model_v2.velocity_limits > 0.0)
    assert np.all(model_v2.effort_limits > 0.0)
    assert np.all(model_v2.margins(model_v2.nominal_posture) > 0.0)


def test_load_from_dict_matches_yaml(model_v2: ArmModel) -> None:
    from_dict = load_arm_model(_raw_model())
    assert from_dict.dof == model_v2.dof
    assert np.allclose(from_dict.lower_limits, model_v2.lower_limits)
    assert np.allclose(from_dict.upper_limits, model_v2.upper_limits)
    assert np.allclose(from_dict.axes, model_v2.axes)
    assert np.allclose(from_dict.nominal_posture, model_v2.nominal_posture)
    assert from_dict.base_frame == model_v2.base_frame


def test_axis_is_normalised_on_load() -> None:
    raw = _raw_model()
    raw["joints"][0]["axis"] = [0.0, 0.0, -2.5]
    model = load_arm_model(raw)
    assert np.allclose(model.joints[0].axis, [0.0, 0.0, -1.0])


def test_gripper_normalisation() -> None:
    model = load_arm_model(MODEL_V2)
    assert model.gripper is not None
    gripper = model.gripper
    # the YAML comment defines joint = g * normalised_lower (g=0 closed -> normalised_upper)
    closed = gripper.normalised_to_joint(0.0)
    opened = gripper.normalised_to_joint(1.0)
    assert closed == pytest.approx(gripper.normalised_upper)
    assert opened == pytest.approx(gripper.normalised_lower)
    # command space [0, 1] <-> joint angle round trip
    for value in (0.0, 0.25, 0.5, 0.75, 1.0):
        assert gripper.joint_to_normalised(gripper.normalised_to_joint(value)) == pytest.approx(value)
    # out-of-range commands are clamped, not extrapolated
    assert gripper.normalised_to_joint(-1.0) == pytest.approx(closed)
    assert gripper.normalised_to_joint(2.0) == pytest.approx(opened)


def test_workspace_clamp_and_table_z() -> None:
    model = load_arm_model(MODEL_V2)
    workspace = model.workspace
    assert workspace is not None
    # the tool is never allowed below the declared table plane
    assert workspace.lower_z == pytest.approx(max(workspace.minimum[2], workspace.table_z))
    below = workspace.clamp(np.array([0.0, 0.0, -5.0]))
    assert below[2] == pytest.approx(workspace.lower_z)
    assert workspace.contains(below)
    assert not workspace.contains(np.array([0.0, 0.0, -5.0]))
    outside = workspace.clamp(np.array([9.0, -9.0, 9.0]))
    assert np.all(outside <= workspace.maximum) and np.all(outside >= workspace.minimum - 1e-12)


@pytest.mark.parametrize(
    "mutate",
    [
        lambda raw: raw["joints"][2].__setitem__("parent", "link0"),       # broken chain
        lambda raw: raw["joints"][0].__setitem__("axis", [0.0, 0.0, 0.0]),  # zero axis
        lambda raw: raw["joints"][0]["limit"].__setitem__("upper", -9.0),   # inverted limit
        lambda raw: raw.__setitem__("dof", 8),                              # dof mismatch
        lambda raw: raw.__setitem__("nominal_posture", [0.0] * 6),          # wrong length
        lambda raw: raw.__setitem__("nominal_posture", [9.0] * 7),          # outside limits
        lambda raw: raw.pop("eef_frame"),                                   # missing key
        lambda raw: raw["joints"][1].__setitem__("name", "joint1"),         # duplicate name
    ],
)
def test_malformed_models_are_rejected(mutate) -> None:
    raw = _raw_model()
    mutate(raw)
    with pytest.raises(RobotModelError):
        load_arm_model(raw)


def test_missing_model_file_raises() -> None:
    with pytest.raises(FileNotFoundError):
        load_arm_model(REPO_ROOT / "configs" / "robots" / "does_not_exist.yaml")


def test_rpy_convention() -> None:
    # URDF fixed-axis RPY: R = Rz(yaw) Ry(pitch) Rx(roll)
    rot = rpy_to_matrix(np.pi / 2, 0.0, 0.0)  # 90 deg roll about X
    assert np.allclose(rot @ np.array([0.0, 1.0, 0.0]), np.array([0.0, 0.0, 1.0]))
    rot = rpy_to_matrix(0.0, 0.0, np.pi / 2)  # 90 deg yaw about Z
    assert np.allclose(rot @ np.array([1.0, 0.0, 0.0]), np.array([0.0, 1.0, 0.0]))


# --------------------------------------------------------------------------------------
# Forward kinematics
# --------------------------------------------------------------------------------------
def test_fk_returns_rigid_transform(kin_v2: ArmKinematics, model_v2: ArmModel) -> None:
    position, rotation = kin_v2.forward(model_v2.nominal_posture)
    assert position.shape == (3,) and rotation.shape == (3, 3)
    assert np.all(np.isfinite(position)) and np.all(np.isfinite(rotation))
    assert rotation @ rotation.T == pytest.approx(np.eye(3), abs=1e-12)
    assert np.linalg.det(rotation) == pytest.approx(1.0)


def test_fk_depends_on_every_joint(kin_v2: ArmKinematics, model_v2: ArmModel) -> None:
    q0 = model_v2.nominal_posture
    base_pos, base_rot = kin_v2.forward(q0)
    for i in range(model_v2.dof):
        q = q0.copy()
        q[i] += 0.2
        pos, rot = kin_v2.forward(q)
        moved = np.linalg.norm(pos - base_pos) > 1e-4
        rotated = float(np.max(np.abs(rot - base_rot))) > 1e-6
        assert moved or rotated, f"joint {i + 1} does not move or rotate the tool"


def test_fk_rejects_non_finite_and_wrong_shape(kin_v2: ArmKinematics) -> None:
    with pytest.raises(KinematicsError):
        kin_v2.forward(np.full(7, np.nan))
    with pytest.raises(KinematicsError):
        kin_v2.forward(np.zeros(6))


def test_v1_and_v2_models_differ(kin_v2: ArmKinematics, model_v1: ArmModel) -> None:
    kin_v1 = ArmKinematics(model_v1)
    pos_v1, _ = kin_v1.forward(model_v1.nominal_posture)
    pos_v2, _ = kin_v2.forward(model_v1.nominal_posture)
    assert np.all(np.isfinite(pos_v1)) and np.all(np.isfinite(pos_v2))
    assert not np.allclose(pos_v1, pos_v2), "v1 and v2 axes/base offsets must not be interchangeable"


# --------------------------------------------------------------------------------------
# Jacobian
# --------------------------------------------------------------------------------------
def test_jacobian_shape_and_frame(kin_v2: ArmKinematics, model_v2: ArmModel) -> None:
    jac = kin_v2.jacobian(model_v2.nominal_posture)
    assert jac.shape == (6, model_v2.dof)
    assert np.all(np.isfinite(jac))


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_jacobian_matches_finite_differences(kin_v2: ArmKinematics, model_v2: ArmModel, seed: int) -> None:
    rng = np.random.default_rng(seed)
    q = rng.uniform(model_v2.lower_limits + 0.05, model_v2.upper_limits - 0.05)
    analytic = kin_v2.jacobian(q)
    numeric = numeric_jacobian(kin_v2, q, eps=1e-6)
    difference = float(np.max(np.abs(analytic - numeric)))
    # world-frame geometric Jacobian: linear rows in m/rad, angular rows in rad/rad
    assert difference < 1e-6, f"analytic vs finite-difference Jacobian differs by {difference:.2e}"


def test_numeric_jacobian_flag_matches_analytic(model_v2: ArmModel) -> None:
    analytic = ArmKinematics(model_v2).jacobian(model_v2.nominal_posture + 0.1)
    numeric = ArmKinematics(model_v2, use_numeric_jacobian=True, numeric_eps=1e-6).jacobian(
        model_v2.nominal_posture + 0.1
    )
    assert float(np.max(np.abs(analytic - numeric))) < 1e-6


def test_manipulability_is_non_negative(kin_v2: ArmKinematics, model_v2: ArmModel) -> None:
    rng = np.random.default_rng(4)
    for _ in range(5):
        q = rng.uniform(model_v2.lower_limits + 0.05, model_v2.upper_limits - 0.05)
        assert kin_v2.manipulability(q) >= 0.0


# --------------------------------------------------------------------------------------
# Inverse kinematics
# --------------------------------------------------------------------------------------
def test_ik_roundtrip_from_perturbed_seeds(kin_v2: ArmKinematics, model_v2: ArmModel) -> None:
    """FK -> IK round trip on random reachable configurations, seeded ±0.15 rad away."""
    lower, upper = model_v2.lower_limits + 0.05, model_v2.upper_limits - 0.05
    converged = 0
    iterations = []
    for seed in range(10):
        rng = np.random.default_rng(seed)
        q_true = rng.uniform(lower, upper)
        target_pos, target_rot = kin_v2.forward(q_true)
        q_guess = q_true + rng.uniform(-0.15, 0.15, model_v2.dof)
        result = kin_v2.inverse(target_pos, target_rot, q_guess, joint_margin=0.02)
        assert isinstance(result, IKResult)
        assert np.all(np.isfinite(result.q))
        if result.ok:
            converged += 1
            assert result.pos_error <= 1e-4
            assert result.rot_error <= 1e-4
            assert result.iterations <= 50
            iterations.append(result.iterations)
            # the returned solution reproduces the target pose
            pos, rot = kin_v2.forward(result.q)
            assert np.linalg.norm(pos - target_pos) <= 2e-4
            assert float(np.max(np.abs(rot - target_rot))) <= 5e-4
            # joint limits are respected with the requested margin
            assert np.all(result.q >= model_v2.lower_limits + 0.02 - 1e-9)
            assert np.all(result.q <= model_v2.upper_limits - 0.02 + 1e-9)
    assert converged >= 9, f"IK converged only {converged}/10 times"
    assert max(iterations) <= 50


def test_ik_respects_joint_limits(kin_v2: ArmKinematics, model_v2: ArmModel) -> None:
    rng = np.random.default_rng(21)
    for _ in range(5):
        q_true = rng.uniform(model_v2.lower_limits + 0.10, model_v2.upper_limits - 0.10)
        target_pos, target_rot = kin_v2.forward(q_true)
        q_guess = q_true + rng.uniform(-0.10, 0.10, model_v2.dof)
        result = kin_v2.inverse(target_pos, target_rot, q_guess, joint_margin=0.03)
        assert result.ok, f"IK failed: {result.to_dict()}"
        assert np.all(result.q >= model_v2.lower_limits + 0.03 - 1e-9)
        assert np.all(result.q <= model_v2.upper_limits - 0.03 + 1e-9)


def test_ik_unreachable_target_fails_without_nan(kin_v2: ArmKinematics, model_v2: ArmModel) -> None:
    result = kin_v2.inverse(
        np.array([5.0, 5.0, 5.0]), np.eye(3), model_v2.nominal_posture, max_iters=30
    )
    assert result.ok is False
    assert np.all(np.isfinite(result.q))
    assert np.isfinite(result.pos_error) and np.isfinite(result.rot_error)
    assert result.pos_error > 0.1


def test_ik_singular_configuration_fails_gracefully(kin_v2: ArmKinematics, model_v2: ArmModel) -> None:
    """A near-singular seed/target must fail closed (ok=False) and never return NaN."""
    rng = np.random.default_rng(0)
    worst_q, worst_sv = None, np.inf
    for _ in range(120):
        q = rng.uniform(model_v2.lower_limits + 0.02, model_v2.upper_limits - 0.02)
        singular_values = np.linalg.svd(kin_v2.jacobian(q), compute_uv=False)
        if singular_values[-1] < worst_sv:
            worst_sv, worst_q = float(singular_values[-1]), q
    assert worst_q is not None
    assert np.all(np.isfinite(kin_v2.jacobian(worst_q)))
    start_pos, start_rot = kin_v2.forward(worst_q)
    # ask for a pose far outside the dexterous workspace from the singular seed
    result = kin_v2.inverse(start_pos + np.array([0.6, 0.4, 0.3]), start_rot, worst_q, max_iters=50)
    assert result.ok is False
    assert np.all(np.isfinite(result.q))
    assert not np.any(np.isnan(result.q))


def test_ik_input_validation(kin_v2: ArmKinematics, model_v2: ArmModel) -> None:
    with pytest.raises(KinematicsError):
        kin_v2.inverse(np.array([np.nan, 0.0, 0.0]), np.eye(3), model_v2.nominal_posture)
    with pytest.raises(KinematicsError):
        kin_v2.inverse(np.zeros(2), np.eye(3), model_v2.nominal_posture)
    with pytest.raises(KinematicsError):
        kin_v2.inverse(np.zeros(3), np.eye(3), np.full(7, np.inf))
    with pytest.raises(ValueError):
        kin_v2.inverse(np.zeros(3), np.eye(3), model_v2.nominal_posture, joint_margin=5.0)


def test_ik_tolerates_noisy_target_rotation(kin_v2: ArmKinematics, model_v2: ArmModel) -> None:
    target_pos, target_rot = kin_v2.forward(model_v2.nominal_posture)
    noisy = target_rot + 1e-6 * np.ones((3, 3))
    result = kin_v2.inverse(target_pos, noisy, model_v2.nominal_posture)
    assert result.ok
    assert np.all(np.isfinite(result.q))


# --------------------------------------------------------------------------------------
# World-frame Cartesian delta helper
# --------------------------------------------------------------------------------------
def test_eef_delta_to_joints_preserves_orientation(kin_v2: ArmKinematics, model_v2: ArmModel) -> None:
    q = model_v2.nominal_posture
    start_pos, start_rot = kin_v2.forward(q)
    delta = np.array([0.01, 0.0, 0.0])
    result = eef_delta_to_joints(delta, q, model_v2)
    assert isinstance(result, IKResult) and result.ok
    new_pos, new_rot = kin_v2.forward(result.q)
    achieved = new_pos - start_pos
    assert achieved[0] == pytest.approx(0.01, abs=2e-3)
    assert abs(achieved[1]) < 2e-3 and abs(achieved[2]) < 2e-3
    # orientation is held, not rotated into the tool frame
    assert float(np.max(np.abs(new_rot - start_rot))) < 1e-3


def test_eef_delta_to_joints_zero_delta_is_identity(kin_v2: ArmKinematics, model_v2: ArmModel) -> None:
    q = model_v2.nominal_posture
    result = eef_delta_to_joints(np.zeros(3), q, model_v2, gain=1.0)
    assert result.ok
    assert np.linalg.norm(result.q - q) < 1e-3


def test_eef_delta_to_joints_rejects_non_finite(model_v2: ArmModel) -> None:
    with pytest.raises(KinematicsError):
        eef_delta_to_joints(np.array([np.nan, 0.0, 0.0]), model_v2.nominal_posture, model_v2)
    with pytest.raises(KinematicsError):
        eef_delta_to_joints(np.zeros(2), model_v2.nominal_posture, model_v2)
