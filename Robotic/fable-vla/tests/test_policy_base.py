"""Tests for the dense-delta adapter primitives (``fable.deploy.policy.base``)."""

from __future__ import annotations

import copy
import time
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from fable.deploy.api import (
    AdapterConflict,
    AdapterVersion,
    ControlMode,
    RobotCapabilities,
    RobotCommand,
    RobotState,
)
from fable.deploy.config import PolicyConfig
from fable.deploy.policy.base import (
    AdapterContainer,
    AdapterTrainer,
    DenseDeltaLinear,
    EEFDeltaActionSpace,
    JointPositionActionSpace,
    as_adapter_container,
    as_dense_delta,
    find_action_head,
    flatten_action_targets,
    make_action_space,
    module_path_of,
    replace_module,
    unflatten_action_targets,
)
from fable.deploy.policy.registry import (
    POLICY_KINDS,
    action_mode_for,
    build_policy,
    estimate_feature_dim,
)
from fable.models.lora import ProjectedLoRA


# --------------------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------------------
def make_state(timestamp_ns: int = 12345) -> RobotState:
    return RobotState(
        timestamp_ns=timestamp_ns,
        joints=np.zeros(7),
        joint_velocity=np.zeros(7),
        joint_effort=np.zeros(7),
        eef_position=np.zeros(3),
        eef_rotation=np.eye(3),
        gripper=0.5,
    )


def make_caps(modes=(ControlMode.EEF_DELTA,), dof: int = 7) -> RobotCapabilities:
    return RobotCapabilities(
        name="fake-arm",
        dof=dof,
        joint_names=[f"j{i}" for i in range(dof)],
        joint_lower=np.full(dof, -1.5),
        joint_upper=np.full(dof, 1.5),
        joint_velocity_limit=np.full(dof, 2.0),
        joint_effort_limit=np.full(dof, 20.0),
        control_modes=modes,
    )


def make_container(m: int = 4, d: int = 6, delta: bool = True) -> AdapterContainer:
    torch.manual_seed(0)
    layer = DenseDeltaLinear(nn.Linear(d, m, bias=False), name="head_out")
    if delta:
        layer.set_delta(np.random.default_rng(0).normal(0, 0.1, (m, d)))
    return AdapterContainer({"head_out": layer}, name="head_out")


# --------------------------------------------------------------------------------------
# DenseDeltaLinear
# --------------------------------------------------------------------------------------
def test_dense_delta_forward_matches_effective_weight():
    torch.manual_seed(0)
    layer = DenseDeltaLinear(nn.Linear(5, 3, bias=True))
    layer.set_delta(np.random.default_rng(1).normal(0, 0.2, (3, 5)))
    x = torch.randn(7, 5)
    expected = F.linear(x, layer.effective_weight, layer.base.bias)
    assert torch.allclose(layer(x), expected, atol=1e-6)
    assert np.allclose(layer.effective_numpy(), layer.base_numpy() + layer.delta_numpy())


def test_gradient_step_reduces_synthetic_regression_loss():
    torch.manual_seed(0)
    layer = DenseDeltaLinear(nn.Linear(5, 3, bias=False))
    base_before = layer.base.weight.detach().clone()
    w_target = torch.randn(3, 5) * 0.5
    x = torch.randn(64, 5)
    y = x @ w_target.T
    opt = torch.optim.Adam(layer.parameters(), lr=0.1)
    loss0 = float(F.mse_loss(layer(x), y).detach())
    for _ in range(25):
        opt.zero_grad()
        loss = F.mse_loss(layer(x), y)
        loss.backward()
        opt.step()
    assert float(loss.detach()) < 0.5 * loss0
    # the frozen base never moved
    assert torch.equal(layer.base.weight, base_before)
    assert layer.delta_rank() >= 1


def test_delta_rank_set_reset_and_shape_validation():
    torch.manual_seed(0)
    layer = DenseDeltaLinear(nn.Linear(6, 5, bias=False))
    assert layer.delta_rank() == 0
    layer.set_delta(np.random.default_rng(0).normal(size=(5, 6)))
    assert layer.delta_rank() == 5
    assert layer.project(2) == 2
    assert layer.delta_rank() <= 2
    layer.reset()
    assert np.count_nonzero(layer.delta_numpy()) == 0
    with pytest.raises(ValueError):
        layer.set_delta(np.zeros((5, 7), dtype=np.float32))


def test_as_dense_delta_aliases_projected_lora_parameter():
    torch.manual_seed(0)
    lora = ProjectedLoRA(nn.Linear(6, 4, bias=False), rank_cap=2, name="head_out")
    wrapper = as_dense_delta(lora)
    assert wrapper.delta is lora.delta  # shared by reference, not a copy
    wrapper.set_delta(np.ones((4, 6), dtype=np.float32))
    assert torch.allclose(lora.delta, torch.ones_like(lora.delta))
    assert as_dense_delta(wrapper) is wrapper
    linear = nn.Linear(3, 2)
    plain = as_dense_delta(linear)
    assert plain.delta.shape == (2, 3) and np.count_nonzero(plain.delta_numpy()) == 0
    with pytest.raises(TypeError):
        as_dense_delta(object())


# --------------------------------------------------------------------------------------
# AdapterContainer
# --------------------------------------------------------------------------------------
def test_container_export_load_roundtrip_and_fingerprint():
    container = make_container()
    adapter = container.export(version=3, task_index=2, now_ns=777, certificate_id="cert-1")
    assert adapter.version == 3 and adapter.task_index == 2 and adapter.created_ns == 777
    assert adapter.state["head_out"].dtype == np.float32
    assert adapter.fingerprint == container.fingerprint()
    restored = make_container(delta=False)
    restored.load(adapter)
    assert restored.fingerprint() == container.fingerprint()
    assert np.allclose(restored["head_out"].delta_numpy(), container["head_out"].delta_numpy())
    assert adapter.nbytes() == adapter.n_parameters * 4


def test_container_load_rejects_shape_and_name_mismatch():
    container = make_container(m=4, d=6)
    adapter = container.export(version=1, task_index=0, now_ns=0)
    wrong = make_container(m=5, d=6)
    with pytest.raises(AdapterConflict):
        wrong.load(adapter)
    renamed = AdapterContainer({"head_out": DenseDeltaLinear(nn.Linear(6, 4, bias=False))})
    bad = AdapterVersion(version=2, task_index=0, created_ns=0, state={"other": adapter.state["head_out"]})
    with pytest.raises(AdapterConflict):
        renamed.load(bad)


def test_container_load_rejects_corrupted_fingerprint():
    container = make_container()
    adapter = container.export(version=1, task_index=0, now_ns=0)
    tampered_state = {k: v.copy() for k, v in adapter.state.items()}
    tampered_state["head_out"] = tampered_state["head_out"] + 1.0
    tampered = AdapterVersion(
        version=1,
        task_index=0,
        created_ns=0,
        state=tampered_state,
        fingerprint=adapter.fingerprint,  # stale hash: content no longer matches
    )
    with pytest.raises(ValueError, match="fingerprint"):
        make_container(delta=False).load(tampered)


def test_container_state_dict_project_and_nbytes():
    container = make_container()
    state = container.state_dict()
    assert set(state) == {"head_out"} and isinstance(state["head_out"], torch.Tensor)
    other = make_container(delta=False)
    other.load_state_dict(state)
    assert other.fingerprint() == container.fingerprint()
    container.project(2)
    assert container.delta_ranks()["head_out"] <= 2
    assert container.nbytes() == container.n_parameters() * 4
    with pytest.raises(AdapterConflict):
        other.load_state_dict({"wrong": torch.zeros(1)})


def test_as_adapter_container_accepts_mapping_and_adapter_stack():
    layer = DenseDeltaLinear(nn.Linear(4, 2, bias=False), name="head_out")
    assert as_adapter_container({"head_out": layer}) is not layer
    from fable.models.lora import AdapterStack

    stack = AdapterStack()
    stack.add("head_out", ProjectedLoRA(nn.Linear(4, 2, bias=False), rank_cap=2))
    container = as_adapter_container(stack)
    assert container["head_out"].delta is stack["head_out"].delta
    with pytest.raises(TypeError):
        as_adapter_container(None)


# --------------------------------------------------------------------------------------
# AdapterTrainer: proposal / commit / reject
# --------------------------------------------------------------------------------------
def _regression_batch(m: int = 4, d: int = 6, n: int = 24, seed: int = 0):
    rng = np.random.default_rng(seed)
    features = rng.normal(size=(n, d)).astype(np.float32)
    targets = (features @ rng.normal(size=(d, m)).astype(np.float32)).astype(np.float32)
    return features, targets


def test_trainer_proposal_does_not_touch_live_adapter_until_commit():
    container = make_container(delta=False)
    trainer = AdapterTrainer(container, lr=0.05, expected_target_dim=4)
    features, targets = _regression_batch()
    loss_before = trainer.loss_on(features, targets)
    result = trainer.step(features, targets)
    assert result.n == 24 and result.step_scale == 1.0
    assert result.loss == pytest.approx(loss_before, rel=1e-5)
    assert result.grad_norm > 0.0
    assert set(result.deltas) == {"head_out"} and set(result.increment) == {"head_out"}
    assert result.deltas["head_out"].dtype == np.float32
    assert np.allclose(result.increment["head_out"], result.deltas["head_out"])
    # live adapter untouched
    assert np.count_nonzero(container["head_out"].delta_numpy()) == 0
    trainer.commit(result)
    assert np.allclose(container["head_out"].delta_numpy(), result.deltas["head_out"])
    assert trainer.loss_on(features, targets) < loss_before


def test_trainer_reject_discards_and_restores_optimizer_state():
    container = make_container(delta=False)
    trainer = AdapterTrainer(container, lr=0.05, expected_target_dim=4)
    features, targets = _regression_batch()
    first = trainer.step(features, targets)
    trainer.reject(first)
    assert np.count_nonzero(container["head_out"].delta_numpy()) == 0
    assert trainer.pending is None
    again = trainer.step(features, targets)
    # a rejected proposal leaves no trace in the Adam moments
    assert np.allclose(first.deltas["head_out"], again.deltas["head_out"], atol=1e-7)


def test_trainer_step_scale_shrinks_the_increment_and_pending_guard():
    container = make_container(delta=False)
    trainer = AdapterTrainer(container, lr=0.05, expected_target_dim=4)
    features, targets = _regression_batch()
    full = trainer.step(features, targets, step_scale=1.0)
    trainer.reject()
    half = trainer.step(features, targets, step_scale=0.5)
    ratio = np.linalg.norm(half.increment["head_out"]) / np.linalg.norm(full.increment["head_out"])
    assert 0.4 < ratio < 0.6 and half.step_scale == 0.5
    with pytest.raises(RuntimeError, match="pending"):
        trainer.step(features, targets)
    trainer.reject()


def test_trainer_target_width_assertion():
    container = make_container()
    trainer = AdapterTrainer(container, expected_target_dim=4)
    features, targets = _regression_batch()
    with pytest.raises(ValueError, match="chunk_size"):
        trainer.step(features, targets[:, :2])
    with pytest.raises(ValueError, match="features width"):
        trainer.step(features[:, :2], targets)


def test_trainer_from_policy_uses_container_geometry():
    container = make_container(m=8, d=6)
    policy = SimpleNamespace(adapters=container, chunk_size=4, action_dim=2)
    trainer = AdapterTrainer.from_policy(policy, lr=0.01)
    assert trainer.feature_dim == 6
    assert trainer.expected_target_dim == 8
    assert trainer.layer_names == ["head_out"]


# --------------------------------------------------------------------------------------
# Action spaces
# --------------------------------------------------------------------------------------
def test_eef_delta_action_space_roundtrip():
    state = make_state()
    space = EEFDeltaActionSpace(dim=4)
    rng = np.random.default_rng(0)
    action = rng.uniform(-1, 1, 4)
    command = space.to_robot(action, state)
    assert command.mode is ControlMode.EEF_DELTA
    assert np.allclose(command.eef_delta, np.array([0.02, 0.02, 0.02]) * action[:3])
    assert command.gripper == pytest.approx((action[3] + 1) / 2)
    assert command.timestamp_ns == state.timestamp_ns
    assert np.allclose(space.normalise(command, state), action, atol=1e-9)
    # clamp
    assert np.allclose(space.clamp(np.array([2.0, -3.0, 0.0, 5.0])), [1.0, -1.0, 0.0, 1.0])
    with pytest.raises(ValueError):
        space.to_robot(np.zeros(3), state)


def test_eef_planar_action_space_roundtrip():
    state = make_state()
    space = EEFDeltaActionSpace(dim=3, scale=(0.02, 0.02, 1.0))
    action = np.array([0.5, -0.5, 1.0])
    command = space.to_robot(action, state)
    assert command.eef_delta[2] == 0.0  # planar: no dz
    assert command.gripper == pytest.approx(1.0)
    assert np.allclose(space.normalise(command, state), action)


def test_eef_max_step_clamps_metric_delta():
    space = EEFDeltaActionSpace(dim=4, scale=(0.2, 0.2, 0.2, 1.0), max_step=0.03)
    command = space.to_robot(np.array([1.0, 1.0, 1.0, 0.0]), make_state())
    assert np.allclose(command.eef_delta, 0.03)


def test_joint_position_action_space_roundtrip():
    state = make_state()
    space = JointPositionActionSpace(dim=8)
    action = np.random.default_rng(2).uniform(-1, 1, 8)
    command = space.to_robot(action, state)
    assert command.mode is ControlMode.JOINT_POSITION
    assert np.allclose(command.joints, action[:7])
    assert command.gripper == pytest.approx((action[7] + 1) / 2)
    assert np.allclose(space.normalise(command, state), action, atol=1e-9)
    assert np.allclose(space.clamp(np.full(8, 2.0)), np.ones(8))


def test_action_space_uses_injected_clock():
    space = EEFDeltaActionSpace(dim=4, clock=lambda: 999)
    command = space.to_robot(np.zeros(4), make_state())
    assert command.timestamp_ns == 999


def test_make_action_space_variants():
    assert isinstance(make_action_space("eef_delta", 4), EEFDeltaActionSpace)
    assert isinstance(make_action_space("eef_delta", 3), EEFDeltaActionSpace)
    assert isinstance(make_action_space("joint_position", 8), JointPositionActionSpace)
    assert make_action_space("eef_delta", 7) is None  # OpenVLA layout: not wired
    with pytest.raises(ValueError):
        make_action_space("bogus", 4)
    # config-object convenience (the runtime loop's lazy builder calls factory(cfg))
    from fable.deploy.config import DeployConfig

    space = make_action_space(DeployConfig())
    assert isinstance(space, EEFDeltaActionSpace) and space.dim == 4
    joint = make_action_space(PolicyConfig(action_space="joint_position", action_dim=8))
    assert isinstance(joint, JointPositionActionSpace) and joint.dim == 8


# --------------------------------------------------------------------------------------
# Head discovery / module replacement
# --------------------------------------------------------------------------------------
def test_find_action_head_nested_and_prefer_last():
    model = nn.Sequential(
        nn.Linear(4, 4),
        nn.ModuleDict({"head": nn.Sequential(nn.Linear(4, 8)), "action_out_proj": nn.Linear(4, 8)}),
    )
    path, module = find_action_head(model, "action_out_proj")
    assert path == "1.action_out_proj" and module is model[1]["action_out_proj"]
    # glob + suffix matching
    path, module = find_action_head(model, ["*head*"])
    assert path == "1.head.0"
    with pytest.raises(KeyError):
        find_action_head(model, "no_such_head")
    # plain objects (the LeRobot fake-policy case)
    holder = SimpleNamespace(model=model)
    path, module = find_action_head(holder, "action_out_proj")
    assert path == "model.1.action_out_proj"


def test_replace_module_and_module_path_of_nested():
    model = nn.Sequential(
        nn.Linear(4, 4),
        nn.ModuleDict({"head": nn.Sequential(nn.Linear(4, 8)), "action_out_proj": nn.Linear(4, 8)}),
    )
    new = nn.Linear(4, 8)
    replace_module(model, "1.action_out_proj", new)
    assert model[1]["action_out_proj"] is new
    assert module_path_of(model, new) == "1.action_out_proj"
    inner = nn.Linear(4, 8)
    replace_module(model, "1.head.0", inner)
    assert model[1]["head"][0] is inner
    assert module_path_of(model, nn.Linear(4, 4)) is None
    with pytest.raises(AttributeError):
        replace_module(nn.Linear(4, 4), "nope", new)
    with pytest.raises(AttributeError):
        replace_module(model, "7", new)  # Sequential index out of range


def test_flatten_action_targets_is_chunk_major():
    actions = np.arange(2 * 3 * 2, dtype=np.float32).reshape(2, 3, 2)
    flat = flatten_action_targets(actions)
    assert flat.shape == (2, 6)
    assert np.array_equal(flat[0], actions[0].reshape(-1))  # chunk index slowest
    assert np.array_equal(unflatten_action_targets(flat, 3, 2), actions)
    with pytest.raises(ValueError):
        unflatten_action_targets(np.zeros((2, 5), np.float32), 3, 2)


# --------------------------------------------------------------------------------------
# Registry dispatch
# --------------------------------------------------------------------------------------
def test_registry_builds_toy_and_sim():
    toy = build_policy(PolicyConfig(kind="toy"))
    assert toy.name == "toy" and toy.action_dim == 4 and toy.chunk_size == 8
    sim = build_policy(PolicyConfig(kind="sim"))
    assert sim.name == "sim" and sim.action_dim == 3 and sim.chunk_size == 8
    sim.close()
    assert "toy" in POLICY_KINDS and "smolvla" in POLICY_KINDS
    with pytest.raises(ValueError, match="unknown policy kind"):
        build_policy(PolicyConfig(kind="bogus"))


def test_registry_validates_robot_capabilities():
    caps_joint = make_caps(modes=(ControlMode.JOINT_POSITION,), dof=7)
    policy = build_policy(
        PolicyConfig(kind="toy", action_space="joint_position", action_dim=8), caps=caps_joint
    )
    assert policy.action_space.mode is ControlMode.JOINT_POSITION
    with pytest.raises(ValueError, match="does not accept"):
        build_policy(PolicyConfig(kind="toy", action_space="eef_delta"), caps=caps_joint)
    caps_wrong_dof = make_caps(modes=(ControlMode.JOINT_POSITION,), dof=6)
    with pytest.raises(ValueError, match="dof"):
        build_policy(
            PolicyConfig(kind="toy", action_space="joint_position", action_dim=8), caps=caps_wrong_dof
        )
    assert action_mode_for(PolicyConfig(action_space="eef_delta")) is ControlMode.EEF_DELTA


def test_registry_estimate_feature_dim():
    assert estimate_feature_dim("toy") == 64
    assert estimate_feature_dim("sim") == 129
    assert estimate_feature_dim("hf") == 4096
    assert estimate_feature_dim("openvla") == 4096
    assert estimate_feature_dim("smolvla") == 960
    assert estimate_feature_dim("pi0") == 2048
    assert estimate_feature_dim("bogus") == 0
    cfg = PolicyConfig(kind="toy", feature_dim=512)
    assert estimate_feature_dim("toy", cfg) == 512
