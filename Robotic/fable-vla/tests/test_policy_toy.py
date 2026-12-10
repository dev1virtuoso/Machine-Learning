"""Tests for the synthetic ``ToyVLAPolicy`` (contract, determinism, d=4096 latency)."""

from __future__ import annotations

import time

import numpy as np
import pytest
import torch

from fable.deploy.api import AdapterVersion, ControlMode, Observation, RobotState, VLAPolicy
from fable.deploy.config import PolicyConfig
from fable.deploy.policy import AdapterTrainer, ToyVLAPolicy


def make_state() -> RobotState:
    return RobotState(
        timestamp_ns=1000,
        joints=np.zeros(7),
        joint_velocity=np.zeros(7),
        joint_effort=np.zeros(7),
        eef_position=np.zeros(3),
        eef_rotation=np.eye(3),
        gripper=0.4,
    )


def make_obs(seed: int = 0) -> Observation:
    rng = np.random.default_rng(seed)
    image = rng.integers(0, 256, (64, 64, 3), dtype=np.uint8)
    return Observation(images={"wrist": image}, state=make_state(), instruction="pick the cube", task_index=2)


def make_policy(**kwargs) -> ToyVLAPolicy:
    clock = kwargs.pop("clock", None)
    return ToyVLAPolicy(PolicyConfig(kind="toy", **kwargs), clock=clock)


# --------------------------------------------------------------------------------------
# Contract
# --------------------------------------------------------------------------------------
def test_toy_policy_contract():
    policy = make_policy()
    assert isinstance(policy, VLAPolicy)
    assert policy.name == "toy"
    assert policy.feature_dim == 64 and policy.action_dim == 4 and policy.chunk_size == 8
    assert policy.action_space.mode is ControlMode.EEF_DELTA and policy.action_space.dim == 4
    chunk = policy.act(make_obs())
    assert chunk.actions.shape == (8, 4) and chunk.actions.dtype == np.float32
    assert chunk.task_index == 2  # falls back to Observation.task_index
    assert chunk.adapter_version == 0
    assert chunk.policy_latency_ms > 0.0
    assert chunk.meta["feature_dim"] == 64
    assert policy.adapted_layer == "head_out"
    assert policy.effective_weights()["head_out"].shape == (32, 64)
    assert policy.base_weights()["head_out"].shape == (32, 64)
    features = policy.capture_features(make_obs())
    assert features.shape == (64,) and features.dtype == np.float32


def test_toy_policy_created_ns_uses_injected_clock():
    clock = lambda: 424242  # noqa: E731
    policy = make_policy(clock=clock)
    chunk = policy.act(make_obs())
    assert chunk.created_ns == 424242
    assert policy.export_adapter().created_ns == 424242


def test_toy_policy_deterministic_under_seed():
    a, b = make_policy(), make_policy()
    obs = make_obs(3)
    images, slots = _batch(a, obs)
    assert torch.equal(a.forward(images, slots)[0], b.forward(images, slots)[0])
    assert np.array_equal(a.act(obs).actions, b.act(obs).actions)
    c = ToyVLAPolicy(PolicyConfig(kind="toy"), seed=99)
    assert not np.array_equal(a.act(obs).actions, c.act(obs).actions)


def _batch(policy: ToyVLAPolicy, obs: Observation):
    return policy._image_tensor(obs), policy._slot_tensor(obs, -1)


def test_toy_features_are_exactly_the_head_input():
    policy = make_policy()
    obs = make_obs(1)
    images, slots = _batch(policy, obs)
    actions, h = policy.forward(images, slots, return_features=True)
    captured = policy.capture_features(obs)
    assert np.allclose(captured, h[0].detach().numpy(), atol=1e-6)
    # the head consumed exactly h: actions == h @ (W_base + D)^T + bias
    expected = torch.nn.functional.linear(h, policy.head.effective_weight, policy.head.base.bias)
    assert torch.allclose(actions.reshape(1, -1), expected, atol=1e-5)


def test_toy_act_is_reentrant_and_only_moves_the_adapter():
    policy = make_policy()
    obs = make_obs(2)
    first = policy.act(obs)
    state_before = {k: v.copy() for k, v in policy.adapter_state().items()}
    second = policy.act(obs)
    assert np.array_equal(first.actions, second.actions)
    assert second.created_ns >= first.created_ns  # monotonic clock
    for name, value in policy.adapter_state().items():
        assert np.array_equal(value, state_before[name])
    assert policy.capture_features(obs).shape == (policy.feature_dim,)


# --------------------------------------------------------------------------------------
# d=4096: construction and forward cost
# --------------------------------------------------------------------------------------
def test_toy_d4096_construction_and_latency():
    start = time.perf_counter()
    policy = ToyVLAPolicy(PolicyConfig(kind="toy", feature_dim=4096, chunk_size=8, action_dim=4))
    build_s = time.perf_counter() - start
    assert build_s < 2.0, f"d=4096 construction took {build_s:.3f}s"

    obs = make_obs(0)
    policy.warmup(obs)
    timings = []
    for _ in range(3):
        chunk = policy.act(obs)
        timings.append(chunk.policy_latency_ms)
    assert chunk.actions.shape == (8, 4)
    mean_ms = float(np.mean(timings))
    assert mean_ms < 500.0, f"toy d=4096 forward took {mean_ms:.1f} ms"
    # adapter footprint for d=4096, m=32: 32*4096*4 bytes
    assert policy.adapters.nbytes() == 32 * 4096 * 4
    print(f"\n[toy d=4096] construct={build_s * 1000:.1f} ms  act={mean_ms:.2f} ms (mean of 3, CPU)")


# --------------------------------------------------------------------------------------
# Adapter export / load / training
# --------------------------------------------------------------------------------------
def test_toy_adapter_export_load_roundtrip():
    policy = make_policy()
    rng = np.random.default_rng(0)
    delta = rng.normal(0, 0.01, (32, 64)).astype(np.float32)
    policy.adapters["head_out"].set_delta(delta)
    version = policy.export_adapter()
    assert version.state["head_out"].shape == (32, 64)
    assert version.fingerprint == policy.adapters.fingerprint()
    reference = policy.act(make_obs()).actions

    other = make_policy()
    other.load_adapter(version)
    assert other.adapter_version == version.version
    assert np.allclose(other.adapter_state()["head_out"], delta, atol=1e-7)
    assert np.array_equal(other.act(make_obs()).actions, reference)

    policy.adapters["head_out"].reset()
    assert not np.array_equal(policy.act(make_obs()).actions, reference)
    policy.load_adapter(version)
    assert np.array_equal(policy.act(make_obs()).actions, reference)


def test_toy_adapter_version_override():
    policy = make_policy()
    version = policy.export_adapter(version=7, task_index=4, certificate_id="cert-x")
    assert isinstance(version, AdapterVersion)
    assert version.version == 7 and version.task_index == 4 and version.certificate_id == "cert-x"
    policy.load_adapter(version)
    assert policy.adapter_version == 7


def test_toy_trainer_reduces_loss_and_commits():
    policy = make_policy()
    rng = np.random.default_rng(0)
    observations = [make_obs(i) for i in range(6)]
    features = np.stack([policy.capture_features(obs) for obs in observations]).astype(np.float32)
    w_target = rng.normal(size=(32, 64)).astype(np.float32)
    targets = (features @ w_target.T).astype(np.float32)

    trainer = AdapterTrainer.from_policy(policy, lr=0.05)
    assert trainer.feature_dim == 64 and trainer.expected_target_dim == 32
    loss0 = trainer.loss_on(features, targets)
    for _ in range(8):
        trainer.commit(trainer.step(features, targets))
    loss1 = trainer.loss_on(features, targets)
    assert loss1 < 0.9 * loss0
    assert policy.adapter_state()["head_out"].shape == (32, 64)
    assert np.count_nonzero(policy.adapter_state()["head_out"]) > 0


def test_toy_warmup_and_close():
    policy = make_policy()
    assert policy.warmed_up is False
    policy.warmup(make_obs())
    assert policy.warmed_up is True
    policy.close()
    with pytest.raises(RuntimeError, match="closed"):
        policy.act(make_obs())
