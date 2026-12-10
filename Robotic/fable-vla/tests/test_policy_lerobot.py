"""Tests for the LeRobot adapter mapping, using a fake policy object (no ``lerobot``)."""

from __future__ import annotations

import importlib.util

import numpy as np
import pytest
import torch
import torch.nn as nn

from fable.deploy.api import AdapterVersion, Observation, RobotState, VLAPolicy
from fable.deploy.config import PolicyConfig
from fable.deploy.policy import AdapterTrainer, LeRobotVLAPolicy
from fable.deploy.policy.base import DenseDeltaLinear

IN_FEATURES = 12
ACTION_DIM = 7


class _FakeModel(nn.Module):
    def __init__(self, in_features: int = IN_FEATURES, action_dim: int = ACTION_DIM) -> None:
        super().__init__()
        self.in_features = in_features
        self.action_out_proj = nn.Linear(in_features, action_dim)


class FakeLeRobotPolicy:
    """Plain-object stand-in for a LeRobot ``PreTrainedPolicy`` (not an nn.Module)."""

    def __init__(self) -> None:
        self.model = _FakeModel()

    def head_input(self) -> torch.Tensor:
        return torch.linspace(0.1, 1.2, self.model.in_features).unsqueeze(0)

    def select_action(self, batch: dict) -> torch.Tensor:
        return self.model.action_out_proj(self.head_input())


class FakeChunkPolicy(FakeLeRobotPolicy):
    """Policy that returns a full chunk with distinct rows."""

    def __init__(self, horizon: int = 4) -> None:
        super().__init__()
        self.horizon = horizon

    def predict_action_chunk(self, batch: dict) -> torch.Tensor:
        out = self.model.action_out_proj(self.head_input())  # (1, action_dim)
        return out.unsqueeze(0).expand(1, self.horizon, -1)


class FakeFlowPolicy(FakeLeRobotPolicy):
    """Flow-matching style: the head runs several denoising steps per chunk."""

    def predict_action_chunk(self, batch: dict) -> torch.Tensor:
        out = None
        for scale in (1.0, 2.0):
            out = self.model.action_out_proj(torch.full((1, self.model.in_features), scale))
        assert out is not None
        return out.unsqueeze(0)


def make_obs(seed: int = 0) -> Observation:
    rng = np.random.default_rng(seed)
    state = RobotState(
        timestamp_ns=3,
        joints=np.arange(7, dtype=np.float64) * 0.1,
        joint_velocity=np.zeros(7),
        joint_effort=np.zeros(7),
        eef_position=np.zeros(3),
        eef_rotation=np.eye(3),
        gripper=0.75,
    )
    return Observation(
        images={
            "wrist": rng.integers(0, 256, (8, 8, 3), dtype=np.uint8),
            "scene": np.full((8, 8, 3), 128, dtype=np.uint8),
        },
        state=state,
        instruction="stack the blocks",
    )


def make_policy(policy=None, **kwargs) -> LeRobotVLAPolicy:
    cfg = kwargs.pop("cfg", None) or PolicyConfig(kind="lerobot", action_dim=ACTION_DIM, chunk_size=4)
    return LeRobotVLAPolicy(cfg, policy=policy if policy is not None else FakeLeRobotPolicy(), **kwargs)


# --------------------------------------------------------------------------------------
# Mapping
# --------------------------------------------------------------------------------------
def test_lerobot_contract_and_head_replacement():
    fake = FakeLeRobotPolicy()
    base_weight = fake.model.action_out_proj.weight.detach().clone()
    policy = make_policy(fake)
    assert isinstance(policy, VLAPolicy)
    assert policy.feature_dim == IN_FEATURES and policy.action_dim == ACTION_DIM
    assert policy.head_path == "model.action_out_proj"
    assert isinstance(fake.model.action_out_proj, DenseDeltaLinear)
    assert torch.equal(fake.model.action_out_proj.base.weight, base_weight)

    chunk = policy.act(make_obs())
    assert chunk.actions.shape == (4, ACTION_DIM) and chunk.actions.dtype == np.float32
    assert chunk.policy_latency_ms > 0.0
    assert policy.export_adapter().state["head_out"].shape == (ACTION_DIM, IN_FEATURES)


def test_lerobot_batch_layout():
    policy = make_policy()
    obs = make_obs()
    batch = policy._build_batch(obs)
    assert set(batch) == {"observation.images.wrist", "observation.images.scene", "observation.state", "task"}
    wrist = batch["observation.images.wrist"]
    assert wrist.shape == (1, 3, 8, 8) and wrist.dtype == torch.float32
    assert 0.0 <= float(wrist.min()) and float(wrist.max()) <= 1.0
    assert np.allclose(wrist[0].permute(1, 2, 0).numpy(), obs.images["wrist"].astype(np.float32) / 255.0)
    state = batch["observation.state"]
    assert state.shape == (1, 8) and state.dtype == torch.float32
    assert state[0, -1] == pytest.approx(0.75) and state[0, 0] == pytest.approx(0.0)
    assert batch["task"] == ["stack the blocks"]


def test_lerobot_select_action_is_repeated_to_chunk_size():
    fake = FakeLeRobotPolicy()
    policy = make_policy(fake, cfg=PolicyConfig(kind="lerobot", action_dim=ACTION_DIM, chunk_size=5))
    chunk = policy.act(make_obs())
    assert chunk.actions.shape == (5, ACTION_DIM)
    assert np.allclose(chunk.actions, chunk.actions[0])  # single action held


def test_lerobot_predict_action_chunk_is_used_and_fitted():
    fake = FakeChunkPolicy(horizon=3)
    policy = make_policy(fake)
    chunk = policy.act(make_obs())
    assert chunk.actions.shape == (4, ACTION_DIM)  # 3 returned -> last held
    assert np.allclose(chunk.actions[2], chunk.actions[3])

    long_policy = make_policy(FakeChunkPolicy(horizon=6))
    assert long_policy.act(make_obs()).actions.shape == (4, ACTION_DIM)  # truncated


# --------------------------------------------------------------------------------------
# Feature capture (forward pre-hook)
# --------------------------------------------------------------------------------------
def test_lerobot_capture_features_uses_head_input_hook():
    policy = make_policy()
    features = policy.capture_features(make_obs())
    assert features.shape == (IN_FEATURES,) and features.dtype == np.float32
    expected = np.linspace(0.1, 1.2, IN_FEATURES).astype(np.float32)
    assert np.allclose(features, expected)  # exact tensor the fake fed to the head
    # and it is the exact tensor the head consumed: loading a delta shifts act()
    before = policy.act(make_obs()).actions
    delta = np.full((ACTION_DIM, IN_FEATURES), 0.25, dtype=np.float32)
    policy.load_adapter(AdapterVersion(version=2, task_index=0, created_ns=0, state={"head_out": delta}))
    after = policy.act(make_obs()).actions
    assert not np.allclose(before, after)


def test_lerobot_capture_features_picks_last_denoising_step():
    policy = make_policy(FakeFlowPolicy())
    features_last = policy.capture_features(make_obs())
    assert np.allclose(features_last, 2.0)  # last head input (scale=2)
    first_policy = make_policy(FakeFlowPolicy(), feature_capture="first")
    assert np.allclose(first_policy.capture_features(make_obs()), 1.0)
    mean_policy = make_policy(FakeFlowPolicy(), feature_capture="mean")
    assert np.allclose(mean_policy.capture_features(make_obs()), 1.5)


def test_lerobot_capture_features_requires_head_execution():
    class HeadlessPolicy:
        def __init__(self) -> None:
            self.model = _FakeModel()

        def select_action(self, batch: dict) -> torch.Tensor:
            return torch.zeros(1, ACTION_DIM)  # never calls the head

    policy = make_policy(HeadlessPolicy())
    with pytest.raises(RuntimeError, match="not executed"):
        policy.capture_features(make_obs())


# --------------------------------------------------------------------------------------
# Errors / guards
# --------------------------------------------------------------------------------------
def test_lerobot_head_must_exist_and_be_linear():
    class NoHeadPolicy:
        def __init__(self) -> None:
            self.model = nn.Linear(3, 3)

        def select_action(self, batch: dict) -> torch.Tensor:
            return torch.zeros(1, ACTION_DIM)

    with pytest.raises(ValueError, match="adapter_layers"):
        make_policy(NoHeadPolicy())

    class NonLinearHeadPolicy:
        def __init__(self) -> None:
            self.model = nn.Module()
            self.model.action_out_proj = nn.Sequential(nn.Linear(IN_FEATURES, IN_FEATURES))

        def select_action(self, batch: dict) -> torch.Tensor:
            return torch.zeros(1, ACTION_DIM)

    with pytest.raises(TypeError, match="not nn.Linear"):
        make_policy(NonLinearHeadPolicy())


def test_lerobot_explicit_adapter_layers_override():
    class CustomPolicy(FakeLeRobotPolicy):
        def __init__(self) -> None:
            super().__init__()
            self.custom_readout = nn.Linear(IN_FEATURES, ACTION_DIM)

        def select_action(self, batch: dict) -> torch.Tensor:
            return self.custom_readout(torch.zeros(1, IN_FEATURES))

    policy = make_policy(
        CustomPolicy(),
        cfg=PolicyConfig(
            kind="lerobot",
            action_dim=ACTION_DIM,
            chunk_size=4,
            adapter_layers=["custom_readout"],
        ),
    )
    assert policy.head_path == "custom_readout"
    assert policy.act(make_obs()).actions.shape == (4, ACTION_DIM)


def test_lerobot_lazy_import_needs_lerobot():
    if importlib.util.find_spec("lerobot") is not None:  # pragma: no cover
        pytest.skip("lerobot installed; the lazy-import error path is not exercised")
    with pytest.raises(ImportError, match="lerobot"):
        LeRobotVLAPolicy(PolicyConfig(kind="lerobot", action_dim=ACTION_DIM, chunk_size=4))


# --------------------------------------------------------------------------------------
# Adapter trainer
# --------------------------------------------------------------------------------------
def test_lerobot_adapter_trainer():
    policy = make_policy()
    features = np.stack([policy.capture_features(make_obs(i)) for i in range(4)]).astype(np.float32)
    rng = np.random.default_rng(0)
    targets = rng.normal(size=(4, ACTION_DIM)).astype(np.float32)  # single-step head: m == action_dim
    trainer = AdapterTrainer.from_policy(policy, lr=0.05)
    assert trainer.feature_dim == IN_FEATURES and trainer.expected_target_dim == ACTION_DIM
    loss0 = trainer.loss_on(features, targets)
    for _ in range(5):
        trainer.commit(trainer.step(features, targets))
    assert trainer.loss_on(features, targets) < loss0
    assert np.count_nonzero(policy.adapter_state()["head_out"]) > 0
