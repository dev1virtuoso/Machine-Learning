"""Tests for ``HFVLAPolicy`` against an injected tiny fake backbone (no transformers)."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from fable.deploy.api import AdapterVersion, Observation, RobotState, VLAPolicy
from fable.deploy.config import PolicyConfig
from fable.deploy.policy import AdapterTrainer, HFVLAPolicy
from fable.deploy.policy.base import DenseDeltaLinear
from fable.deploy.policy.hf import hidden_size_of, resolve_device, resolve_dtype

HIDDEN = 24


class FakeOutput:
    def __init__(self, hidden: torch.Tensor) -> None:
        self.last_hidden_state = hidden


class FakeBackbone(nn.Module):
    """Tiny stand-in for a HF VLM: ``config.hidden_size`` + ``last_hidden_state``."""

    def __init__(self, hidden: int = HIDDEN, seq: int = 3, action_head_out: int = 0) -> None:
        super().__init__()
        self.config = SimpleNamespace(hidden_size=hidden, vocab_size=128)
        self.seq = seq
        self.embed = nn.Linear(3, hidden)
        if action_head_out:
            self.action_out_proj = nn.Linear(hidden, action_head_out)

    def forward(self, pixel_values: torch.Tensor, input_ids: torch.Tensor | None = None) -> FakeOutput:
        batch = pixel_values.shape[0]
        hidden = self.embed(pixel_values.mean(dim=(2, 3)))[:, None, :].expand(batch, self.seq, -1)
        return FakeOutput(hidden)


def make_obs(seed: int = 0) -> Observation:
    rng = np.random.default_rng(seed)
    image = rng.integers(0, 256, (16, 16, 3), dtype=np.uint8)
    state = RobotState(
        timestamp_ns=7,
        joints=np.zeros(7),
        joint_velocity=np.zeros(7),
        joint_effort=np.zeros(7),
        eef_position=np.zeros(3),
        eef_rotation=np.eye(3),
        gripper=0.3,
    )
    return Observation(images={"wrist": image}, state=state, instruction="pick the red cube", task_index=0)


def make_cfg(**kwargs) -> PolicyConfig:
    defaults = dict(kind="hf", feature_dim=HIDDEN, action_dim=4, chunk_size=8)
    defaults.update(kwargs)
    return PolicyConfig(**defaults)


# --------------------------------------------------------------------------------------
# Fresh head path
# --------------------------------------------------------------------------------------
def test_hf_fresh_head_contract():
    backbone = FakeBackbone()
    policy = HFVLAPolicy(make_cfg(), backbone=backbone)
    assert isinstance(policy, VLAPolicy)
    assert policy.feature_dim == HIDDEN and policy.action_dim == 4 and policy.chunk_size == 8
    assert policy.fresh_head is True
    assert policy.head_path == "head_out"

    chunk = policy.act(make_obs())
    assert chunk.actions.shape == (8, 4) and chunk.actions.dtype == np.float32
    assert np.all(np.abs(chunk.actions) <= 1.0)  # tanh-bounded while untrained
    features = policy.capture_features(make_obs())
    assert features.shape == (HIDDEN,)

    # the head consumed exactly the captured features
    with torch.no_grad():
        head_out = torch.tanh(policy._head(torch.from_numpy(features).unsqueeze(0)))
    assert np.allclose(head_out[0].numpy(), chunk.actions.reshape(-1), atol=1e-6)
    version = policy.export_adapter()
    assert version.state["head_out"].shape == (8 * 4, HIDDEN)
    policy.close()
    with pytest.raises(RuntimeError, match="closed"):
        policy.act(make_obs())


def test_hf_fresh_head_is_seed_deterministic():
    backbone = FakeBackbone()
    a = HFVLAPolicy(make_cfg(), backbone=backbone, seed=5)
    b = HFVLAPolicy(make_cfg(), backbone=backbone, seed=5)
    obs = make_obs(2)
    assert np.array_equal(a.act(obs).actions, b.act(obs).actions)


# --------------------------------------------------------------------------------------
# Natural-head path (wrapped in place)
# --------------------------------------------------------------------------------------
def test_hf_natural_head_is_wrapped_and_used():
    backbone = FakeBackbone(action_head_out=8 * 4)
    original_weight = backbone.action_out_proj.weight.detach().clone()
    policy = HFVLAPolicy(make_cfg(), backbone=backbone)
    assert policy.fresh_head is False
    assert policy.head_path == "action_out_proj"
    assert isinstance(backbone.action_out_proj, DenseDeltaLinear)
    assert torch.equal(backbone.action_out_proj.base.weight, original_weight)

    chunk = policy.act(make_obs())
    features = policy.capture_features(make_obs())
    with torch.no_grad():
        expected = F.linear(
            torch.from_numpy(features).unsqueeze(0),
            backbone.action_out_proj.effective_weight,
            backbone.action_out_proj.base.bias,
        )
    assert np.allclose(chunk.actions.reshape(-1), expected[0].numpy(), atol=1e-6)

    # a loaded dense delta changes the model's own readout
    delta = np.full((8 * 4, HIDDEN), 0.05, dtype=np.float32)
    policy.load_adapter(
        AdapterVersion(version=1, task_index=0, created_ns=0, state={"head_out": delta})
    )
    changed = policy.act(make_obs())
    assert not np.allclose(changed.actions, chunk.actions)


def test_hf_processor_path_is_used_when_given():
    calls: list[tuple] = []

    class FakeProcessor:
        def __call__(self, images=None, text=None, return_tensors=None):
            calls.append((np.asarray(images).shape, text, return_tensors))
            return {"pixel_values": torch.zeros(1, 3, 8, 8), "input_ids": torch.tensor([[1, 2, 3]])}

    policy = HFVLAPolicy(make_cfg(), backbone=FakeBackbone(), processor=FakeProcessor())
    chunk = policy.act(make_obs())
    assert chunk.actions.shape == (8, 4)
    assert calls and calls[0][0] == (16, 16, 3)
    assert calls[0][1] == "pick the red cube" and calls[0][2] == "pt"


# --------------------------------------------------------------------------------------
# Adapter export/load + trainer
# --------------------------------------------------------------------------------------
def test_hf_adapter_roundtrip_and_trainer():
    policy = HFVLAPolicy(make_cfg(), backbone=FakeBackbone())
    delta = np.random.default_rng(0).normal(0, 0.02, (32, HIDDEN)).astype(np.float32)
    version = AdapterVersion(version=4, task_index=1, created_ns=9, state={"head_out": delta})
    policy.load_adapter(version)
    assert policy.adapter_version == 4
    assert np.allclose(policy.adapter_state()["head_out"], delta, atol=1e-7)

    observations = [make_obs(i) for i in range(4)]
    features = np.stack([policy.capture_features(obs) for obs in observations]).astype(np.float32)
    targets = np.random.default_rng(1).normal(size=(4, 32)).astype(np.float32)
    trainer = AdapterTrainer.from_policy(policy, lr=0.02)
    assert trainer.feature_dim == HIDDEN and trainer.expected_target_dim == 32
    loss0 = trainer.loss_on(features, targets)
    for _ in range(5):
        trainer.commit(trainer.step(features, targets))
    assert trainer.loss_on(features, targets) < loss0
    assert "head_out" in policy.adapter_state()


# --------------------------------------------------------------------------------------
# Small helpers / guarded optional dependency
# --------------------------------------------------------------------------------------
def test_hidden_size_and_dtype_helpers():
    assert hidden_size_of(_wrap(SimpleNamespace(hidden_size=1234))) == 1234
    assert hidden_size_of(_wrap(SimpleNamespace(text_config=SimpleNamespace(hidden_size=2048)))) == 2048
    with pytest.raises(ValueError, match="hidden_size"):
        hidden_size_of(_wrap(SimpleNamespace()))
    assert resolve_dtype("bfloat16") is torch.bfloat16 and resolve_dtype("nonsense") is torch.float32
    assert resolve_device("cpu").type == "cpu"


def _wrap(config) -> nn.Module:
    module = nn.Linear(1, 1)
    module.config = config
    return module


def _transformers_available() -> bool:
    import importlib.util

    return importlib.util.find_spec("transformers") is not None


def test_hf_without_backbone_needs_transformers():
    if _transformers_available():  # pragma: no cover - transformers is absent here
        pytest.skip("transformers is installed; the lazy-import error path is not exercised")
    with pytest.raises(ImportError, match="transformers"):
        HFVLAPolicy(make_cfg(model_id="fake/model"))
