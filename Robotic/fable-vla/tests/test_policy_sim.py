"""Tests for ``SimVLAPolicy`` (MiniVLA proxy, checkpoint I/O, shared dense adapter)."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from fable.config import ModelConfig
from fable.deploy.api import AdapterVersion, ControlMode, Observation, RobotState, VLAPolicy
from fable.deploy.config import PolicyConfig
from fable.deploy.policy import AdapterTrainer, SimVLAPolicy, load_minivla_checkpoint

# A small but architecturally complete MiniVLA: 32x32 images, 4-step action chunks.
SMALL_MODEL = ModelConfig(
    image_size=32,
    vision_width=8,
    feat_dim=16,
    head_hidden=16,
    action_dim=3,
    chunk_size=4,
    lora_rank=4,
)


def make_obs(seed: int = 0, task_index: int = 1, size: int = 32) -> Observation:
    rng = np.random.default_rng(seed)
    image = rng.integers(0, 256, (size, size, 3), dtype=np.uint8)
    state = RobotState(
        timestamp_ns=10,
        joints=np.zeros(7),
        joint_velocity=np.zeros(7),
        joint_effort=np.zeros(7),
        eef_position=np.zeros(3),
        eef_rotation=np.eye(3),
        gripper=0.2,
    )
    return Observation(images={"wrist": image}, state=state, instruction="pick", task_index=task_index)


def make_policy(**kwargs) -> SimVLAPolicy:
    cfg = kwargs.pop("cfg", None) or PolicyConfig(kind="sim", chunk_size=SMALL_MODEL.chunk_size)
    model_cfg = kwargs.pop("model_cfg", SMALL_MODEL)
    return SimVLAPolicy(cfg, model_cfg=model_cfg, **kwargs)


# --------------------------------------------------------------------------------------
# Contract
# --------------------------------------------------------------------------------------
def test_sim_policy_contract():
    policy = make_policy()
    assert isinstance(policy, VLAPolicy)
    assert policy.name == "sim"
    assert policy.feature_dim == SMALL_MODEL.head_hidden + 1 == 17
    assert policy.action_dim == SMALL_MODEL.action_dim == 3
    assert policy.chunk_size == SMALL_MODEL.chunk_size == 4
    assert policy.action_space.mode is ControlMode.EEF_DELTA
    assert policy.action_space.dim == 3  # raw model layout [dx, dy, gripper] (planar)

    chunk = policy.act(make_obs())
    assert chunk.actions.shape == (4, 3) and chunk.actions.dtype == np.float32
    assert chunk.task_index == 1
    assert chunk.policy_latency_ms > 0.0
    features = policy.capture_features(make_obs())
    assert features.shape == (17,) and features.dtype == np.float32
    assert set(policy.adapter_state()) == {"head_out"}
    policy.close()
    with pytest.raises(RuntimeError, match="closed"):
        policy.act(make_obs())


def test_sim_capture_features_matches_head_input():
    policy = make_policy()
    obs = make_obs(2)
    captured = policy.capture_features(obs)
    images = policy._image_tensor(obs)
    slots = policy._slot_tensor(obs, -1)
    with torch.no_grad():
        expected = policy.model.features(images, slots)[0].numpy()
        actions, _ = policy.model(images, slots)
    assert np.allclose(captured, expected, atol=1e-6)
    # the adapted layer consumed exactly those features (MiniVLA's decoder has no bias)
    with torch.no_grad():
        head_out = torch.from_numpy(captured) @ policy.model.adapters["head_out"].effective_weight.T
    assert np.allclose(actions[0].reshape(-1).numpy(), head_out.numpy(), atol=1e-5)


def test_sim_task_index_selects_instruction_slot():
    policy = make_policy()
    obs = make_obs(task_index=2)
    assert policy.act(obs).task_index == 2
    assert policy.act(obs, task_index=0).task_index == 0
    assert policy._slot_tensor(obs, -1).item() == 2


# --------------------------------------------------------------------------------------
# Checkpoints (both saved formats)
# --------------------------------------------------------------------------------------
def test_sim_loads_pretrain_checkpoint(tmp_path):
    source = make_policy(seed=3)
    obs = make_obs(4)
    expected = source.act(obs).actions

    path = tmp_path / "pretrained.pt"
    torch.save(
        {
            "state_dict": {k: v.detach().cpu() for k, v in source.model.state_dict().items()},
            "model_cfg": dict(SMALL_MODEL.__dict__),
            "vocab_size": source.vocab_size,
        },
        path,
    )
    state, model_cfg, vocab = load_minivla_checkpoint(path)
    assert model_cfg.head_hidden == SMALL_MODEL.head_hidden and vocab == source.vocab_size
    assert len(state) == len(source.model.state_dict())

    restored = SimVLAPolicy(PolicyConfig(kind="sim", chunk_size=4, checkpoint=str(path)))
    assert restored.load_info["strict"] is True
    assert np.array_equal(restored.act(obs).actions, expected)

    raw_path = tmp_path / "raw.pt"
    torch.save({k: v.detach().cpu() for k, v in source.model.state_dict().items()}, raw_path)
    raw = SimVLAPolicy(
        PolicyConfig(kind="sim", chunk_size=4, checkpoint=str(raw_path)), model_cfg=SMALL_MODEL
    )
    assert np.array_equal(raw.act(obs).actions, expected)


def test_sim_missing_checkpoint_is_an_error(tmp_path):
    with pytest.raises(FileNotFoundError, match="checkpoint"):
        SimVLAPolicy(PolicyConfig(kind="sim", chunk_size=4, checkpoint=str(tmp_path / "nope.pt")))


# --------------------------------------------------------------------------------------
# Adapter export / load (aliases the live MiniVLA delta)
# --------------------------------------------------------------------------------------
def test_sim_adapter_export_load_mutates_live_model():
    policy = make_policy()
    zero = policy.export_adapter()
    assert zero.state["head_out"].shape == (12, 17)  # (chunk*action_dim, head_hidden+1)
    assert np.count_nonzero(zero.state["head_out"]) == 0

    trained = AdapterVersion(
        version=5,
        task_index=1,
        created_ns=123,
        state={"head_out": np.full((12, 17), 0.01, dtype=np.float32)},
    )
    policy.load_adapter(trained)
    assert policy.adapter_version == 5
    live = policy.model.adapters["head_out"].delta.detach().numpy()
    assert np.allclose(live, 0.01)  # shared parameter: the live MiniVLA head moved
    assert np.allclose(policy.adapter_state()["head_out"], 0.01)

    policy.load_adapter(zero)
    assert np.count_nonzero(policy.model.adapters["head_out"].delta.detach().numpy()) == 0


def test_sim_adapter_trainer_commits_into_the_model():
    policy = make_policy()
    rng = np.random.default_rng(0)
    observations = [make_obs(seed=i) for i in range(5)]
    features = np.stack([policy.capture_features(obs) for obs in observations]).astype(np.float32)
    targets = (features @ rng.normal(size=(17, 12)).astype(np.float32)).astype(np.float32)
    trainer = AdapterTrainer.from_policy(policy, lr=0.05)
    assert trainer.layer_names == ["head_out"]  # only the theory-exact layer
    assert trainer.expected_target_dim == 12
    loss0 = trainer.loss_on(features, targets)
    for _ in range(6):
        result = trainer.step(features, targets)
        assert np.count_nonzero(policy.adapter_state()["head_out"]) == 0 or trainer.pending is not None
        trainer.commit(result)
    assert trainer.loss_on(features, targets) < 0.9 * loss0
    assert np.count_nonzero(policy.model.adapters["head_out"].delta.detach().numpy()) > 0


def test_sim_head_scope_exports_both_layers():
    model_cfg = ModelConfig(
        image_size=32,
        vision_width=8,
        feat_dim=16,
        head_hidden=16,
        action_dim=3,
        chunk_size=4,
        lora_rank=4,
        lora_scope="head",
    )
    policy = make_policy(model_cfg=model_cfg)
    assert set(policy.adapter_state()) == {"head_out", "head_fusion"}
    assert policy.trainable_layer_names == ["head_out"]
    assert policy.adapted_layer == "head_out"  # declared theory-exact layer
    version = policy.export_adapter()
    assert set(version.state) == {"head_out", "head_fusion"}
    assert version.state["head_fusion"].shape == (16, 32)  # fusion: 2*feat_dim -> head_hidden
    trainer = AdapterTrainer.from_policy(policy)
    assert trainer.feature_dim == 17  # trains head_out only
