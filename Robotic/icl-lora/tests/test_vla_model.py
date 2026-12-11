"""Tests for the small VLA model and its flow-matching training utilities."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from icl_lora.vla.data import ChunkDataset, VLADataConfig, generate_dataset
from icl_lora.vla.model import (
    PretrainConfig,
    VLAModel,
    VLAModelConfig,
    flow_matching_loss,
    gather_chunks,
    make_flow_batch,
    timestep_embedding,
    train_flow_matching,
)


def tiny_model_config() -> VLAModelConfig:
    return VLAModelConfig(
        d_model=32,
        n_heads=2,
        n_blocks=2,
        image_size=32,
        vision_channels=(8, 16),
        chunk=4,
        action_dim=3,
    )


@pytest.fixture(scope="module")
def tiny_data():
    dataset = generate_dataset(
        VLADataConfig(n_train=24, n_meta_val=12, n_heldout=16, n_heldout_demo=8, image_size=32, seed=2)
    )
    return dataset


@pytest.fixture(scope="module")
def model() -> VLAModel:
    torch.manual_seed(0)
    return VLAModel(tiny_model_config())


def test_forward_shapes_and_parameter_count(model: VLAModel):
    b = 3
    obs = torch.rand(b, 3, 32, 32)
    tokens = torch.randint(0, 20, (b, 16))
    x_t = torch.randn(b, 4, 3)
    t = torch.rand(b)
    out = model(obs, tokens, x_t, t)
    assert out.shape == (b, 4, 3)
    prefix = model.encode(obs, tokens)
    assert prefix.shape == (b, 64 + 16, 32)
    counts = model.parameter_breakdown()
    assert counts["total"] == counts["vision"] + counts["text"] + counts["action_expert"]
    assert 50_000 < counts["total"] < 500_000


def test_backward_flows_to_all_components(model: VLAModel):
    b = 2
    obs = torch.rand(b, 3, 32, 32)
    tokens = torch.randint(0, 20, (b, 16))
    x_t = torch.randn(b, 4, 3)
    t = torch.rand(b)
    loss = (model(obs, tokens, x_t, t) ** 2).mean()
    loss.backward()
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            continue
        assert parameter.grad is not None, name
        assert torch.isfinite(parameter.grad).all(), name


def test_sampling_shapes_and_determinism(model: VLAModel):
    obs = torch.rand(4, 3, 32, 32)
    tokens = torch.randint(0, 20, (4, 16))
    noise = torch.randn(4, 4, 3, generator=torch.Generator().manual_seed(7))
    a = model.sample_actions(obs, tokens, n_steps=4, noise=noise)
    b = model.sample_actions(obs, tokens, n_steps=4, noise=noise)
    assert a.shape == (4, 4, 3)
    assert torch.allclose(a, b)
    assert torch.isfinite(a).all()


def test_timestep_embedding_is_bounded_and_distinct():
    t = torch.tensor([0.0, 0.25, 1.0])
    embedding = timestep_embedding(t, 16)
    assert embedding.shape == (3, 16)
    assert embedding.abs().max() <= 1.0 + 1e-6
    assert not torch.allclose(embedding[0], embedding[1])


def test_flow_batch_is_consistent():
    actions = torch.randn(5, 4, 3)
    batch = make_flow_batch(actions, generator=torch.Generator().manual_seed(0), n_times=2)
    assert batch["x_t"].shape == (10, 4, 3)
    assert batch["t"].shape == (10,)
    # Recover a0 from x_t and v: a0 = x_t - t * v
    recovered = batch["x_t"] - batch["t"][:, None, None] * batch["velocity"]
    assert torch.allclose(recovered, batch["actions"], atol=1e-6)


def test_save_load_roundtrip(tmp_path, model: VLAModel):
    path = tmp_path / "model.pt"
    model.save(path)
    loaded = VLAModel.load(path)
    obs = torch.rand(3, 3, 32, 32)
    tokens = torch.randint(0, 20, (3, 16))
    noise = torch.randn(3, 4, 3, generator=torch.Generator().manual_seed(11))
    assert torch.allclose(
        model.sample_actions(obs, tokens, n_steps=3, noise=noise),
        loaded.sample_actions(obs, tokens, n_steps=3, noise=noise),
        atol=1e-6,
    )
    assert loaded.config == model.config


def test_lora_target_modules_cover_action_expert_linears(model: VLAModel):
    import torch.nn as nn

    expected = [
        "action_expert.out",
        "action_expert.in_proj",
    ]
    names = model.lora_target_modules()
    assert set(expected).issubset(set(names))
    assert all(name.startswith("action_expert.") for name in names)
    linears = [
        name
        for name, module in model.action_expert.named_modules()
        if isinstance(module, nn.Linear)
    ]
    assert len(names) == len(linears)
    with_encoders = model.lora_target_modules(include_encoders=True)
    assert len(with_encoders) > len(names)


def test_flow_matching_loss_decreases_on_tiny_task(tiny_data, model: VLAModel):
    """Optimising a single fixed batch should memorise it (sanity check)."""
    torch.manual_seed(1)
    model = VLAModel(tiny_model_config())
    chunks = ChunkDataset(tiny_data, "train")
    batch = gather_chunks(chunks, np.arange(8))
    generator = torch.Generator().manual_seed(3)
    optimizer = torch.optim.Adam(model.parameters(), lr=5e-3)
    first, last = None, None
    for step in range(40):
        loss, _ = flow_matching_loss(
            model, batch["obs"], batch["tokens"], batch["action"], generator=generator
        )
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        if step == 0:
            first = float(loss.detach())
        last = float(loss.detach())
    assert first is not None and last is not None
    assert last < 0.8 * first, (first, last)


def test_pretrain_loop_runs_and_writes_history(tiny_data):
    torch.manual_seed(0)
    model = VLAModel(tiny_model_config())
    train = ChunkDataset(tiny_data, "train")
    val = ChunkDataset(tiny_data, "meta_val")
    history = train_flow_matching(
        model,
        train,
        val,
        PretrainConfig(steps=10, batch_size=8, eval_every=5, n_val_batches=2, threads=2),
        verbose=False,
    )
    assert len(history["train_loss"]) == 10
    assert history["val_steps"] == [5, 10]
    assert history["wall_clock_s"] > 0
    assert np.isfinite(history["final_val_loss"])


def test_pretrain_requires_positive_steps(tiny_data):
    model = VLAModel(tiny_model_config())
    with pytest.raises(ValueError):
        train_flow_matching(
            model,
            ChunkDataset(tiny_data, "train"),
            ChunkDataset(tiny_data, "meta_val"),
            PretrainConfig(steps=0),
            verbose=False,
        )
