"""Tests for OpenVLA specifics: 256-bin detokenisation and the OFT L1-head adapter."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
import torch
import torch.nn as nn

from fable.deploy.api import Observation, RobotState
from fable.deploy.config import PolicyConfig
from fable.deploy.policy import (
    ACTION_BINS,
    OPENVLA_ACTION_DIM,
    OpenVLAPolicy,
    detokenise_actions,
    normalise_actions,
    resolve_q01_q99,
    unnormalise_actions,
)
from fable.deploy.policy.base import DenseDeltaLinear

HIDDEN = 16
CHUNK = 2


# --------------------------------------------------------------------------------------
# Detokenisation / unnormalisation math
# --------------------------------------------------------------------------------------
def test_bin_grid_endpoints():
    from fable.deploy.policy.openvla import bins_to_normalised

    normalised = bins_to_normalised(np.array([0, (ACTION_BINS - 1) // 2, ACTION_BINS - 1]))
    assert normalised[0] == pytest.approx(-1.0)
    assert normalised[-1] == pytest.approx(1.0)
    assert abs(normalised[1]) < 0.01  # bin 127 -> -4e-3


def test_detokenise_integer_bins_shape_and_bounds():
    bins = np.array([[0, 255, 128, 0, 255, 128, 64], [255, 0, 1, 2, 3, 4, 5]], dtype=np.int64)
    actions = detokenise_actions(bins)
    assert actions.shape == (2, OPENVLA_ACTION_DIM) and actions.dtype == np.float32
    assert actions[0, 0] == pytest.approx(-1.0) and actions[0, 1] == pytest.approx(1.0)
    assert np.all(actions >= -1.0) and np.all(actions <= 1.0)


def test_detokenise_logits_argmax_matches_bins():
    rng = np.random.default_rng(0)
    bins = rng.integers(0, ACTION_BINS, size=(3, OPENVLA_ACTION_DIM))
    logits = np.full((3, OPENVLA_ACTION_DIM, ACTION_BINS), -10.0, dtype=np.float32)
    for i in range(3):
        for j in range(OPENVLA_ACTION_DIM):
            logits[i, j, bins[i, j]] = 10.0
    assert np.allclose(detokenise_actions(logits), detokenise_actions(bins))
    # torch tensors work too
    assert np.allclose(detokenise_actions(torch.from_numpy(logits)), detokenise_actions(bins))


def test_detokenise_rejects_bad_inputs():
    with pytest.raises(ValueError, match="action dimensions"):
        detokenise_actions(np.zeros((2, 3), dtype=np.int64))
    with pytest.raises(ValueError, match="bin indices"):
        detokenise_actions(np.full((2, OPENVLA_ACTION_DIM), 300, dtype=np.int64))
    with pytest.raises(ValueError, match="cannot interpret"):
        detokenise_actions(
            np.random.default_rng(0).normal(size=(2, OPENVLA_ACTION_DIM, 4)).astype(np.float32)
        )


def test_unnormalise_and_normalise_math():
    q01 = np.array([-1.0, 0.0, 0.5, -2.0, 0.0, 0.0, 0.0], dtype=np.float32)
    q99 = np.array([1.0, 2.0, 0.5, 2.0, 1.0, 1.0, 1.0], dtype=np.float32)
    stats = {"q01": q01, "q99": q99}
    normalised = np.array([-1.0, 0.0, 1.0, -1.0, 0.0, 1.0, 0.5], dtype=np.float32)
    actions = unnormalise_actions(normalised, stats)
    expected = 0.5 * (normalised + 1.0) * (q99 - q01) + q01
    assert np.allclose(actions, expected)
    assert actions[0] == pytest.approx(q01[0])  # -1 -> q01
    assert actions[1] == pytest.approx((q01[1] + q99[1]) / 2)  # 0 -> midpoint
    assert actions[2] == pytest.approx(q99[2])  # +1 -> q99
    # exact inverse
    rng = np.random.default_rng(1)
    physical = rng.uniform(q01, q99).astype(np.float32)
    recovered = unnormalise_actions(normalise_actions(physical, stats), stats)
    assert np.allclose(recovered, physical, atol=1e-6)


def test_resolve_q01_q99_forms():
    low = np.zeros(OPENVLA_ACTION_DIM, dtype=np.float32)
    high = np.ones(OPENVLA_ACTION_DIM, dtype=np.float32)
    for stats in (
        {"q01": low, "q99": high},
        (low, high),
        torch.tensor(low),
        SimpleNamespace(q01=low, q99=high),
    ):
        if isinstance(stats, torch.Tensor):  # not a valid stats object on its own
            continue
        got_low, got_high = resolve_q01_q99(stats)
        assert np.allclose(got_low, low) and np.allclose(got_high, high)
    with pytest.raises(TypeError, match="q01"):
        resolve_q01_q99(object())
    with pytest.raises(TypeError):
        resolve_q01_q99(None)


# --------------------------------------------------------------------------------------
# Fake OpenVLA-OFT / discrete models
# --------------------------------------------------------------------------------------
class _FakeOutput:
    def __init__(self, hidden: torch.Tensor) -> None:
        self.last_hidden_state = hidden


class FakeOFTModel(nn.Module):
    """Minimal OpenVLA-OFT stand-in: hidden 16, ``action_head.proj`` -> chunk*7."""

    def __init__(
        self, hidden: int = HIDDEN, chunk: int = CHUNK, action_dim: int = OPENVLA_ACTION_DIM
    ) -> None:
        super().__init__()
        self.config = SimpleNamespace(hidden_size=hidden, vocab_size=32000)
        self.embed = nn.Linear(3, hidden)
        self.action_head = nn.Module()
        self.action_head.proj = nn.Linear(hidden, chunk * action_dim)

    def forward(self, pixel_values: torch.Tensor, input_ids: torch.Tensor | None = None) -> _FakeOutput:
        batch = pixel_values.shape[0]
        hidden = self.embed(pixel_values.mean(dim=(2, 3)))[:, None, :].expand(batch, 3, -1)
        return _FakeOutput(hidden)


class FakeDiscreteModel(nn.Module):
    """Vanilla OpenVLA shape: a large lm_head over 256-bin action tokens."""

    def __init__(self, hidden: int = HIDDEN) -> None:
        super().__init__()
        self.config = SimpleNamespace(hidden_size=hidden, vocab_size=32000)
        self.embed = nn.Linear(3, hidden)
        self.lm_head = nn.Linear(hidden, 32000)

    def forward(self, pixel_values: torch.Tensor, input_ids: torch.Tensor | None = None) -> _FakeOutput:
        batch = pixel_values.shape[0]
        hidden = self.embed(pixel_values.mean(dim=(2, 3)))[:, None, :].expand(batch, 3, -1)
        return _FakeOutput(hidden)


def make_obs(seed: int = 0) -> Observation:
    rng = np.random.default_rng(seed)
    state = RobotState(
        timestamp_ns=1,
        joints=np.zeros(7),
        joint_velocity=np.zeros(7),
        joint_effort=np.zeros(7),
        eef_position=np.zeros(3),
        eef_rotation=np.eye(3),
    )
    return Observation(
        images={"wrist": rng.integers(0, 256, (12, 12, 3), dtype=np.uint8)},
        state=state,
        instruction="pick",
    )


def test_openvla_oft_head_is_wrapped():
    model = FakeOFTModel()
    cfg = PolicyConfig(kind="openvla", action_dim=OPENVLA_ACTION_DIM, chunk_size=CHUNK)
    policy = OpenVLAPolicy(cfg, backbone=model)
    assert policy.action_dim == OPENVLA_ACTION_DIM and policy.chunk_size == CHUNK
    assert policy.feature_dim == HIDDEN
    assert policy.head_path == "action_head.proj"
    assert isinstance(model.action_head.proj, DenseDeltaLinear)
    assert policy.fresh_head is False

    chunk = policy.act(make_obs())
    assert chunk.actions.shape == (CHUNK, OPENVLA_ACTION_DIM)
    features = policy.capture_features(make_obs())
    assert features.shape == (HIDDEN,)
    assert policy.export_adapter().state["head_out"].shape == (CHUNK * OPENVLA_ACTION_DIM, HIDDEN)
    # decode_logits applies the q01/q99 unnormalisation for evaluation
    logits = np.zeros((1, OPENVLA_ACTION_DIM, ACTION_BINS), dtype=np.float32)
    logits[:, :, 0] = 10.0
    assert np.allclose(policy.decode_logits(logits)[0], -1.0)


def test_openvla_rejects_wrong_action_dim():
    with pytest.raises(ValueError, match="action dim"):
        OpenVLAPolicy(PolicyConfig(kind="openvla", action_dim=4, chunk_size=CHUNK), backbone=FakeOFTModel())


def test_openvla_rejects_discrete_lm_head():
    with pytest.raises(NotImplementedError, match="OFT"):
        OpenVLAPolicy(
            PolicyConfig(kind="openvla", action_dim=OPENVLA_ACTION_DIM, chunk_size=CHUNK),
            backbone=FakeDiscreteModel(),
        )


def test_openvla_decode_logits_with_unnormalisation():
    model = FakeOFTModel()
    q01 = np.full(OPENVLA_ACTION_DIM, -0.5, dtype=np.float32)
    q99 = np.full(OPENVLA_ACTION_DIM, 0.5, dtype=np.float32)
    policy = OpenVLAPolicy(
        PolicyConfig(kind="openvla", action_dim=OPENVLA_ACTION_DIM, chunk_size=CHUNK),
        backbone=model,
        unnormalisation={"q01": q01, "q99": q99},
    )
    logits = np.zeros((OPENVLA_ACTION_DIM, ACTION_BINS), dtype=np.float32)
    logits[:, -1] = 10.0  # bin 255 -> +1 -> q99
    decoded = policy.decode_logits(logits)
    assert np.allclose(decoded, q99)
