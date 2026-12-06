"""Tests for config loading, overrides and validation."""

import pytest

from fable.config import ExperimentConfig


def test_defaults_are_consistent():
    cfg = ExperimentConfig().validate()
    assert cfg.model.image_size == cfg.data.image_size
    assert cfg.model.n_tasks == cfg.data.n_tasks
    assert cfg.scheduler.rank_ladder[0] <= cfg.model.lora_rank


def test_yaml_roundtrip(tmp_path):
    cfg = ExperimentConfig()
    cfg.name = "roundtrip"
    cfg.scheduler.anchor.lam = 0.33
    path = tmp_path / "cfg.yaml"
    cfg.save(path)
    loaded = ExperimentConfig.load(path)
    assert loaded.name == "roundtrip"
    assert loaded.scheduler.anchor.lam == pytest.approx(0.33)
    assert loaded.model.lora_rank == cfg.model.lora_rank
    assert loaded.to_dict() == cfg.to_dict()


def test_dotted_overrides():
    cfg = ExperimentConfig()
    cfg.apply_overrides(["train.epochs=3", "scheduler.anchor.enabled=false", "model.lora_rank=8"])
    assert cfg.train.epochs == 3
    assert cfg.scheduler.anchor.enabled is False
    assert cfg.model.lora_rank == 8


def test_unknown_override_rejected():
    cfg = ExperimentConfig()
    with pytest.raises(AttributeError):
        cfg.apply_overrides(["train.not_a_field=1"])


def test_unknown_yaml_key_rejected(tmp_path):
    path = tmp_path / "bad.yaml"
    path.write_text("name: x\ntrain:\n  not_a_field: 1\n", encoding="utf-8")
    with pytest.raises(KeyError):
        ExperimentConfig.load(path)


def test_validate_clamps_rank_ladder():
    cfg = ExperimentConfig()
    cfg.model.lora_rank = 4
    cfg.scheduler.rank_ladder = [16, 8, 4, 2, 1]
    cfg.validate()
    assert cfg.scheduler.rank_ladder == [4, 2, 1]


def test_invalid_lora_scope():
    cfg = ExperimentConfig()
    cfg.model.lora_scope = "everything"
    with pytest.raises(ValueError):
        cfg.validate()
