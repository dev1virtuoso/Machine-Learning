"""Tests for the fine-tuning comparison loop and metric aggregation."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from icl_lora.vla.adapt import (
    STRATEGIES,
    AdaptConfig,
    aggregate_rows,
    evaluate_model,
    probe_loss,
    relative_improvements,
    run_adaptation,
    run_grid,
    select_demo_episodes,
    select_test_episodes,
)
from icl_lora.vla.data import VLADataConfig, generate_dataset
from icl_lora.vla.model import VLAModel, VLAModelConfig


def tiny_model_config() -> VLAModelConfig:
    return VLAModelConfig(
        d_model=32,
        n_heads=2,
        n_blocks=2,
        image_size=32,
        vision_channels=(8, 16),
        chunk=4,
    )


@pytest.fixture(scope="module")
def dataset():
    return generate_dataset(
        VLADataConfig(n_train=24, n_meta_val=12, n_heldout=24, n_heldout_demo=12, image_size=32, seed=6)
    )


@pytest.fixture(scope="module")
def model() -> VLAModel:
    torch.manual_seed(0)
    return VLAModel(tiny_model_config())


def tiny_adapt_config(**overrides) -> AdaptConfig:
    base = dict(
        steps=6,
        batch_size=8,
        rank=4,
        n_demos=(2,),
        seeds=(0,),
        strategies=("pretrained", "zero", "gaussian", "analytic_output_only", "analytic_all", "head_only", "full_last_block"),
        probe_chunks=8,
        eval_chunks=8,
        eval_episodes=4,
        flow_steps_eval=3,
        eta_grid=(0.0, 0.5, 1.0),
        gaussian_scales=(0.0, 0.05),
        threads=2,
    )
    base.update(overrides)
    return AdaptConfig(**base)


def test_zero_lora_reduces_demo_loss(dataset, model):
    cfg = tiny_adapt_config()
    result = run_adaptation(model, dataset, strategy="zero", n_demos=2, seed=0, cfg=cfg)
    row = result["row"]
    assert len(result["curve"]) == cfg.steps + 1
    assert row["init_loss"] == pytest.approx(result["curve"][0])
    assert row["final_loss"] < row["init_loss"]
    assert row["n_demos"] == 2 and row["seed"] == 0
    assert row["trainable_params"] > 0
    assert 0.0 < row["param_fraction"] < 1.0
    assert np.isfinite(row["ade"]) and 0.0 <= row["success_rate"] <= 1.0


def test_pretrained_row_has_no_training(dataset, model):
    cfg = tiny_adapt_config()
    result = run_adaptation(model, dataset, strategy="pretrained", n_demos=0, seed=0, cfg=cfg)
    row = result["row"]
    assert len(result["curve"]) == 1
    assert row["trainable_params"] == 0
    assert row["final_loss"] == pytest.approx(row["init_loss"])
    assert row["steps_to_threshold"] is None or row["steps_to_threshold"] == 0


@pytest.mark.parametrize("strategy", ["gaussian", "analytic_output_only", "analytic_all", "head_only", "full_last_block"])
def test_all_strategies_run(dataset, model, strategy):
    cfg = tiny_adapt_config()
    result = run_adaptation(model, dataset, strategy=strategy, n_demos=2, seed=0, cfg=cfg)
    row = result["row"]
    assert row["strategy"] == strategy
    assert np.isfinite(row["final_loss"])
    assert np.isfinite(row["ade"])
    if strategy.startswith("analytic"):
        assert row["init_type"] in ("output_only", "gradient_all")
        assert row["init_loss"] <= row["zero_shot_probe_loss"] + 1e-9
    if strategy == "gaussian":
        assert row["gaussian_scale"] is not None


def test_analytic_all_extended_uses_more_steps(dataset, model):
    cfg = tiny_adapt_config(extended_factor=3)
    result = run_adaptation(
        model, dataset, strategy="analytic_all_extended", n_demos=2, seed=0, cfg=cfg
    )
    assert result["row"]["steps"] == cfg.steps * cfg.extended_factor
    assert len(result["curve"]) == cfg.steps * cfg.extended_factor + 1


def test_evaluate_model_metrics_are_bounded(dataset, model):
    cfg = tiny_adapt_config()
    episodes = select_test_episodes(dataset, 0, cap=6)
    metrics = evaluate_model(model, dataset, episodes, cfg)
    assert set(metrics) == {"ade", "pos_ade", "success_rate", "mean_final_distance"}
    assert metrics["ade"] >= 0.0
    assert 0.0 <= metrics["success_rate"] <= 1.0
    assert metrics["mean_final_distance"] >= 0.0


def test_probe_helpers(dataset, model):
    episodes = select_demo_episodes(dataset, 2, 0)
    assert len(episodes) == 2
    from icl_lora.vla.adapt import make_probe_batch

    probe = make_probe_batch(dataset, episodes, max_chunks=8, seed=0)
    assert probe["obs"].shape[0] <= 8
    value = probe_loss(model, probe, seed=0)
    assert np.isfinite(value)


def test_run_grid_and_aggregation(dataset, model):
    cfg = tiny_adapt_config(
        n_demos=(2, 4),
        seeds=(0, 1),
        strategies=("zero", "analytic_all", "head_only"),
    )
    grid = run_grid(model, dataset, cfg, verbose=False)
    assert grid["n_runs"] == 2 * 2 * 3
    assert len(grid["rows"]) == 12
    assert len(grid["curves"]) == 12

    aggregates = aggregate_rows(grid["rows"])
    assert set(aggregates) == {"zero", "analytic_all", "head_only"}
    entry = aggregates["zero"]["2"]
    assert entry["final_loss"]["n"] == 2
    assert entry["ade"]["mean"] >= 0.0
    improvements = relative_improvements(aggregates, baseline="zero")
    assert "analytic_all" in improvements
    assert "2" in improvements["analytic_all"]
    assert "final_loss_reduction_pct" in improvements["analytic_all"]["2"]


def test_unknown_strategy_is_rejected(dataset, model):
    with pytest.raises(ValueError):
        AdaptConfig(strategies=("not_a_strategy",))
    with pytest.raises(KeyError):
        AdaptConfig.from_dict({"unknown_field": 1})
    assert set(STRATEGIES) >= {"zero", "gaussian", "analytic_all"}
