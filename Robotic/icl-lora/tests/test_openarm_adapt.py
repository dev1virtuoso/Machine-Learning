"""Tests for demonstration collection, base-prior fitting, and adaptation."""

from __future__ import annotations

import numpy as np
import pytest

from icl_lora.openarm.demos import DemoDataset, fit_ridge_head

torch = pytest.importorskip("torch")

from icl_lora.openarm.adapt import (  # noqa: E402
    adapt_head,
    feature_config_for,
    fit_gd_lora_head,
    head_to_checkpoint,
    zero_adaptation,
)
from icl_lora.openarm.spec import load_arm  # noqa: E402
from icl_lora.openarm.tasks import get_task  # noqa: E402


@pytest.fixture(scope="module")
def spec():
    return load_arm("v2", "left")


def test_dataset_roundtrip_and_subset(tmp_path):
    rng = np.random.default_rng(0)
    dataset = DemoDataset(
        features=rng.normal(size=(100, 15)),
        actions=rng.normal(size=(100, 7)),
        task_key="joint_direct",
        task_kind="joint",
        n_episodes=4,
        meta={"seed": 1},
    )
    assert len(dataset) == 100
    subset = dataset.subset(10)
    assert len(subset) == 10
    assert subset.task_key == "joint_direct"
    stretched = dataset.subset(200)
    assert len(stretched) == 100
    path = dataset.save(tmp_path / "demo.npz")
    loaded = DemoDataset.load(path)
    assert np.allclose(loaded.features, dataset.features)
    assert np.allclose(loaded.actions, dataset.actions)
    assert loaded.n_episodes == 4


def test_fit_ridge_head_recovers_a_linear_map():
    rng = np.random.default_rng(0)
    true_head = rng.normal(size=(7, 15))
    features = rng.normal(size=(500, 15))
    actions = features @ true_head.T
    datasets = [
        DemoDataset(features=features[:250], actions=actions[:250], task_key="a", task_kind="joint", n_episodes=1),
        DemoDataset(features=features[250:], actions=actions[250:], task_key="b", task_kind="joint", n_episodes=1),
    ]
    fit = fit_ridge_head(datasets, ridge=1e-10)
    assert np.allclose(fit, true_head, atol=1e-6)
    with pytest.raises(ValueError):
        fit_ridge_head([])


def test_adapt_head_rrr_recovers_low_rank_target(spec):
    rng = np.random.default_rng(1)
    _task = get_task("joint_curl")
    w0 = rng.normal(size=(7, 15)) * 0.05
    true_delta = rng.normal(size=(7, 2)) @ rng.normal(size=(2, 15))
    features = rng.normal(size=(400, 15))
    actions = features @ (w0 + true_delta).T
    adapted = adapt_head(w0, features, actions, method="rrr", rank=2, ridge=1e-10)
    assert adapted.delta.shape == (7, 15)
    assert np.allclose(adapted.delta, true_delta, atol=1e-6)
    assert adapted.rank == 2
    assert adapted.adapter_bytes > 0
    assert adapt_head(w0, features, actions, rank=1).rank == 1


def test_adapt_head_full_is_the_least_squares_solution(spec):
    rng = np.random.default_rng(2)
    w0 = rng.normal(size=(7, 15)) * 0.1
    features = rng.normal(size=(60, 15))
    actions = features @ rng.normal(size=(7, 15)).T
    adapted = adapt_head(w0, features, actions, method="full", ridge=0.0)
    prediction = features @ adapted.effective.T
    residual = features @ adapted.effective.T - actions
    normal_equations = features.T @ residual
    assert np.allclose(normal_equations, 0.0, atol=1e-8)
    assert np.mean(residual**2) <= np.mean((prediction - actions) ** 2) + 1e-12


def test_zero_adaptation_is_the_base_head(spec):
    w0 = np.ones((7, 15)) * 0.01
    adapted = zero_adaptation(w0)
    assert np.allclose(adapted.effective, w0)
    assert adapted.rank == 0
    assert adapted.adapter_bytes == 0


def test_analytic_and_gd_lora_reach_the_same_predictions():
    """The closed-form rank-r optimum and Adam LoRA must agree on predictions."""
    pytest.importorskip("torch")
    rng = np.random.default_rng(4)
    w0 = rng.normal(size=(7, 15)) * 0.1
    features = rng.normal(size=(800, 15))
    actions = features @ rng.normal(size=(7, 15)).T + 0.01 * rng.normal(size=(800, 7))
    analytic = adapt_head(w0, features, actions, method="rrr", rank=2, ridge=1e-8)
    gradient = fit_gd_lora_head(w0, features, actions, rank=2, steps=800)
    a = features @ analytic.effective.T
    b = features @ gradient.effective.T
    assert np.mean((a - b) ** 2) < 1e-8
    assert analytic.diagnostics["train_mse_after"] == pytest.approx(
        gradient.diagnostics["train_mse_after"], rel=1e-5
    )


def test_feature_config_matches_task(spec):
    task = get_task("cart_fast")
    config = feature_config_for(task)
    assert config.kind == "cartesian"
    assert config.n_features == task.n_features
    assert np.allclose(config.error_scale, task.error_scale)


def test_head_to_checkpoint_is_compatible(spec):
    from icl_lora.deploy.checkpoint import check_compatibility

    task = get_task("joint_curl")
    rng = np.random.default_rng(5)
    w0 = rng.normal(size=(7, 15)) * 0.05
    features = rng.normal(size=(200, 15))
    actions = features @ rng.normal(size=(7, 15)).T
    adapted = adapt_head(w0, features, actions, method="rrr", rank=2)
    checkpoint = head_to_checkpoint(adapted, task, spec=spec, metrics={"ade": 0.01})
    ok, message = check_compatibility(checkpoint, spec)
    assert ok, message
    assert checkpoint.rank == 2
    assert np.allclose(checkpoint.effective_head, adapted.effective)


def test_demo_collection_from_simulator(spec):
    """End-to-end: collect demos and check the oracle head reproduces the data."""
    pytest.importorskip("mujoco")
    from icl_lora.openarm.controller import ControllerConfig
    from icl_lora.openarm.demos import collect_demos
    from icl_lora.openarm.env import OpenArmSim

    sim = OpenArmSim(spec, variant="effort", control_dt=0.01, physics_dt=0.002)
    task = get_task("joint_direct")
    dataset = collect_demos(
        sim,
        task,
        1,
        seed=0,
        duration=0.5,
        control_dt=0.01,
        action_noise=0.0,
        initial_state_noise=0.0,
        controller=ControllerConfig.default(spec, soft_start_time=0.0),
    )
    assert dataset.features.shape == (51, task.n_features)
    head = task.oracle_head()
    error = dataset.features @ head.T - dataset.actions
    assert np.max(np.abs(error)) < 1e-10
