"""Tests for the evaluation harness (paired oracle-path metrics)."""

from __future__ import annotations

import numpy as np
import pytest

from icl_lora.openarm.evaluation import (
    EvalConfig,
    aggregate,
    path_metrics,
    rank_capacity_analysis,
)
from icl_lora.openarm.spec import load_arm
from icl_lora.openarm.tasks import get_task


@pytest.fixture(scope="module")
def spec():
    return load_arm("v2", "left")


def _fake_result(q, p, q_ref, p_ref):
    from icl_lora.openarm.env import TrackingResult

    length = len(q)
    return TrackingResult(
        task_key="t",
        variant="effort",
        q=np.asarray(q, dtype=float),
        qd=np.zeros_like(np.asarray(q, dtype=float)),
        tau=np.zeros_like(np.asarray(q, dtype=float)),
        p_ee=np.asarray(p, dtype=float),
        q_ref=np.asarray(q_ref, dtype=float),
        p_ref=np.asarray(p_ref, dtype=float),
        actions=np.zeros((length, 1)),
        features=np.zeros((length, 2)),
        dt=0.01,
        metrics={},
    )


def test_path_metrics_zero_for_identical_rollouts():
    q = np.zeros((20, 7))
    p = np.zeros((20, 3))
    result = _fake_result(q, p, q, p)
    metrics = path_metrics(result, result)
    assert metrics["path_ade_joint"] == 0.0
    assert metrics["path_ade_ee"] == 0.0
    assert metrics["ref_ade_joint"] == 0.0


def test_path_metrics_detects_deviation():
    q = np.zeros((20, 7))
    oracle = _fake_result(q, np.zeros((20, 3)), q, np.zeros((20, 3)))
    q2 = q.copy()
    q2[:, 0] = 0.1
    p2 = np.zeros((20, 3))
    p2[:, 1] = 0.05
    policy = _fake_result(q2, p2, q, np.zeros((20, 3)))
    metrics = path_metrics(policy, oracle)
    assert metrics["path_ade_joint"] == pytest.approx(0.1)
    assert metrics["path_ade_ee"] == pytest.approx(0.05)
    assert not aggregate([metrics], get_task("joint_direct"))["success_rate"]


def test_aggregate_and_success_thresholds():
    rows = [
        {"path_ade_ee": 0.001, "path_ade_joint": 0.01},
        {"path_ade_ee": 0.002, "path_ade_joint": 0.02},
        {"path_ade_ee": 0.5, "path_ade_joint": 0.9},
    ]
    aggregated = aggregate(rows, get_task("joint_direct"))
    assert aggregated["path_ade_ee"] == pytest.approx(np.mean([0.001, 0.002, 0.5]))
    assert aggregated["success_rate"] == pytest.approx(2 / 3)
    assert aggregated["n_episodes"] == 3


def test_eval_episodes_include_initial_offset(spec):
    episodes = EvalConfig(n_episodes=4, initial_offset_std=0.1, initial_offset_max=0.2).episodes(spec)
    assert len(episodes) == 4
    for episode in episodes:
        offset = np.linalg.norm(episode.initial_q - episode.reference.q[0])
        assert 0 < offset <= 0.2 + 1e-9
        assert spec.within_limits(episode.initial_q).all()


def test_rank_capacity_analysis():
    delta = np.diag([3.0, 2.0, 1.0, 0.0, 0.0])
    rows = rank_capacity_analysis(delta, [1, 2, 5])
    assert rows[0]["rank"] == 1
    assert rows[-1]["captured_energy"] == pytest.approx(1.0)
    assert rows[0]["relative_error"] > rows[1]["relative_error"]
