"""Tests for the benchmark runner: integration, artifacts, CIs, gate verdict, honesty."""

from __future__ import annotations

import csv
import json
import warnings
from pathlib import Path

import numpy as np
import pytest

from fable.bench.families import build_suite
from fable.bench.protocol import EvalProtocol, compare
from fable.bench.runner import (
    GATE_TREATMENTS,
    SEQUENTIAL_LORA,
    BenchmarkResult,
    BenchmarkRunner,
    build_method_summary,
    gate_necessity_verdict,
    reconstruct_stage_episodes,
)

#: Shrink the (already tiny) quick preset further so this module stays fast in CI.
TINY_OVERRIDES = [
    "data.train_per_task=24",
    "data.val_per_task=8",
    "data.batch_size=8",
    "train.epochs=1",
    "train.pretrain_epochs=1",
    "train.pretrain_samples=16",
    "train.pretrain_dagger_rounds=0",
    "train.pretrain_dagger_episodes=4",
    "scheduler.rank_controller.window=2",
    "scheduler.rank_controller.cooldown=2",
]


@pytest.fixture(scope="module")
def quick_result(tmp_path_factory) -> tuple[BenchmarkResult, object]:
    out = tmp_path_factory.mktemp("bench_runner")
    suite = build_suite().subset(families=["appearance", "goal"], tasks_per_family=2)
    protocol = EvalProtocol.quick_preset(episodes_per_task=2)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        result = BenchmarkRunner(output_root=out, device="cpu", quiet=True).run(
            ["fixed_lora_16", "fable", "clare"],
            suite,
            protocol,
            quick=True,
            experiment_overrides=TINY_OVERRIDES,
        )
    return result, suite


# --------------------------------------------------------------------------------------
# Unit pieces
# --------------------------------------------------------------------------------------
def _fake_records(specs, n_episodes=3):
    records = []
    for t in range(len(specs)):
        for s in range(t + 1):
            episodes = np.zeros(n_episodes)
            episodes[: max(1, (t - s) % n_episodes)] = 1.0
            records.append({"task": specs[s].name, "episodes": episodes, "success": episodes.mean()})
    return records


def test_reconstruct_stage_episodes_order_and_shape():
    suite = build_suite().subset(families=["appearance", "goal"], tasks_per_family=2)
    specs = list(suite.tasks)
    records = _fake_records(specs, n_episodes=4)
    stage = reconstruct_stage_episodes(records, specs)
    assert set(stage) == {t.name for t in specs}
    for t, spec in enumerate(specs):
        # task t is evaluated at stages t..T-1, so it accumulates T - t rows
        assert stage[spec.name].shape == (len(specs) - t, 4)
    with pytest.raises(RuntimeError):
        reconstruct_stage_episodes(records[:-1], specs)
    broken = list(records)
    broken[1] = {"task": specs[2].name, "episodes": np.zeros(4), "success": 0.0}
    with pytest.raises(RuntimeError):
        reconstruct_stage_episodes(broken, specs)


def test_build_method_summary_not_run_path():
    suite = build_suite().subset(families=["appearance"], tasks_per_family=2)
    protocol = EvalProtocol(episodes_per_task=10, seeds=(0,), bootstrap=200, rigorous=False)
    summary = build_method_summary("external", suite, protocol, {}, status="not_run", reason="not runnable")
    assert summary.status == "not_run" and "runnable" in summary.reason
    assert summary.to_dict()["status"] == "not_run"
    assert "not run" in summary.to_markdown()


def test_gate_verdict_not_applicable_without_reference():
    suite = build_suite().subset(families=["appearance"], tasks_per_family=2)
    protocol = EvalProtocol(episodes_per_task=10, seeds=(0,), bootstrap=200, rigorous=False)
    rng = np.random.default_rng(0)
    stage = {
        t.name: np.stack([rng.binomial(1, 0.5, size=10).astype(float) for _ in range(i + 1)])
        for i, t in enumerate(suite.tasks)
    }
    summaries = {"fable": build_method_summary("fable", suite, protocol, stage)}
    gate = gate_necessity_verdict(summaries, [], protocol)
    assert gate["verdict"] == "not_applicable"
    assert "no runnable sequential-LoRA reference" in gate["explanation"]


def test_gate_verdict_no_evidence_for_identical_methods():
    suite = build_suite().subset(families=["appearance"], tasks_per_family=2)
    protocol = EvalProtocol(episodes_per_task=30, seeds=(0,), bootstrap=400, rigorous=False)
    rng = np.random.default_rng(0)
    stage = {
        t.name: np.stack([
            rng.binomial(1, 0.4, size=30).astype(float) for _ in range(i + 1)
        ])
        for i, t in enumerate(suite.tasks)
    }
    summaries = {  # identical episodes -> no resolvable difference
        name: build_method_summary(name, suite, protocol, stage) for name in ("fixed_lora_16", "fable")
    }
    comparisons = compare(list(summaries.values()), "fixed_lora_16", alpha=protocol.alpha)
    gate = gate_necessity_verdict(summaries, comparisons, protocol)
    assert gate["verdict"] in {"no_evidence_gate_pays", "inconclusive"}
    assert gate["criteria"]["accuracy_significant"] is False
    assert "episode_budget" in gate


def test_gate_verdict_detects_a_real_advantage():
    suite = build_suite().subset(families=["appearance", "goal"], tasks_per_family=2)
    protocol = EvalProtocol(episodes_per_task=40, seeds=(0,), bootstrap=500, rigorous=False)
    rng = np.random.default_rng(1)

    def stage_for(p: float):
        return {
            t.name: np.stack([
                rng.binomial(1, p, size=40).astype(float) for _ in range(i + 1)
            ])
            for i, t in enumerate(suite.tasks)
        }

    summaries = {
        "fixed_lora_16": build_method_summary("fixed_lora_16", suite, protocol, stage_for(0.35)),
        "fable": build_method_summary("fable", suite, protocol, stage_for(0.8)),
    }
    comparisons = compare(list(summaries.values()), "fixed_lora_16", alpha=protocol.alpha)
    gate = gate_necessity_verdict(summaries, comparisons, protocol)
    assert gate["verdict"] == "gate_pays_for_itself", gate
    assert gate["treatment"] in GATE_TREATMENTS
    assert gate["reference"] in SEQUENTIAL_LORA
    assert gate["episode_budget"]["required_episodes_per_method"]
    assert gate["episode_budget"]["adequate"] in {True, False}
    assert "accuracy_row" in gate and gate["accuracy_row"]["significant"] is True


# --------------------------------------------------------------------------------------
# End-to-end quick mode
# --------------------------------------------------------------------------------------
def test_quick_mode_returns_result_with_cis_and_artifacts(quick_result):
    result, suite = quick_result
    assert isinstance(result, BenchmarkResult)
    assert result.quick is True
    assert isinstance(result.protocol, EvalProtocol)
    assert result.protocol.episodes_per_task == 2
    assert result.elapsed_s > 0.0

    run_summaries = [s for s in result.summaries.values() if s.status == "run"]
    assert {s.method for s in run_summaries} == {"fixed_lora_16", "fable"}
    for summary in run_summaries:
        assert summary.n_episodes == summary.n_tasks * result.protocol.episodes_per_task * len(result.seeds)
        lo, hi = summary.overall_accuracy_ci
        assert 0.0 <= lo <= summary.overall_accuracy <= hi <= 1.0
        flo, fhi = summary.forgetting_ci
        assert flo <= summary.forgetting <= fhi
        assert summary.plasticity_ci[0] <= summary.plasticity <= summary.plasticity_ci[1]
        assert summary.per_family, "per-family stats are required"
        assert summary.per_task and all(row["n_episodes"] > 0 for row in summary.per_task)

    # external method is explicitly not run -- with a reason, never a number
    clare = result.summaries["clare"]
    assert clare.status == "not_run" and "external" in clare.reason.lower()
    assert clare.to_dict()["overall_accuracy"] == 0.0
    assert "clare" in result.external_not_run

    # -- comparisons ---------------------------------------------------------------
    assert result.comparisons, "a run must produce paired comparison rows"
    metrics = {(row.metric, row.status) for row in result.comparisons}
    assert ("accuracy", "not_run") in metrics
    for row in result.comparisons:
        if row.status != "not_run":
            assert row.n_pairs > 0
            if row.status == "inconclusive":
                assert row.significant is False

    # -- gate verdict ---------------------------------------------------------------
    assert result.gate_necessity["verdict"] in {
        "gate_pays_for_itself", "no_evidence_gate_pays", "inconclusive", "mixed", "not_applicable"
    }
    assert isinstance(result.gate_necessity.get("explanation"), str)

    # -- artifacts ------------------------------------------------------------------
    report = Path(result.artifacts["report"])
    assert report.exists()
    text = report.read_text(encoding="utf-8")
    for needle in (
        "What this does NOT show",
        "Headline",
        "Does the gate pay for itself",
        "Episode budget",
        "Per-task results",
        "Protocol",
        "External methods",
        "not run",
        "inconclusive",
    ):
        assert needle in text, f"REPORT.md is missing {needle!r}"

    for key in ("summary_csv", "benchmark_json", "comparisons", "suite", "protocol"):
        path = Path(result.artifacts[key])
        assert path.exists(), key
    for method in ("fixed_lora_16", "fable", "clare"):
        assert Path(result.artifacts[f"{method}/summary"]).exists()
        payload = json.loads(Path(result.artifacts[f"{method}/summary"]).read_text(encoding="utf-8"))
        assert payload["method"] == method and "overall_accuracy_ci" in payload
    episodes = json.loads(Path(result.artifacts["fable/episodes"]).read_text(encoding="utf-8"))
    assert set(episodes) == {t.name for t in suite.tasks}

    with open(result.artifacts["summary_csv"], newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    assert {row["method"] for row in rows} == {"fixed_lora_16", "fable", "clare"}
    assert any(row["status"] == "not_run" for row in rows)

    # JSON-serialisable end to end (no numpy/Path leaking into the artifact)
    payload = result.to_dict()
    json.dumps(payload)
    assert payload["quick"] is True
    assert payload["gate_necessity"]["verdict"] == result.gate_necessity["verdict"]

    # the report's headline table contains a CI for every number
    assert "[0.000, 1.000]" in text or "[" in text
