"""Tests for experiment 1 (Fisher-Rao geodesic vs flat Euclidean baseline).

The experiment is run once on a tiny, fully synthetic corpus (10 concepts x 8
clips) so the statistical protocol -- stratified split, paired distractor
trials, exact McNemar test, bootstrap intervals, artifact generation -- is
exercised end to end without any download or model weights.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from frad.config import AppConfig
from frad.experiment import metrics
from frad.experiment.exp1 import run_experiment1, stratified_split
from frad.manifold.space import AssociationSpace
from frad.models.concepts import Concept, ConceptSet
from frad.types import AudioClip

N_CONCEPTS = 10
N_PER_CONCEPT = 8
SAMPLE_RATE = 16000
N_TRIALS = 60
BOOTSTRAP_SAMPLES = 100

VERDICT_KEYS = {
    "hypothesis",
    "supported",
    "alpha",
    "pvalue",
    "accuracy_fisher",
    "accuracy_baseline",
    "difference",
    "bootstrap_95_ci",
    "effect_size_cohens_h",
    "statement",
}


def _config() -> AppConfig:
    return AppConfig.model_validate(
        {
            "backend": {
                "name": "synthetic",
                "device": "cpu",
                "target_sample_rate": SAMPLE_RATE,
                "max_audio_seconds": 2.0,
                "synthetic_dim": 16,
                "synthetic_noise": 2.0,
                "synthetic_sigma": 3.0,
            },
            "geometry": {
                "anchor_mode": "prototype",
                "calibration": "temperature",
                "baseline": "euclidean",
                "geodesic_points": 17,
            },
            "experiment": {
                "n_trials": N_TRIALS,
                "n_distractors": 2,
                "bootstrap_samples": BOOTSTRAP_SAMPLES,
                "alpha": 0.05,
                "seed": 3,
                "latency_repeats": 10,
                "train_fraction": 0.5,
                "min_train_per_concept": 1,
            },
            "seed": 3,
        }
    )


def _concepts() -> ConceptSet:
    return ConceptSet.from_concepts(
        [Concept(id=f"c{i}", label=f"concept {i}", category="test") for i in range(N_CONCEPTS)],
        name="exp1-test",
    )


def _make_clips(rng: np.random.Generator) -> tuple[list[AudioClip], list[str]]:
    clips: list[AudioClip] = []
    labels: list[str] = []
    for repetition in range(N_PER_CONCEPT):
        for concept_id in _concepts().ids:
            waveform = rng.normal(scale=0.1, size=SAMPLE_RATE // 50).astype(np.float32)
            clips.append(
                AudioClip.from_array(
                    waveform,
                    SAMPLE_RATE,
                    id=f"{concept_id}-{repetition:02d}",
                    label=concept_id,
                    metadata={"concept_id": concept_id},
                )
            )
            labels.append(concept_id)
    return clips, labels


@pytest.fixture(scope="module")
def experiment(tmp_path_factory) -> SimpleNamespace:
    config = _config()
    concepts = _concepts()
    space = AssociationSpace.from_parts(config, concepts, prepare=True)
    rng = np.random.default_rng(20240517)
    clips, labels = _make_clips(rng)
    output_dir = tmp_path_factory.mktemp("exp1-artifacts")

    results = run_experiment1(
        space,
        clips,
        labels,
        config=config.experiment,
        dataset_name="tiny-synthetic",
        output_dir=output_dir,
        run_latency=False,
    )
    return SimpleNamespace(
        results=results,
        output_dir=output_dir,
        clips=clips,
        labels=labels,
        config=config,
        space=space,
    )


# --------------------------------------------------------------- data split
def test_stratified_split_has_no_leakage(experiment: SimpleNamespace) -> None:
    train_clips, train_labels, test_clips, test_labels = stratified_split(
        experiment.clips,
        experiment.labels,
        train_fraction=0.5,
        seed=3,
    )

    assert len(train_clips) + len(test_clips) == len(experiment.clips)
    assert len(train_clips) == len(train_labels)
    assert len(test_clips) == len(test_labels)

    train_ids = {clip.id for clip in train_clips}
    test_ids = {clip.id for clip in test_clips}
    assert train_ids.isdisjoint(test_ids)
    assert train_ids | test_ids == {clip.id for clip in experiment.clips}

    # Stratified: every concept appears in both splits with the requested ratio.
    train_counts = {label: train_labels.count(label) for label in set(train_labels)}
    test_counts = {label: test_labels.count(label) for label in set(test_labels)}
    assert set(train_counts) == set(test_counts) == set(experiment.space.concept_ids)
    assert all(count == N_PER_CONCEPT // 2 for count in train_counts.values())
    assert all(count == N_PER_CONCEPT // 2 for count in test_counts.values())


def test_stratified_split_is_deterministic(experiment: SimpleNamespace) -> None:
    first = stratified_split(experiment.clips, experiment.labels, train_fraction=0.5, seed=3)
    second = stratified_split(experiment.clips, experiment.labels, train_fraction=0.5, seed=3)

    assert [clip.id for clip in first[0]] == [clip.id for clip in second[0]]
    assert [clip.id for clip in first[2]] == [clip.id for clip in second[2]]


# ----------------------------------------------------------------- verdict
def test_verdict_contains_the_required_keys(experiment: SimpleNamespace) -> None:
    verdict = experiment.results["verdict"]

    assert VERDICT_KEYS <= set(verdict)
    assert isinstance(verdict["supported"], bool)
    assert verdict["alpha"] == pytest.approx(0.05)
    assert 0.0 <= verdict["pvalue"] <= 1.0
    assert 0.0 <= verdict["accuracy_fisher"] <= 1.0
    assert 0.0 <= verdict["accuracy_baseline"] <= 1.0
    assert verdict["difference"] == pytest.approx(
        verdict["accuracy_fisher"] - verdict["accuracy_baseline"]
    )
    ci_low, ci_high = verdict["bootstrap_95_ci"]
    assert ci_low <= ci_high
    assert np.isfinite(verdict["effect_size_cohens_h"])
    assert isinstance(verdict["hypothesis"], str) and verdict["hypothesis"]
    assert isinstance(verdict["statement"], str) and verdict["statement"]


def test_primary_block_is_internally_consistent(experiment: SimpleNamespace) -> None:
    results = experiment.results
    primary = results["primary"]
    mcnemar = primary["mcnemar"]

    # 40 held-out clips are available, so at most 40 (not the requested 60) trials run.
    assert 0 < primary["n_trials"] <= N_TRIALS
    assert primary["n_trials"] == len(results["trials"])
    assert mcnemar["n_discordant"] == mcnemar["b_fisher_only"] + mcnemar["c_baseline_only"]
    assert 0.0 <= mcnemar["pvalue"] <= 1.0
    assert mcnemar["significant"] == (mcnemar["pvalue"] < mcnemar["alpha"])
    assert primary["fisher_accuracy"] == pytest.approx(results["verdict"]["accuracy_fisher"])
    assert primary["baseline_accuracy"] == pytest.approx(results["verdict"]["accuracy_baseline"])


def test_ranking_metrics_are_bounded(experiment: SimpleNamespace) -> None:
    ranking = experiment.results["ranking"]

    assert {"fisher", "euclidean"} <= set(ranking)
    for values in ranking.values():
        assert 0.0 <= values["top1_accuracy"] <= 1.0
        assert 0.0 <= values["top3_accuracy"] <= 1.0
        assert 1.0 <= values["mean_rank"] <= N_CONCEPTS
        assert values["top3_accuracy"] >= values["top1_accuracy"]


def test_holonomy_summary_is_gauss_bonnet_consistent(experiment: SimpleNamespace) -> None:
    holonomy = experiment.results["holonomy"]

    assert holonomy["theory_curvature"] == pytest.approx(0.25)
    if holonomy["n_triples"]:
        assert holonomy["max_gauss_bonnet_relative_error"] < 1e-6
        assert holonomy["mean_curvature_ratio"] == pytest.approx(0.25, rel=1e-3)


# ----------------------------------------------------------------- artifacts
def test_artifacts_are_written_as_json_markdown_and_csv(experiment: SimpleNamespace) -> None:
    artifacts = experiment.results["artifacts"]

    assert {"json", "markdown", "trials_csv"} <= set(artifacts)
    json_path = Path(artifacts["json"])
    markdown_path = Path(artifacts["markdown"])
    csv_path = Path(artifacts["trials_csv"])
    for path in (json_path, markdown_path, csv_path):
        assert path.is_file()
        assert path.stat().st_size > 0

    payload = json.loads(json_path.read_text(encoding="utf-8"))
    assert payload["verdict"]["supported"] in (True, False)
    assert payload["experiment"] == "exp1_geodesic_vs_euclidean"
    assert payload["data"]["n_clips"] == len(experiment.clips)

    markdown = markdown_path.read_text(encoding="utf-8")
    assert markdown.startswith("# Experiment 1")
    assert "## Verdict" in markdown

    with csv_path.open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == experiment.results["primary"]["n_trials"]
    assert set(rows[0]) == {
        "trial",
        "clip_id",
        "true_concept",
        "fisher_choice",
        "baseline_choice",
        "fisher_correct",
        "baseline_correct",
    }


# ------------------------------------------------------------------ McNemar
def test_mcnemar_exact_is_sane_on_known_pairings() -> None:
    correct_a = np.array([True, True, True, False, False, False])
    correct_b = np.array([True, False, False, False, True, True])
    result = metrics.mcnemar_exact(correct_a, correct_b, alpha=0.05)

    assert result.b == 2
    assert result.c == 2
    assert result.n_discordant == 4
    assert result.pvalue == pytest.approx(1.0)
    assert result.significant is False
    assert result.odds_ratio == pytest.approx(1.0)

    # No discordant pairs -> no evidence, p = 1.
    identical = metrics.mcnemar_exact(correct_a, correct_a)
    assert identical.n_discordant == 0
    assert identical.pvalue == pytest.approx(1.0)

    # One-sided-looking split still yields a valid exact binomial two-sided p.
    a_only = metrics.mcnemar_exact(np.array([True] * 4), np.array([False] * 4))
    assert a_only.b == 4
    assert a_only.c == 0
    assert a_only.pvalue == pytest.approx(2 * 0.5**4)


def test_bootstrap_interval_contains_the_observed_difference(experiment: SimpleNamespace) -> None:
    bootstrap = experiment.results["primary"]["paired_bootstrap"]
    ci_low, ci_high = experiment.results["verdict"]["bootstrap_95_ci"]

    assert bootstrap["n_boot"] == BOOTSTRAP_SAMPLES
    assert ci_low == pytest.approx(bootstrap["ci_low"])
    assert ci_high == pytest.approx(bootstrap["ci_high"])
    assert ci_low <= bootstrap["mean_difference"] <= ci_high
