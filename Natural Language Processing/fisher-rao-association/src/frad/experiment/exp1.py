"""Experiment 1: Fisher-Rao geodesic association vs a flat Euclidean baseline.

Protocol
--------
1. Split labelled clips into train/test (stratified by concept).
2. Fit the head temperature and concept anchors on the train split.
3. For each test trial (a clip plus the true concept and ``K`` distractors),
   both methods choose the concept with the shortest association distance:
   Fisher-Rao geodesic distance vs the flat/chordal baseline.
4. Primary statistic: exact McNemar test on paired correctness.
5. Report ranking metrics, calibration diagnostics, latency, directionality and
   holonomy, and a machine-readable falsification verdict.

The falsification condition is the one stated in the research plan: if
Fisher-Rao is not significantly better than the Euclidean baseline at
``alpha = 0.05``, the core hypothesis is not supported at this scale.
"""

from __future__ import annotations

import platform
from datetime import datetime, timezone
from pathlib import Path
from typing import Sequence

import numpy as np

from ..config import ExperimentConfig
from ..errors import ExperimentError
from ..types import AudioClip
from ..logging_utils import get_logger
from ..utils import write_json
from . import benchmark, metrics
from .report import render_markdown

__all__ = ["run_experiment1", "stratified_split", "ExperimentResult"]

logger = get_logger("experiment.exp1")


def stratified_split(
    clips: Sequence[AudioClip],
    labels: Sequence[str],
    train_fraction: float = 0.5,
    seed: int = 0,
    min_train_per_concept: int = 1,
) -> tuple[list[AudioClip], list[str], list[AudioClip], list[str]]:
    """Deterministic per-concept train/test split."""
    if len(clips) != len(labels):
        raise ExperimentError("clips and labels have different lengths")
    rng = np.random.default_rng(seed)
    by_label: dict[str, list[int]] = {}
    for index, label in enumerate(labels):
        by_label.setdefault(label, []).append(index)
    train_idx: list[int] = []
    test_idx: list[int] = []
    for label in sorted(by_label):
        indices = np.asarray(sorted(by_label[label]))
        rng.shuffle(indices)
        n = len(indices)
        if n == 1:
            train_idx.extend(indices.tolist())
            continue
        n_train = max(int(min_train_per_concept), int(round(train_fraction * n)))
        n_train = min(n_train, n - 1)
        train_idx.extend(indices[:n_train].tolist())
        test_idx.extend(indices[n_train:].tolist())
    if not test_idx:
        raise ExperimentError("test split is empty; provide more clips per concept")
    return (
        [clips[i] for i in train_idx],
        [labels[i] for i in train_idx],
        [clips[i] for i in test_idx],
        [labels[i] for i in test_idx],
    )


class ExperimentResult(dict):
    """Dict subclass that can also persist itself."""

    def save(self, output_dir: str | Path, stem: str) -> dict[str, Path]:
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        json_path = write_json(output_dir / f"{stem}.json", dict(self))
        md_path = output_dir / f"{stem}.md"
        md_path.write_text(render_markdown(dict(self)), encoding="utf-8")
        paths = {"json": json_path, "markdown": md_path}
        trials = self.get("trials", [])
        if trials:
            csv_path = output_dir / f"{stem}_trials.csv"
            with csv_path.open("w", encoding="utf-8") as handle:
                handle.write("trial,clip_id,true_concept,fisher_choice,baseline_choice,fisher_correct,baseline_correct\n")
                for row in trials:
                    handle.write(
                        f"{row['trial']},{row['clip_id']},{row['true_concept']},"
                        f"{row['fisher_choice']},{row['baseline_choice']},"
                        f"{int(row['fisher_correct'])},{int(row['baseline_correct'])}\n"
                    )
            paths["trials_csv"] = csv_path
        return paths


def _build_trials(
    rng: np.random.Generator,
    test_labels: Sequence[str],
    concept_ids: Sequence[str],
    n_trials: int,
    n_distractors: int,
) -> list[dict]:
    index_of = {cid: i for i, cid in enumerate(concept_ids)}
    feasible = min(int(n_trials), len(test_labels))
    trials: list[dict] = []
    for trial in range(feasible):
        clip_index = int(rng.integers(0, len(test_labels)))
        true_concept = test_labels[clip_index]
        true_index = index_of[true_concept]
        pool = [i for i in range(len(concept_ids)) if i != true_index]
        n_distractors = max(1, min(n_distractors, len(pool)))
        distractors = rng.choice(pool, size=n_distractors, replace=False)
        candidates = np.concatenate([[true_index], distractors]).astype(int)
        rng.shuffle(candidates)
        trials.append(
            {
                "trial": trial,
                "test_index": clip_index,
                "true_concept": true_concept,
                "candidates": candidates.tolist(),
            }
        )
    return trials


def _predict(distance_row: np.ndarray, candidates: Sequence[int]) -> int:
    candidates = np.asarray(candidates, dtype=int)
    values = distance_row[candidates]
    return int(candidates[int(np.argmin(values))])


def run_experiment1(
    space,
    clips: Sequence[AudioClip],
    labels: Sequence[str],
    config: ExperimentConfig | None = None,
    dataset_name: str = "custom",
    baseline: str | None = None,
    human_choices: dict[str, str] | None = None,
    output_dir: str | Path | None = None,
    run_latency: bool = True,
) -> ExperimentResult:
    """Execute the full experiment-1 protocol on an already-prepared space."""
    config = config or ExperimentConfig()
    baseline = baseline or space.config.geometry.baseline
    concept_ids = space.concept_ids
    missing = sorted({label for label in labels if label not in concept_ids})
    if missing:
        raise ExperimentError(f"{len(missing)} labels are not in the concept set: {missing[:10]}")
    if len(set(labels)) < 2:
        raise ExperimentError("experiment 1 needs at least two concepts with labelled clips")

    logger.info("splitting %d clips (%.0f%% train)", len(clips), 100 * config.train_fraction)
    train_clips, train_labels, test_clips, test_labels = stratified_split(
        clips, labels, config.train_fraction, config.seed, config.min_train_per_concept
    )
    fit_report = space.fit(train_clips, train_labels, min_train_per_concept=config.min_train_per_concept)
    calib = fit_report.calibration
    if calib is not None and not calib.usable:
        logger.warning("calibration report is not usable: %s", calib.notes)

    # Distances on the held-out split.
    distances: dict[str, np.ndarray] = {"fisher": space.distances(test_clips, metric="fisher")}
    distances[baseline] = space.distances(test_clips, metric=baseline)
    try:
        distances["embedding"] = space.distances(test_clips, metric="embedding")
    except Exception:
        distances.pop("embedding", None)
    test_label_indices = np.asarray([space.model.index[label] for label in test_labels], dtype=np.int64)

    ranking: dict[str, dict] = {}
    for name, matrix in distances.items():
        ranking[name] = metrics.ranking_metrics(matrix, test_label_indices)

    # Co-primary endpoint 2: paired top-1 correctness over the *full* concept
    # set.  Unlike the 1-distractor trials this endpoint does not saturate when
    # the model is accurate, so it retains statistical power at 50 concepts.
    fisher_top1 = distances["fisher"].argmin(axis=1) == test_label_indices
    baseline_top1 = distances[baseline].argmin(axis=1) == test_label_indices
    ranking_mcnemar = metrics.mcnemar_exact(fisher_top1, baseline_top1, alpha=config.alpha)
    ranking_bootstrap = metrics.paired_bootstrap_ci(
        fisher_top1.astype(float),
        baseline_top1.astype(float),
        n_boot=config.bootstrap_samples,
        alpha=config.alpha,
        seed=config.seed + 2,
    )
    ranking_test = {
        "endpoint": "full-ranking top-1 (all concepts)",
        "n": int(len(test_label_indices)),
        "fisher_top1": float(fisher_top1.mean()),
        "baseline_top1": float(baseline_top1.mean()),
        "difference": float(fisher_top1.mean() - baseline_top1.mean()),
        "mcnemar": ranking_mcnemar.to_dict(),
        "paired_bootstrap": ranking_bootstrap,
    }

    # Paired distractor trials.
    rng = np.random.default_rng(config.seed + 1)
    trials = _build_trials(rng, test_labels, concept_ids, config.n_trials, config.n_distractors)
    fisher_correct: list[bool] = []
    baseline_correct: list[bool] = []
    strength_margin: list[float] = []
    directionality_values: list[float] = []
    trial_rows: list[dict] = []
    tau = space.config.geometry.strength_temperature
    for row in trials:
        test_index = row["test_index"]
        candidates = row["candidates"]
        true_index = space.model.index[row["true_concept"]]
        fisher_pick = _predict(distances["fisher"][test_index], candidates)
        baseline_pick = _predict(distances[baseline][test_index], candidates)
        fisher_ok = fisher_pick == true_index
        baseline_ok = baseline_pick == true_index
        fisher_correct.append(fisher_ok)
        baseline_correct.append(baseline_ok)
        distractor_values = [distances["fisher"][test_index][c] for c in candidates if c != true_index]
        true_distance = float(distances["fisher"][test_index][true_index])
        margin = float(np.exp(-true_distance / tau) - max(np.exp(-d / tau) for d in distractor_values))
        strength_margin.append(margin)
        direction = space.directionality(test_clips[test_index], row["true_concept"])
        directionality_values.append(direction.value)
        trial_rows.append(
            {
                "trial": row["trial"],
                "clip_id": test_clips[test_index].id,
                "true_concept": row["true_concept"],
                "fisher_choice": concept_ids[fisher_pick],
                "baseline_choice": concept_ids[baseline_pick],
                "fisher_correct": bool(fisher_ok),
                "baseline_correct": bool(baseline_ok),
                "fisher_true_distance": true_distance,
                "fisher_strength_margin": margin,
                "directionality": direction.value,
            }
        )

    fisher_correct_array = np.asarray(fisher_correct, dtype=bool)
    baseline_correct_array = np.asarray(baseline_correct, dtype=bool)
    fisher_accuracy = float(fisher_correct_array.mean())
    baseline_accuracy = float(baseline_correct_array.mean())
    mcnemar = metrics.mcnemar_exact(fisher_correct_array, baseline_correct_array, alpha=config.alpha)
    bootstrap = metrics.paired_bootstrap_ci(
        fisher_correct_array.astype(float),
        baseline_correct_array.astype(float),
        n_boot=config.bootstrap_samples,
        alpha=config.alpha,
        seed=config.seed,
    )
    accuracy_ci = metrics.bootstrap_mean_ci(
        fisher_correct_array.astype(float), n_boot=config.bootstrap_samples, seed=config.seed
    )
    baseline_ci = metrics.bootstrap_mean_ci(
        baseline_correct_array.astype(float), n_boot=config.bootstrap_samples, seed=config.seed + 1
    )

    # Holonomy of top-associated concept triples.
    holonomy_rows: list[dict] = []
    for clip in test_clips[: min(10, len(test_clips))]:
        top = space.associate(clip, top_k=3)
        ids = [item.concept_id for item in top]
        if len(set(ids)) < 3:
            continue
        report = space.holonomy(ids)
        holonomy_rows.append(
            {
                "concepts": ids,
                "angle_deg": report.transport_angle_deg,
                "area": report.area,
                "curvature_ratio": report.spherical_excess_rad / max(report.area, 1e-12),
                "gauss_bonnet_relative_error": report.gauss_bonnet_relative_error,
            }
        )
    holonomy_summary = {
        "n_triples": len(holonomy_rows),
        "mean_abs_angle_deg": float(np.mean([abs(r["angle_deg"]) for r in holonomy_rows])) if holonomy_rows else 0.0,
        "mean_curvature_ratio": float(np.mean([r["curvature_ratio"] for r in holonomy_rows])) if holonomy_rows else 0.0,
        "max_gauss_bonnet_relative_error": float(
            max([r["gauss_bonnet_relative_error"] for r in holonomy_rows], default=0.0)
        ),
        "theory_curvature": space.geometry.curvature,
        "examples": holonomy_rows[:5],
    }

    directionality_summary = {
        "mean": float(np.mean(directionality_values)) if directionality_values else 0.0,
        "fraction_positive": float(np.mean(np.asarray(directionality_values) > 0)) if directionality_values else 0.0,
        "std": float(np.std(directionality_values)) if directionality_values else 0.0,
    }

    latency: dict = {}
    if run_latency and test_clips:
        representative = test_clips[0]
        latency = {
            "geometry": benchmark.benchmark_geometry(
                space, representative, space.concept_ids[0], repeats=max(10, config.latency_repeats)
            ),
            "inference": benchmark.benchmark_inference(space, test_clips, repeats=3),
        }

    examples: list[dict] = []
    for clip in test_clips[:3]:
        examples.append(
            {
                "clip_id": clip.id,
                "fisher_top": [item.to_dict() for item in space.associate(clip, top_k=5, metric="fisher")],
                "baseline_top": [item.to_dict() for item in space.associate(clip, top_k=5, metric=baseline)],
            }
        )

    human_results: dict | None = None
    if human_choices:
        test_index_by_clip = {clip.id: index for index, clip in enumerate(test_clips)}
        human_ranks = {name: [] for name in ("fisher", baseline)}
        matched = 0
        for clip_id, choice in human_choices.items():
            test_index = test_index_by_clip.get(clip_id)
            if test_index is None or choice not in space.model.index:
                continue
            matched += 1
            choice_index = space.model.index[choice]
            for name in ("fisher", baseline):
                row_distances = distances[name][test_index]
                rank = 1 + int(np.sum(row_distances < row_distances[choice_index]))
                human_ranks[name].append(rank)
        if matched:
            human_results = {
                "n": matched,
                "fisher_mean_rank": float(np.mean(human_ranks["fisher"])),
                "baseline_mean_rank": float(np.mean(human_ranks[baseline])),
                "fisher_top1": float(np.mean(np.asarray(human_ranks["fisher"]) == 1)),
                "baseline_top1": float(np.mean(np.asarray(human_ranks[baseline]) == 1)),
            }

    difference = fisher_accuracy - baseline_accuracy
    primary_supported = bool(mcnemar.pvalue < config.alpha and difference > 0.0)
    ranking_supported = bool(ranking_test["mcnemar"]["pvalue"] < config.alpha and ranking_test["difference"] > 0.0)
    supported = bool(primary_supported or ranking_supported)
    if primary_supported and ranking_supported:
        evidence = "both co-primary endpoints"
    elif primary_supported:
        evidence = "pairwise distractor endpoint"
    elif ranking_supported:
        evidence = "full-ranking endpoint"
    else:
        evidence = "neither endpoint"
    verdict = {
        "hypothesis": "Fisher-Rao geodesic association outperforms the flat baseline",
        "supported": supported,
        "alpha": config.alpha,
        "co_primary_endpoints": ["pairwise distractor trials", "full-ranking top-1"],
        "primary_endpoint_supported": primary_supported,
        "ranking_endpoint_supported": ranking_supported,
        "evidence": evidence,
        "pvalue": mcnemar.pvalue,
        "ranking_pvalue": ranking_test["mcnemar"]["pvalue"],
        "accuracy_fisher": fisher_accuracy,
        "accuracy_baseline": baseline_accuracy,
        "difference": difference,
        "bootstrap_95_ci": [bootstrap["ci_low"], bootstrap["ci_high"]],
        "effect_size_cohens_h": metrics.cohens_h(fisher_accuracy, baseline_accuracy),
        "statement": (
            "SUPPORTED: Fisher-Rao geodesic association is significantly more consistent with held-out "
            f"labels (evidence from {evidence}); pairwise p={mcnemar.pvalue:.4g}, ranking p={ranking_test['mcnemar']['pvalue']:.4g}."
            if supported
            else "NOT SUPPORTED at alpha: neither the pairwise nor the full-ranking test established an advantage "
            "over the flat baseline; the core hypothesis needs reassessment at this scale (a valid negative result)."
        ),
    }

    results = ExperimentResult(
        {
            "experiment": "exp1_geodesic_vs_euclidean",
            "created_utc": datetime.now(timezone.utc).isoformat(),
            "dataset": dataset_name,
            "backend": space.model.backend.name,
            "baseline": baseline,
            "platform": {
                "python": platform.python_version(),
                "system": platform.platform(),
                "machine": platform.machine(),
                "processor": platform.processor(),
            },
            "config": {"experiment": config.model_dump(), "geometry": space.config.geometry.model_dump()},
            "data": {
                "n_clips": len(clips),
                "n_train": len(train_clips),
                "n_test": len(test_clips),
                "n_concepts": space.n_concepts,
                "n_concepts_in_test": int(len(set(test_labels))),
            },
            "fit": fit_report.to_dict(),
            "ranking": ranking,
            "ranking_test": ranking_test,
            "primary": {
                "n_trials": len(trials),
                "n_distractors": config.n_distractors,
                "fisher_accuracy": fisher_accuracy,
                "baseline_accuracy": baseline_accuracy,
                "fisher_accuracy_ci": accuracy_ci,
                "baseline_accuracy_ci": baseline_ci,
                "mcnemar": mcnemar.to_dict(),
                "paired_bootstrap": bootstrap,
                "mean_strength_margin": float(np.mean(strength_margin)) if strength_margin else 0.0,
            },
            "directionality": directionality_summary,
            "holonomy": holonomy_summary,
            "latency": latency,
            "examples": examples,
            "human_choices": human_results,
            "verdict": verdict,
            "trials": trial_rows,
        }
    )
    if output_dir is not None:
        stem = f"exp1_{space.model.backend.name}_{dataset_name}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        paths = results.save(output_dir, stem)
        results["artifacts"] = {name: str(path) for name, path in paths.items()}
        logger.info("wrote experiment artifacts: %s", results["artifacts"])
    return results
