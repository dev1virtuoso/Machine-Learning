"""Markdown report generation for experiment 1."""

from __future__ import annotations

from typing import Any

from ..utils import format_float

__all__ = ["render_markdown"]

_METRIC_LABELS = {
    "fisher": "Fisher-Rao (geodesic)",
    "chordal": "Chordal (sqrt-prob, ranking-equivalent)",
    "euclidean": "Euclidean in probability space (flat baseline)",
    "embedding": "Embedding cosine (flat baseline)",
}


def _fmt(value: Any, digits: int = 4) -> str:
    if isinstance(value, float):
        return format_float(value, digits)
    return str(value)


def render_markdown(results: dict) -> str:
    verdict = results.get("verdict", {})
    primary = results.get("primary", {})
    data = results.get("data", {})
    fit = results.get("fit", {})
    calibration = fit.get("calibration") or {}
    lines: list[str] = []
    lines.append("# Experiment 1 — Fisher–Rao geodesic association vs flat baseline")
    lines.append("")
    lines.append(f"- **Dataset:** `{results.get('dataset', 'n/a')}`")
    lines.append(f"- **Backend:** `{results.get('backend', 'n/a')}`")
    lines.append(f"- **Baseline metric:** `{results.get('baseline', 'n/a')}`")
    lines.append(f"- **Created (UTC):** {results.get('created_utc', 'n/a')}")
    lines.append(
        f"- **Data:** {data.get('n_clips', '?')} clips, {data.get('n_train', '?')} train / "
        f"{data.get('n_test', '?')} test, {data.get('n_concepts', '?')} concepts"
    )
    lines.append("")
    lines.append("## Verdict")
    lines.append("")
    status = "✅ SUPPORTED" if verdict.get("supported") else "❌ NOT SUPPORTED"
    lines.append(f"**{status}** — {verdict.get('statement', '')}")
    if verdict.get("evidence"):
        lines.append("")
        lines.append(
            f"Co-primary endpoints: pairwise = {verdict.get('primary_endpoint_supported')}, "
            f"full-ranking = {verdict.get('ranking_endpoint_supported')} (evidence: {verdict.get('evidence')})."
        )
    lines.append("")
    lines.append(
        f"McNemar exact test: *p* = {_fmt(verdict.get('pvalue'))} (α = {verdict.get('alpha', 0.05)}); "
        f"accuracy {_fmt(verdict.get('accuracy_fisher'))} vs {_fmt(verdict.get('accuracy_baseline'))} "
        f"(Δ = {_fmt(verdict.get('difference'))}, 95% CI "
        f"[{_fmt((verdict.get('bootstrap_95_ci') or [None, None])[0])}, "
        f"{_fmt((verdict.get('bootstrap_95_ci') or [None, None])[1])}])."
    )
    lines.append("")
    lines.append("## Calibration diagnostics")
    lines.append("")
    if calibration:
        lines.append("| quantity | value |")
        lines.append("|---|---|")
        lines.append(f"| temperature | {_fmt(calibration.get('temperature'))} |")
        lines.append(f"| accuracy (train holdout) | {_fmt(calibration.get('accuracy'))} |")
        lines.append(f"| NLL before / after | {_fmt(calibration.get('nll_before'))} → {_fmt(calibration.get('nll_after'))} |")
        lines.append(f"| ECE before / after | {_fmt(calibration.get('ece_before'))} → {_fmt(calibration.get('ece_after'))} |")
        lines.append(f"| usable | {calibration.get('usable')} |")
        for note in calibration.get("notes", []):
            lines.append(f"| note | {note} |")
    else:
        lines.append("Calibration disabled (`geometry.calibration: none`).")
    lines.append("")
    lines.append("## Primary result (paired distractor trials)")
    lines.append("")
    lines.append("| method | accuracy | 95% CI | trials |")
    lines.append("|---|---|---|---|")
    lines.append(
        f"| Fisher–Rao geodesic | {_fmt(primary.get('fisher_accuracy'))} | "
        f"[{_fmt((primary.get('fisher_accuracy_ci') or {}).get('ci_low'))}, "
        f"{_fmt((primary.get('fisher_accuracy_ci') or {}).get('ci_high'))}] | {primary.get('n_trials')} |"
    )
    lines.append(
        f"| flat baseline | {_fmt(primary.get('baseline_accuracy'))} | "
        f"[{_fmt((primary.get('baseline_accuracy_ci') or {}).get('ci_low'))}, "
        f"{_fmt((primary.get('baseline_accuracy_ci') or {}).get('ci_high'))}] | {primary.get('n_trials')} |"
    )
    lines.append("")
    mcnemar = primary.get("mcnemar", {})
    lines.append(
        f"Discordant pairs: b = {mcnemar.get('b_fisher_only')} (Fisher only correct), "
        f"c = {mcnemar.get('c_baseline_only')} (baseline only correct), "
        f"odds ratio = {_fmt(mcnemar.get('odds_ratio'))}."
    )
    ranking_test = results.get("ranking_test") or {}
    if ranking_test:
        rt_mcnemar = ranking_test.get("mcnemar", {})
        rt_bootstrap = ranking_test.get("paired_bootstrap", {})
        lines.append("")
        lines.append("## Co-primary endpoint: full-ranking top-1")
        lines.append("")
        lines.append(
            f"Fisher–Rao top-1 {_fmt(ranking_test.get('fisher_top1'))} vs baseline "
            f"{_fmt(ranking_test.get('baseline_top1'))} (Δ = {_fmt(ranking_test.get('difference'))}, "
            f"95% CI [{_fmt(rt_bootstrap.get('ci_low'))}, {_fmt(rt_bootstrap.get('ci_high'))}], "
            f"n = {ranking_test.get('n')})."
        )
        lines.append(
            f"McNemar exact p = {_fmt(rt_mcnemar.get('pvalue'))}; discordant b = {rt_mcnemar.get('b_fisher_only')}, "
            f"c = {rt_mcnemar.get('c_baseline_only')}."
        )
    lines.append("")
    lines.append("## Full-ranking metrics (true concept among all concepts)")
    lines.append("")
    lines.append("| method | top-1 | top-3 | MRR | normalised MRR | mean rank |")
    lines.append("|---|---|---|---|---|---|")
    for name, values in results.get("ranking", {}).items():
        label = _METRIC_LABELS.get(name, name)
        lines.append(
            f"| {label} | {_fmt(values.get('top1_accuracy'))} | {_fmt(values.get('top3_accuracy'))} | "
            f"{_fmt(values.get('mrr'))} | {_fmt(values.get('normalised_mrr'))} | {_fmt(values.get('mean_rank'))} |"
        )
    lines.append("")
    latency = results.get("latency") or {}
    if latency:
        geometry = latency.get("geometry", {})
        inference = latency.get("inference", {})
        lines.append("## Latency")
        lines.append("")
        lines.append("| operation | p50 (ms) | p95 (ms) |")
        lines.append("|---|---|---|")
        for key in ("distance", "distance_to_all_concepts", "geodesic_path", "holonomy_triangle"):
            block = geometry.get(key, {})
            lines.append(f"| {key} | {_fmt(block.get('p50_ms'), 3)} | {_fmt(block.get('p95_ms'), 3)} |")
        lines.append(f"| relaxation flow | {_fmt(geometry.get('relaxation_flow_ms'), 3)} | — |")
        lines.append(
            f"| model inference ({inference.get('backend', 'n/a')}, {inference.get('device', 'n/a')}) | "
            f"{_fmt(inference.get('p50_ms'), 3)} | {_fmt(inference.get('p95_ms'), 3)} |"
        )
        lines.append("")
        budget = geometry.get("within_budget", {})
        lines.append(
            "Interactive budget (50 ms) satisfied for: "
            + ", ".join(f"{key}={value}" for key, value in budget.items())
        )
        lines.append("")
    direction = results.get("directionality", {})
    holonomy = results.get("holonomy", {})
    if direction or holonomy:
        lines.append("## Association observables")
        lines.append("")
        if direction:
            lines.append(
                f"- Directionality: mean {_fmt(direction.get('mean'))}, "
                f"positive fraction {_fmt(direction.get('fraction_positive'))} "
                f"(positive = association flows towards typical concepts)."
            )
        if holonomy:
            lines.append(
                f"- Holonomy: {holonomy.get('n_triples')} concept triples, mean |angle| "
                f"{_fmt(holonomy.get('mean_abs_angle_deg'))}°, mean angle/area "
                f"{_fmt(holonomy.get('mean_curvature_ratio'))} (theory K = {holonomy.get('theory_curvature')}), "
                f"max Gauss–Bonnet relative error {_fmt(holonomy.get('max_gauss_bonnet_relative_error'))}."
            )
        lines.append("")
    examples = results.get("examples") or []
    if examples:
        lines.append("## Example associations")
        lines.append("")
        for example in examples:
            lines.append(f"### `{example.get('clip_id')}`")
            lines.append("")
            lines.append("| rank | Fisher–Rao concept | distance | strength |")
            lines.append("|---|---|---|---|")
            for item in example.get("fisher_top", []):
                lines.append(
                    f"| {item.get('rank')} | {item.get('label')} | {_fmt(item.get('distance'), 3)} | "
                    f"{_fmt(item.get('strength'), 4)} |"
                )
            lines.append("")
    lines.append("## Reproducibility")
    lines.append("")
    platform_info = results.get("platform", {})
    lines.append(f"- Python {platform_info.get('python')} on {platform_info.get('system')} ({platform_info.get('machine')})")
    lines.append(f"- Geometry config: `{results.get('config', {}).get('geometry', {})}`")
    lines.append("")
    lines.append("Reproduce with:")
    lines.append("")
    lines.append("```bash")
    lines.append("frad exp1 --config configs/clap.yaml --manifest <manifest.jsonl> --out results/")
    lines.append("```")
    lines.append("")
    return "\n".join(lines)
