"""Aggregate run directories into a markdown report plus the standard figures."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Iterable, List, Optional

import numpy as np

from .metrics import aggregate_runs, compute_metrics, hypervolume_2d

__all__ = ["build_report", "load_runs", "markdown_table"]

COLUMNS = [
    ("method", "method"),
    ("avg_accuracy", "ACC"),
    ("avg_forgetting", "F"),
    ("composite", "ACC·(1-F)"),
    ("learning_accuracy", "learn ACC"),
    ("peak_memory_mb", "peak MiB"),
    ("final_rank_cap", "rank"),
    ("elapsed_s", "time s"),
]


def load_runs(run_dirs: Iterable[str | Path]) -> List[Dict[str, object]]:
    rows: List[Dict[str, object]] = []
    for run_dir in run_dirs:
        run_dir = Path(run_dir)
        path = run_dir / "results.json"
        if not path.exists():
            continue
        with open(path, "r", encoding="utf-8") as fh:
            results = json.load(fh)
        metrics = results.get("metrics", {})
        row = {"method": run_dir.name, "run_dir": str(run_dir)}
        row.update({k: v for k, v in metrics.items() if isinstance(v, (int, float))})
        acc = np.array(results.get("acc_matrix", []), dtype=float)
        if acc.size:
            row.update(compute_metrics(acc))
        rows.append(row)
    return rows


def markdown_table(rows: List[Dict[str, object]], columns=COLUMNS) -> str:
    header = "| " + " | ".join(label for _, label in columns) + " |"
    sep = "| " + " | ".join("---" for _ in columns) + " |"
    lines = [header, sep]
    for row in rows:
        cells = []
        for key, _ in columns:
            value = row.get(key, "")
            if isinstance(value, float):
                cells.append(f"{value:.3f}")
            elif isinstance(value, int):
                cells.append(str(value))
            else:
                cells.append(str(value))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def build_report(
    run_dirs: Iterable[str | Path],
    out_dir: str | Path = "docs/figures",
    make_figures: bool = True,
    theory_path: Optional[str | Path] = None,
) -> Dict[str, object]:
    run_dirs = [Path(p) for p in run_dirs]
    rows = load_runs(run_dirs)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    table = markdown_table(rows)
    aggregates = aggregate_runs(rows)

    figures: Dict[str, str] = {}
    if make_figures and rows:
        from .plots import make_all_figures

        theory = None
        tp = Path(theory_path) if theory_path else out / "theory.json"
        if tp.exists():
            with open(tp, "r", encoding="utf-8") as fh:
                theory = json.load(fh)
        try:
            figs = make_all_figures(run_dirs, out, summary_rows=rows, theory=theory)
            figures = {k: str(v) for k, v in figs.items()}
        except Exception as exc:  # pragma: no cover - plotting is best effort
            figures = {"error": str(exc)}

    points = [(1.0 - float(r.get("avg_forgetting", 0.0)), float(r.get("avg_accuracy", 0.0))) for r in rows]
    hv = hypervolume_2d(points, reference=(0.0, 0.0)) if points else 0.0

    lines = [
        "# FABLE run report",
        "",
        f"Runs: {len(rows)} · dominated hyper-volume (stability × plasticity): **{hv:.4f}**",
        "",
        table,
        "",
        "## Figures",
        "",
    ]
    for name, path in figures.items():
        if path.endswith(".png"):
            lines.append(f"![{name}]({path})")
            lines.append("")
    markdown = "\n".join(lines)
    (out / "REPORT.md").write_text(markdown, encoding="utf-8")
    return {
        "markdown": markdown,
        "table": table,
        "rows": rows,
        "aggregates": aggregates,
        "hypervolume": hv,
        "figures": figures,
        "report_path": str(out / "REPORT.md"),
    }
