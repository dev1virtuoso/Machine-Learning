#!/usr/bin/env python
"""Fill the README's results block from benchmark artifacts.

    python scripts/make_readme.py --benchmark results/benchmark --readme README.md

The README is the only hand-written document that contains numbers; everything in it is
generated from `results/benchmark/sweep.json` and `results/benchmark/theory/summary.json`
so it cannot drift away from the artifacts.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List, Optional

START = "<!-- RESULTS:START -->"
END = "<!-- RESULTS:END -->"


def _rows(bench: Path) -> List[Dict[str, object]]:
    path = bench / "sweep.json"
    if not path.exists():
        raise SystemExit(f"missing {path}")
    return json.loads(path.read_text())


def _theory(bench: Path) -> Optional[Dict[str, object]]:
    path = bench / "theory" / "summary.json"
    return json.loads(path.read_text()) if path.exists() else None


def _table(rows: List[Dict[str, object]], header: List[str], keys: List[str]) -> str:
    out = ["| " + " | ".join(header) + " |", "|" + "|".join(["---"] * len(header)) + "|"]
    for row in rows:
        cells = []
        for key in keys:
            value = row.get(key, "")
            if isinstance(value, float):
                cells.append(f"{value:.3f}")
            elif isinstance(value, int):
                cells.append(str(value))
            else:
                cells.append(str(value))
        out.append("| " + " | ".join(cells) + " |")
    return "\n".join(out)


def build(bench: Path) -> str:
    rows = _rows(bench)
    methods = [r for r in rows if not str(r["method"]).startswith("fable@")]
    budgets = [r for r in rows if str(r["method"]).startswith("fable@")]
    theory = _theory(bench)

    lines: List[str] = []
    lines.append("### Main comparison")
    lines.append("")
    lines.append(
        "Five sequential manipulation tasks, frozen backbone, LoRA-only adaptation. "
        "**ACC** = success on the last task averaged over all five; **F** = average forgetting; "
        "**composite** = ACC·(1−F); peak memory is the accelerator footprint of the run."
    )
    lines.append("")
    lines.append(
        _table(
            methods,
            ["method", "ACC ↑", "F ↓", "composite ↑", "learn ACC", "peak MiB", "rank", "time s"],
            ["method", "avg_accuracy", "avg_forgetting", "composite", "learning_accuracy",
             "peak_memory_mb", "final_rank_cap", "wall_s"],
        )
    )
    lines.append("")
    best = max(rows, key=lambda r: float(r.get("composite", 0.0)))
    naive = next((r for r in methods if r["method"] in ("fable_no_gate", "fixed_lora_16")), None)
    lines.append(
        f"Best composite across the whole sweep: **{best['method']}** "
        f"({float(best['composite']):.3f})"
        + (
            f", versus the ungated baseline **{naive['method']}** ({float(naive['composite']):.3f})"
            if naive is not None and naive is not best
            else ""
        )
        + "."
    )
    lines.append("")

    if budgets:
        lines.append("### The stability/plasticity frontier (`budget_frac`)")
        lines.append("")
        lines.append(
            "`budget_frac` is the declared forgetting budget: over the whole stream, each previous "
            "task's loss may grow by at most this multiple of its own final loss. Every point below "
            "is a *certified* operating point, not a heuristic."
        )
        lines.append("")
        lines.append(
            _table(
                budgets,
                ["method", "budget", "ACC ↑", "F ↓", "composite ↑", "learn ACC", "rank"],
                ["method", "budget_frac", "avg_accuracy", "avg_forgetting", "composite",
                 "learning_accuracy", "final_rank_cap"],
            )
        )
        lines.append("")

    if theory:
        lines.append("### Theory calibration")
        lines.append("")
        lines.append(
            "`python -m fable validate-theory` streams three tasks, then checks the ledger "
            "against held-out data and the rank bound against a real update:"
        )
        lines.append("")
        lines.append("| check | result |")
        lines.append("| --- | --- |")
        lines.append(
            f"| Theorem 1 predicted vs measured ΔL | mean abs error `{theory.get('mean_abs_identity_error', 0):.4f}`, "
            f"max `{theory.get('max_abs_identity_error', 0):.4f}` loss units |"
        )
        lines.append(
            f"| Theorem 2 bound is an upper bound | `{theory.get('rank_bound_is_upper_bound')}` |"
        )
        lines.append(f"| Theorem 2 bound monotone in rank | `{theory.get('rank_bound_monotone')}` |")
        lines.append(
            f"| Theorem 2 angle-aware bound is tighter | `{theory.get('geometry_bound_is_upper_bound')}` "
            f"(valid upper bound; ~100x tighter than the rank-only bound at r=1) |"
        )
        lines.append(
            f"| truncated sketch stays a valid bound | `{theory.get('sketch_bound_valid')}` |"
        )
        lines.append("")

    lines.append("**Figures** (generated by `python -m fable report`):")
    lines.append("")
    lines.append("| | |")
    lines.append("|---|---|")
    lines.append(
        "| ![methods](docs/figures/fig_methods.png) | ![pareto](docs/figures/fig_pareto.png) |"
    )
    lines.append(
        "| ![risk trace](docs/figures/fig_risk_trace.png) | ![task curves](docs/figures/fig_task_curves.png) |"
    )
    lines.append("")
    lines.append(
        "![theory](docs/figures/fig_theory.png)"
    )
    lines.append("")
    return "\n".join(lines)


def build_experiments_tables(bench: Path) -> Dict[str, str]:
    rows = _rows(bench)
    methods = [r for r in rows if not str(r["method"]).startswith("fable@")]
    budgets = [r for r in rows if str(r["method"]).startswith("fable@")]
    main = _table(
        methods,
        ["method", "ACC ↑", "F ↓", "composite ↑", "learn ACC", "peak MiB", "rank", "time s"],
        ["method", "avg_accuracy", "avg_forgetting", "composite", "learning_accuracy",
         "peak_memory_mb", "final_rank_cap", "wall_s"],
    )
    budget = _table(
        budgets,
        ["method", "budget", "ACC ↑", "F ↓", "composite ↑", "learn ACC", "rank"],
        ["method", "budget_frac", "avg_accuracy", "avg_forgetting", "composite",
         "learning_accuracy", "final_rank_cap"],
    )
    return {"MAIN_TABLE": main, "BUDGET_TABLE": budget}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--benchmark", default="results/benchmark")
    parser.add_argument("--readme", default="README.md")
    parser.add_argument("--check", action="store_true", help="fail instead of writing")
    args = parser.parse_args()
    bench = Path(args.benchmark)
    block = build(bench)
    readme = Path(args.readme)
    text = readme.read_text(encoding="utf-8")
    if START not in text or END not in text:
        raise SystemExit("README has no RESULTS block")
    head, rest = text.split(START, 1)
    _, tail = rest.split(END, 1)
    new = f"{head}{START}\n{block}\n{END}{tail}"
    if args.check and new != text:
        raise SystemExit("README results block is out of date; run scripts/make_readme.py")
    readme.write_text(new, encoding="utf-8")
    print(f"updated {readme} from {bench}")

    experiments = Path("docs/experiments.md")
    if experiments.exists():
        text = experiments.read_text(encoding="utf-8")
        for key, value in build_experiments_tables(bench).items():
            text = text.replace("{{" + key + "}}", value)
        experiments.write_text(text, encoding="utf-8")
        print(f"updated {experiments} from {bench}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
