#!/usr/bin/env python3
"""Quickstart: analyse one (prompt, response) trace and print the diagnosis.

This uses the deterministic ``synthetic`` backend, so it runs anywhere with
only numpy installed — no model download, no GPU.  The synthetic backend is a
plumbing test double, **not** a semantic model: the score it produces says
nothing about language-model coherence.  The point of this script is to show
the shape of the API, the report and the failure localisation.

Run from the repository root::

    .venv/bin/python examples/quickstart.py
"""

from __future__ import annotations

import sys
from pathlib import Path

# Allow running this example straight from a repository checkout, before the
# package is installed (`pip install -e .` makes this a no-op).
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from sheafscope import AnalysisConfig, CoherenceAnalyzer, load_backend  # noqa: E402

OUT_DIR = Path(__file__).resolve().parent / "out"


def main() -> int:
    question = "What is the capital of France?"
    response = "The capital of France is Paris."

    # `mode="fast"` is the cheapest preset: deterministic template views plus
    # two sampled answers.  `include_axioms=True` runs the executable
    # axiom-conformance checks on the sheaf that produced the score.
    backend = load_backend("synthetic")
    config = AnalysisConfig(mode="fast", include_axioms=True)

    with CoherenceAnalyzer(backend, config) as analyzer:
        report = analyzer.analyze(question, response)

    # `explain()` is the human-readable rendering of the same data that
    # `to_dict()` / `to_json()` expose for machines.
    print(report.explain())

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    destination = OUT_DIR / "quickstart_report.json"
    destination.write_text(report.to_json(indent=2) + "\n", encoding="utf-8")
    print(f"\nfull report written to {destination}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
