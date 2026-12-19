#!/usr/bin/env python3
"""Fit a conformal calibrator, then use it to make a statistically valid decision.

Without a calibration artefact, ``report.score`` is a raw, model-specific
number and the ``coherent`` / ``watch`` / ``incoherent`` bands are fixed
heuristics.  With a conformal artefact fitted on known-coherent traces, the
decision is finite-sample valid: under exchangeability, a trace judged
``incoherent`` at ``p <= 0.05`` has a false-positive rate of at most 5%.

This script:

1. loads a subset of the bundled coherent corpus (``sheafscope/data/seed_corpus.json``);
2. fits :meth:`Calibration.conformal` on the raw scores of those traces;
3. saves the artefact to ``examples/out/calibration.json``;
4. analyses a suspicious trace with the calibrator attached.

The synthetic backend is a plumbing test double, not a language model, so the
scores here are illustrative only.  The *workflow* (fit -> version -> apply) is
the one to reuse with a real model.

Run from the repository root::

    .venv/bin/python examples/calibrate_then_detect.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

# Allow running this example straight from a repository checkout, before the
# package is installed (`pip install -e .` makes this a no-op).
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from sheafscope import AnalysisConfig, CoherenceAnalyzer, load_backend  # noqa: E402
from sheafscope.analysis.calibration import Calibration  # noqa: E402

OUT_DIR = Path(__file__).resolve().parent / "out"
CORPUS = Path(__file__).resolve().parents[1] / "sheafscope" / "data" / "seed_corpus.json"


def load_coherent_corpus(limit: int = 24) -> list[dict[str, str]]:
    """First ``limit`` items of the bundled corpus of coherent Q&A traces."""
    items = json.loads(CORPUS.read_text(encoding="utf-8"))
    if not isinstance(items, list):
        raise SystemExit(f"unexpected corpus format in {CORPUS}")
    corpus: list[dict[str, str]] = []
    for item in items[:limit]:
        question = item.get("question")
        answer = item.get("answer")
        if isinstance(question, str) and isinstance(answer, str):
            corpus.append({"question": question, "answer": answer})
    if len(corpus) < 20:
        raise SystemExit(
            f"conformal calibration needs at least 20 coherent traces, found {len(corpus)}"
        )
    return corpus


def main() -> int:
    backend = load_backend("synthetic")
    config = AnalysisConfig(mode="fast", include_axioms=False)
    corpus = load_coherent_corpus()

    print(f"fitting a conformal calibrator on {len(corpus)} coherent traces ...")
    raw_scores: list[float] = []
    with CoherenceAnalyzer(backend, config) as analyzer:
        for item in corpus:
            report = analyzer.analyze(item["question"], item["answer"])
            raw_scores.append(report.raw_score)
        calibration = Calibration.conformal(
            raw_scores,
            metadata={
                "model": analyzer.backend.info.model,
                "backend": analyzer.backend.info.name,
                "mode": config.mode,
                "corpus": str(CORPUS),
            },
        )

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    artefact = calibration.save(OUT_DIR / "calibration.json")
    print(
        f"artefact: {artefact}  (fingerprint {calibration.fingerprint}, "
        f"n={len(raw_scores)}, alpha=0.05 raw threshold {calibration.threshold_for(0.05):.4f})"
    )

    # A trace that contradicts itself: the score should move away from the
    # calibrated coherent population.  (Again: the synthetic backend has no
    # semantics, so "should" only means the pipeline behaves as designed.)
    question = "What is the capital of France?"
    response = "The capital of France is Paris. The capital of France is Lyon."
    calibrated = AnalysisConfig(mode="fast", calibration=calibration)
    with CoherenceAnalyzer(load_backend("synthetic"), calibrated) as analyzer:
        report = analyzer.analyze(question, response)

    print()
    print(report.explain())
    print()
    print(
        f"decision: {report.level}  raw={report.raw_score:.4f}  "
        f"calibrated={report.score:.4f}  p={report.p_value:.4f}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
