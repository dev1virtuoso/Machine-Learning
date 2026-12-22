#!/usr/bin/env python
"""Regenerate the figures embedded in the README and docs from saved results."""

from __future__ import annotations

import json
import sys
from pathlib import Path

from topobind.bench import BenchReport, Observation
from topobind.bench.plots import (
    plot_accuracy_vs_length,
    plot_accuracy_vs_noise,
    plot_latency,
    plot_readout_radius,
)

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "benchmarks" / "results"
ASSETS = ROOT / "docs" / "assets"


def load_report(path: Path) -> BenchReport:
    """Load a persisted benchmark report."""
    payload = json.loads(path.read_text(encoding="utf-8"))
    observations = [Observation(**row) for row in payload["observations"]]
    return BenchReport(
        config=payload.get("config", {}),
        observations=observations,
        metadata=payload.get("metadata", {}),
        failures=payload.get("failures", {}),
    )


def main() -> int:
    """Entry point."""
    ASSETS.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    combined = BenchReport(config={}, observations=[], metadata={})
    for stem in ("bench", "bench_multiple", "bench_transformer", "bench_million"):
        path = RESULTS / f"{stem}.json"
        if not path.exists():
            continue
        report = load_report(path)
        combined.observations.extend(report.observations)
        if report.axis_rows("distractors"):
            written.append(plot_accuracy_vs_length(report, ASSETS / f"{stem}_length.png"))
            written.append(plot_latency(report, ASSETS / f"{stem}_latency.png"))
        if report.axis_rows("noise"):
            written.append(plot_accuracy_vs_noise(report, ASSETS / f"{stem}_noise.png"))
    if combined.observations:
        written.append(plot_accuracy_vs_length(combined, ASSETS / "bench_length.png"))
        written.append(plot_accuracy_vs_noise(combined, ASSETS / "bench_noise.png"))
        written.append(plot_latency(combined, ASSETS / "bench_latency.png"))
    experiments = RESULTS / "experiments.json"
    if experiments.exists():
        payload = json.loads(experiments.read_text(encoding="utf-8"))
        curve = payload.get("readout_radius", {}).get("curve")
        if curve:
            written.append(plot_readout_radius(curve, ASSETS / "readout_radius.png"))
    if not written:
        print("[topobind] no results found; run scripts/run_benchmarks.py first")
        return 1
    for path in written:
        print(f"[topobind] wrote {path}")
    return 0


if __name__ == "__main__":
    sys.path.insert(0, str(ROOT / "src"))
    raise SystemExit(main())
