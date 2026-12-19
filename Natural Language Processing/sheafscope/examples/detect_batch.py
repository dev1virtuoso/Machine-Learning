#!/usr/bin/env python3
"""Batch detection over a JSONL file of traces.

Input: one JSON object per line with ``{"prompt": str, "response": str,
"context": str | null}`` (``context`` is optional).  Output: a table with the
decision level, score, conformal p-value (if a calibration artefact is
supplied) and the number of localised failures.

Exit status is CI-friendly: ``1`` when any trace is judged ``incoherent``,
``0`` otherwise, ``2`` for bad input.

Run from the repository root::

    .venv/bin/python examples/detect_batch.py
    .venv/bin/python examples/detect_batch.py --backend hf --model Qwen/Qwen2.5-0.5B-Instruct \
        --calibration calibration.json --input my_traces.jsonl
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

# Allow running this example straight from a repository checkout, before the
# package is installed (`pip install -e .` makes this a no-op).
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from sheafscope import AnalysisConfig, CoherenceAnalyzer, load_backend  # noqa: E402

EXAMPLE_INPUT = Path(__file__).resolve().parent / "traces.jsonl"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--input", default=str(EXAMPLE_INPUT), help="JSONL trace file")
    parser.add_argument("--backend", default="synthetic", help="backend name (default: synthetic)")
    parser.add_argument("--model", default=None, help="model id for the backend")
    parser.add_argument("--device", default=None, help="device for the backend")
    parser.add_argument(
        "--mode", default="fast", choices=("fast", "standard", "deep"), help="analysis preset"
    )
    parser.add_argument("--calibration", default=None, help="calibration artefact to apply")
    parser.add_argument("--json", action="store_true", help="emit one JSON report per line")
    return parser.parse_args(argv)


def load_traces(path: Path) -> list[dict[str, str | None]]:
    if not path.exists():
        raise FileNotFoundError(f"input file not found: {path}")
    traces: list[dict[str, str | None]] = []
    for lineno, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        try:
            record = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"{path}:{lineno}: invalid JSON ({exc})") from exc
        if not isinstance(record, dict):
            raise ValueError(f"{path}:{lineno}: expected a JSON object")
        prompt = record.get("prompt")
        response = record.get("response")
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError(f"{path}:{lineno}: 'prompt' must be a non-empty string")
        if not isinstance(response, str):
            raise ValueError(f"{path}:{lineno}: 'response' must be a string")
        context = record.get("context")
        if context is not None and not isinstance(context, str):
            raise ValueError(f"{path}:{lineno}: 'context' must be a string or null")
        traces.append({"prompt": prompt, "response": response, "context": context})
    if not traces:
        raise ValueError(f"input file contains no traces: {path}")
    return traces


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        traces = load_traces(Path(args.input))
    except (OSError, ValueError) as exc:
        print(f"detect_batch: {exc}", file=sys.stderr)
        return 2

    kwargs: dict[str, object] = {"device": args.device} if args.device else {}
    if args.model:
        kwargs["model"] = args.model
    backend = load_backend(args.backend, **kwargs)  # type: ignore[arg-type]

    config = AnalysisConfig(mode=args.mode)
    if args.calibration:
        from sheafscope.analysis.calibration import Calibration

        config.calibration = Calibration.load(args.calibration)

    rows: list[list[str]] = []
    flagged = False
    with CoherenceAnalyzer(backend, config) as analyzer:
        for index, trace in enumerate(traces, 1):
            report = analyzer.analyze(
                str(trace["prompt"]),
                str(trace["response"]),
                context=trace.get("context"),  # type: ignore[arg-type]
            )
            if args.json:
                print(report.to_json())
            flagged = flagged or report.is_incoherent
            prompt = str(trace["prompt"]).replace("\n", " ")
            rows.append(
                [
                    str(index),
                    report.level,
                    f"{report.score:.3f}",
                    "n/a" if report.p_value is None else f"{report.p_value:.3f}",
                    str(len(report.failures)),
                    prompt[:44] + ("..." if len(prompt) > 44 else ""),
                ]
            )

    if not args.json:
        headers = ["#", "level", "score", "p", "failures", "prompt"]
        widths = [len(h) for h in headers]
        for row in rows:
            for i, cell in enumerate(row):
                widths[i] = max(widths[i], len(cell))
        for row in [headers, *rows]:
            print("  ".join(cell.ljust(widths[i]) for i, cell in enumerate(row)).rstrip())

    if flagged:
        print("\nat least one trace is incoherent", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
