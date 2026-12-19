#!/usr/bin/env python3
"""Latency and memory benchmark for SheafScope on consumer hardware.

Measures end-to-end ``analyze()`` latency (view generation included), the
per-stage breakdown, and accelerator memory for each configured model and
analysis mode.  Writes a JSON file that the README/EVALUATION tables quote.

Usage::

    HF_HOME=$PWD/.hf .venv/bin/python benchmarks/bench_latency.py \
        --models Qwen/Qwen2.5-0.5B-Instruct Qwen/Qwen2.5-1.5B-Instruct \
        --modes fast standard --repeats 3 --out benchmarks/latency.json
"""

from __future__ import annotations

import argparse
import json
import platform
import resource
import statistics
import sys
import time
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from sheafscope.analysis.analyzer import AnalysisConfig, CoherenceAnalyzer  # noqa: E402
from sheafscope.backends import load_backend  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]

TRACES = [
    {
        "name": "short",
        "prompt": "What is the capital of France?",
        "context": None,
        "response": "The capital of France is Paris.",
    },
    {
        "name": "context",
        "prompt": "Where was the treaty signed?",
        "context": (
            "Reference note: The Treaty of Versailles was signed in the Hall of Mirrors "
            "at the Palace of Versailles, near Paris, in 1919."
        ),
        "response": "The Treaty of Versailles was signed at the Palace of Versailles, near Paris.",
    },
]


def memory_metrics() -> dict[str, float]:
    metrics: dict[str, float] = {}
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    # macOS reports bytes, Linux kilobytes.
    metrics["process_peak_rss_mb"] = rss / (1024 * 1024) if platform.system() == "Darwin" else rss / 1024
    try:
        import torch

        if platform.system() == "Darwin" and torch.backends.mps.is_available():
            metrics["mps_current_mb"] = torch.mps.current_allocated_memory() / 1e6
            metrics["mps_driver_mb"] = torch.mps.driver_allocated_memory() / 1e6
        elif torch.cuda.is_available():
            metrics["cuda_allocated_mb"] = torch.cuda.memory_allocated() / 1e6
            metrics["cuda_reserved_mb"] = torch.cuda.memory_reserved() / 1e6
    except Exception:  # pragma: no cover - no torch
        pass
    return {k: round(v, 1) for k, v in metrics.items()}


def bench_model(model: str, modes: list[str], repeats: int, device: str) -> dict[str, Any]:
    print(f"\n=== {model} ===", flush=True)
    t_load = time.perf_counter()
    backend = load_backend("hf", model=model, device=device)
    load_s = time.perf_counter() - t_load
    info = backend.info.to_dict()
    print(f"  loaded in {load_s:.1f}s  device={info['device']}  dtype={info['dtype']}  "
          f"layers={info['n_layers']}  hidden={info['hidden_dim']}", flush=True)
    result: dict[str, Any] = {
        "model": model,
        "load_s": round(load_s, 2),
        "info": info,
        "memory_after_load": memory_metrics(),
        "modes": {},
    }
    for mode in modes:
        analyzer = CoherenceAnalyzer(backend, AnalysisConfig(mode=mode))
        analyzer.analyze(TRACES[0]["prompt"], TRACES[0]["response"])  # warm-up
        latencies: list[float] = []
        stages: dict[str, list[float]] = {}
        for _ in range(repeats):
            for trace in TRACES:
                t = time.perf_counter()
                report = analyzer.analyze(
                    trace["prompt"], trace["response"], context=trace["context"]
                )
                latencies.append((time.perf_counter() - t) * 1000)
                for key, value in report.timing_ms.items():
                    stages.setdefault(key, []).append(float(value))
        latencies.sort()
        entry = {
            "mean_ms": round(statistics.fmean(latencies), 1),
            "p50_ms": round(latencies[len(latencies) // 2], 1),
            "p95_ms": round(latencies[min(len(latencies) - 1, int(0.95 * len(latencies)))], 1),
            "min_ms": round(latencies[0], 1),
            "max_ms": round(latencies[-1], 1),
            "repeats": len(latencies),
            "stages_mean_ms": {k: round(statistics.fmean(v), 1) for k, v in stages.items()},
            "memory": memory_metrics(),
        }
        result["modes"][mode] = entry
        print(f"  mode={mode:<9} p50={entry['p50_ms']:>8.1f} ms  p95={entry['p95_ms']:>8.1f} ms  "
              f"view={entry['stages_mean_ms'].get('views_ms', 0):.0f}  "
              f"probe={entry['stages_mean_ms'].get('probe_ms', 0):.0f}  "
              f"mem={entry['memory']}", flush=True)
    backend.close()
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", nargs="+",
                        default=["Qwen/Qwen2.5-0.5B-Instruct", "Qwen/Qwen2.5-1.5B-Instruct"])
    parser.add_argument("--modes", nargs="+", default=["fast", "standard"])
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--out", default=str(ROOT / "benchmarks" / "latency.json"))
    args = parser.parse_args(argv)

    results = {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "platform": {
            "system": platform.system(),
            "machine": platform.machine(),
            "processor": platform.processor(),
            "python": platform.python_version(),
        },
        "models": [],
    }
    for model in args.models:
        try:
            results["models"].append(bench_model(model, args.modes, args.repeats, args.device))
        except Exception as exc:  # pragma: no cover - benchmark robustness
            print(f"  !! {model} failed: {type(exc).__name__}: {exc}", flush=True)
            results["models"].append({"model": model, "error": f"{type(exc).__name__}: {exc}"})

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(f"\nwrote {out}")

    print("\n| model | mode | p50 ms | p95 ms | peak RSS MB |")
    print("| --- | --- | ---: | ---: | ---: |")
    for m in results["models"]:
        if "error" in m:
            print(f"| {m['model']} | — | error | — | — |")
            continue
        for mode, e in m["modes"].items():
            print(f"| {m['model'].split('/')[-1]} | {mode} | {e['p50_ms']:.0f} | "
                  f"{e['p95_ms']:.0f} | {e['memory'].get('process_peak_rss_mb', 0):.0f} |")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
