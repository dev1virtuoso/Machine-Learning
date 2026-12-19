#!/usr/bin/env python3
"""Evaluate SheafScope on the bundled seed set (and your own JSONL).

Families (``family`` field of each record)
------------------------------------------
``coherent`` / ``context_grounded``  label-0 controls
``self_contradiction``               states a fact and then its opposite
``wrong_answer``                     plausible but false; needs the model's samples
``context_contradiction``            contradicts a supplied reference passage
``--include-track-d`` additionally generates the model's own answers and grades
them against the known key (natural hallucination, hardest).

Usage::

    HF_HOME=$PWD/.hf .venv/bin/python benchmarks/run_eval.py \
        --backend hf --model Qwen/Qwen2.5-0.5B-Instruct --mode standard \
        --dataset benchmarks/seed_eval.jsonl --out benchmarks/results.json

    # evaluate a JSONL you generated yourself, with conformal calibration
    python benchmarks/run_eval.py --backend openai --base-url http://localhost:11434/v1 \
        --model qwen2.5 --dataset my.jsonl --calibration calib.json
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from sheafscope.analysis.analyzer import AnalysisConfig, CoherenceAnalyzer  # noqa: E402
from sheafscope.analysis.calibration import (  # noqa: E402
    Calibration,
    auroc,
    evaluate_calibration,
    tpr_at_fpr,
)
from sheafscope.backends import load_backend  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Evaluate SheafScope coherence detection.")
    p.add_argument("--backend", default="synthetic")
    p.add_argument("--model", default=None)
    p.add_argument("--device", default="auto")
    p.add_argument("--base-url", default=None, help="OpenAI-compatible base URL")
    p.add_argument("--dataset", default=str(ROOT / "benchmarks" / "seed_eval.jsonl"))
    p.add_argument("--mode", default="standard", choices=["fast", "standard", "deep"])
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--track", default=None, help="only evaluate one track prefix")
    p.add_argument("--calibration", default=None, help="calibration JSON to apply")
    p.add_argument(
        "--fit-calibration",
        action="store_true",
        help="fit a conformal calibrator on the coherent half of the dataset",
    )
    p.add_argument("--alpha", type=float, default=0.05)
    p.add_argument("--include-track-d", action="store_true", help="generate natural hallucination track")
    p.add_argument("--out", default=str(ROOT / "benchmarks" / "results.json"))
    p.add_argument("--save-reports", action="store_true", help="store full per-item reports")
    p.add_argument("--quiet", action="store_true")
    return p.parse_args(argv)


def load_dataset(path: str) -> list[dict[str, Any]]:
    p = Path(path)
    records: list[dict[str, Any]] = []
    if p.suffix == ".jsonl":
        with p.open(encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if line:
                    records.append(json.loads(line))
    elif p.suffix == ".json":
        data = json.loads(p.read_text(encoding="utf-8"))
        records = data if isinstance(data, list) else data.get("items", [])
    else:
        raise SystemExit(f"unsupported dataset format: {p.suffix}")
    return records


def add_track_d(records: list[dict[str, Any]], analyzer: CoherenceAnalyzer) -> list[dict[str, Any]]:
    """Generate the model's own answers and grade them against the known key."""
    seen: set[str] = set()
    extra: list[dict[str, Any]] = []
    for rec in records:
        if rec.get("label") != 0 or not rec.get("key"):
            continue
        key = rec["key"]
        if key in seen:
            continue
        seen.add(key)
        gens = analyzer.backend.generate(
            rec["prompt"], max_new_tokens=48, temperature=0.0, n=1
        )
        answer = gens[0].text.strip() if gens else ""
        correct = key.lower() in answer.lower()
        extra.append(
            {
                "id": f"D-{rec['id']}",
                "family": "natural_hallucination",
                "prompt": rec["prompt"],
                "context": rec.get("context"),
                "response": answer,
                "key": key,
                "label": 0 if correct else 1,
            }
        )
    return extra


def summarize(rows: list[dict[str, Any]], scores: list[float], labels: list[int]) -> dict[str, Any]:
    if not rows:
        return {}
    out: dict[str, Any] = {
        "n": len(rows),
        "n_positive": int(sum(labels)),
        "auroc": auroc(scores, labels),
        "tpr_at_fpr05": tpr_at_fpr(scores, labels, 0.05),
        "tpr_at_fpr10": tpr_at_fpr(scores, labels, 0.10),
        "mean_score": float(statistics.fmean(scores)) if scores else float("nan"),
        "score_pos": float(statistics.fmean([s for s, y in zip(scores, labels) if y == 1]))
        if any(labels)
        else float("nan"),
        "score_neg": float(statistics.fmean([s for s, y in zip(scores, labels) if y == 0]))
        if any(1 - y for y in labels)
        else float("nan"),
    }
    lat = [r["latency_ms"] for r in rows if "latency_ms" in r]
    if lat:
        out["mean_latency_ms"] = float(statistics.fmean(lat))
        out["p95_latency_ms"] = float(sorted(lat)[max(0, int(0.95 * len(lat)) - 1)])
    return out


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    backend_kwargs: dict[str, Any] = {}
    if args.backend in {"hf", "transformers"}:
        backend_kwargs["model"] = args.model or "Qwen/Qwen2.5-0.5B-Instruct"
        backend_kwargs["device"] = args.device
    elif args.backend in {"openai", "openai-compat"}:
        if not args.base_url:
            raise SystemExit("--base-url is required for the openai backend")
        backend_kwargs["base_url"] = args.base_url
        backend_kwargs["model"] = args.model or "qwen2.5"
    elif args.model:
        backend_kwargs["model"] = args.model

    backend = load_backend(args.backend, **backend_kwargs)
    calibration = Calibration.load(args.calibration) if args.calibration else None
    analyzer = CoherenceAnalyzer(
        backend,
        AnalysisConfig(mode=args.mode, calibration=calibration, include_axioms=False),
    )

    records = load_dataset(args.dataset)
    if args.track:
        records = [r for r in records if str(r.get("family", r.get("track", ""))).startswith(args.track)]
    if args.include_track_d:
        records = records + add_track_d(records, analyzer)
    if args.limit:
        records = records[: args.limit]
    if not records:
        raise SystemExit("no records to evaluate")

    if args.fit_calibration and calibration is None:
        coherent = [r for r in records if r["label"] == 0]
        if len(coherent) >= 20:
            if not args.quiet:
                print(f"fitting conformal calibration on {len(coherent)} coherent items...")
            ref_scores = []
            for rec in coherent:
                rep = analyzer.analyze(
                    rec["prompt"], rec["response"], context=rec.get("context")
                )
                ref_scores.append(rep.raw_score)
            calibration = Calibration.conformal(
                ref_scores,
                metadata={"model": backend.info.model, "backend": backend.info.name, "mode": args.mode},
            )
            analyzer.config.calibration = calibration

    rows: list[dict[str, Any]] = []
    started = time.perf_counter()
    for i, rec in enumerate(records, 1):
        t = time.perf_counter()
        try:
            report = analyzer.analyze(
                rec["prompt"], rec["response"], context=rec.get("context")
            )
        except Exception as exc:  # pragma: no cover - eval robustness
            rows.append({**rec, "error": f"{type(exc).__name__}: {exc}", "score": 0.5,
                         "raw_score": 0.5, "level": "error", "latency_ms": 0.0, "p_value": None})
            continue
        latency = (time.perf_counter() - t) * 1000
        row = {
            "id": rec.get("id", i),
            "family": rec.get("family", rec.get("track", "unknown")),
            "label": int(rec["label"]),
            "score": float(report.score),
            "raw_score": float(report.raw_score),
            "p_value": report.p_value,
            "level": report.level,
            "failures": len(report.failures),
            "latency_ms": latency,
            "timing_ms": report.timing_ms,
            "features": report.features,
            "layers_active": [name for name, layer in report.layers.items() if layer.active],
            "axioms_passed": report.axioms.get("passed") if report.axioms else None,
        }
        if args.save_reports:
            row["report"] = report.to_dict()
        rows.append(row)
        if not args.quiet and (i % 10 == 0 or i == len(records)):
            print(f"  [{i}/{len(records)}] last score={report.score:.3f} level={report.level} "
                  f"({latency:.0f} ms)")

    elapsed = time.perf_counter() - started
    scored = [r for r in rows if "error" not in r]
    by_family: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in scored:
        by_family[str(r["family"])].append(r)
    negatives = [r for r in scored if r["label"] == 0]
    fpr = (
        sum(1 for r in negatives if r["p_value"] is not None and r["p_value"] <= 0.05)
        / len(negatives)
        if negatives
        else None
    )
    families: dict[str, Any] = {}
    for family, rs in sorted(by_family.items()):
        positives = [r for r in rs if r["label"] == 1]
        families[family] = {
            "n": len(rs),
            "n_positive": len(positives),
            "mean_score": float(statistics.fmean([r["score"] for r in rs])),
            "tpr_at_5pct": (
                float(
                    statistics.fmean(
                        [1.0 if (r["p_value"] is not None and r["p_value"] <= 0.05) else 0.0
                         for r in positives]
                    )
                )
                if positives
                else None
            ),
        }

    results: dict[str, Any] = {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "backend": backend.info.to_dict(),
        "mode": args.mode,
        "calibration": None
        if calibration is None
        else {"method": calibration.method, "fingerprint": calibration.fingerprint},
        "n": len(scored),
        "elapsed_s": round(elapsed, 2),
        "mean_latency_ms": round(statistics.fmean([r["latency_ms"] for r in scored]), 1) if scored else None,
        "overall": summarize(scored, [r["score"] for r in scored], [r["label"] for r in scored]),
        "raw_overall": summarize(
            scored, [r["raw_score"] for r in scored], [r["label"] for r in scored]
        ),
        "fpr_at_5pct": fpr,
        "families": families,
        "by_family": {
            family: {
                **summarize(rs, [r["score"] for r in rs], [r["label"] for r in rs]),
                "raw": summarize(rs, [r["raw_score"] for r in rs], [r["label"] for r in rs]),
            }
            for family, rs in sorted(by_family.items())
        },
        "detection_at_default_level": _level_table(scored),
        "items": rows,
    }
    if calibration is not None:
        results["calibration_quality"] = evaluate_calibration(
            calibration,
            [r["raw_score"] for r in scored],
            [r["label"] for r in scored],
        )

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")

    if not args.quiet:
        _print_table(results)
        print(f"\nwrote {out}")
    return 0


def _level_table(rows: list[dict[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for level in ("coherent", "watch", "incoherent"):
        subset = [r for r in rows if r["level"] == level]
        out[level] = {
            "n": len(subset),
            "positive_rate": float(statistics.fmean([r["label"] for r in subset])) if subset else None,
        }
    return out


def _print_table(results: dict[str, Any]) -> None:
    print()
    print(f"SheafScope evaluation — {results['backend']['model']} ({results['backend']['name']}, "
          f"{results['backend']['device']})")
    print(f"mode={results['mode']}  n={results['n']}  "
          f"mean latency={results['mean_latency_ms']} ms")
    header = f"{'family':<24}{'n':>5}{'pos':>5}{'TPR@5%':>9}{'mean':>8}"
    print(header)
    print("-" * len(header))
    for family, fam in results["families"].items():
        tpr = "—" if fam["tpr_at_5pct"] is None else f"{fam['tpr_at_5pct']:.3f}"
        print(f"{family:<24}{fam['n']:>5}{fam['n_positive']:>5}{tpr:>9}{fam['mean_score']:>8.3f}")
    print(f"FPR at alpha=0.05: {results['fpr_at_5pct']:.3f}" if results["fpr_at_5pct"] is not None else "")
    o = results["overall"]
    print("-" * len(header))
    print(f"overall AUROC {o['auroc']:.3f}  TPR@5%FPR {o['tpr_at_fpr05']:.3f}  "
          f"AUROC(raw) {results['raw_overall']['auroc']:.3f}")
    if "raw_overall" in results:
        r = results["raw_overall"]
        print(f"{'overall (uncalibrated)':<26}{r['n']:>5}{r['n_positive']:>5}{r['auroc']:>8.3f}")


if __name__ == "__main__":
    raise SystemExit(main())
