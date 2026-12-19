#!/usr/bin/env python3
"""Model-free evaluation of the discrete consistency layer.

The geometric layers need a frozen model; the **discrete** layer does not.  This
script evaluates, with zero forward passes, the rules that sit on top of the
claim sheaf:

* same-relation-template value conflicts (``the capital of France is <e>`` with
  different values), including self-contradictions inside one response;
* numeric conflicts between claims of one response;
* context grounding (entities/numbers in the response that are absent from the
  supplied evidence).

It is both (a) a fast ablation that isolates how much of the detection comes
from discrete consistency, and (b) a usable smoke benchmark for CI machines with
no GPU and no model download.

Usage::

    python benchmarks/eval_text_only.py --dataset benchmarks/seed_eval.jsonl \
        --out benchmarks/results_discrete.json
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from collections import defaultdict

import numpy as np
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from sheafscope.analysis.analyzer import (  # noqa: E402
    _masked_template,
    _template_or_token_conflicts,
    grounding_check,
)
from sheafscope.analysis.calibration import auroc, tpr_at_fpr  # noqa: E402
from sheafscope.graphs.claims import extract_claims  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def analyse_text(record: dict[str, Any]) -> dict[str, float | bool]:
    """Score one record using only discrete consistency rules."""
    response = record.get("response") or ""
    context = record.get("context")
    question = record.get("prompt") or ""

    claims = extract_claims(response)
    claim_dicts = [
        {"text": c.text, "entities": list(c.entities), "numbers": list(c.numbers)} for c in claims
    ]
    value_conflicts = _template_or_token_conflicts(claim_dicts)
    numeric_conflicts = 0
    for i in range(len(claims)):
        for j in range(i + 1, len(claims)):
            if set(claims[i].numbers) and set(claims[j].numbers):
                if set(claims[i].numbers) != set(claims[j].numbers):
                    if _masked_template(claims[i].text) == _masked_template(claims[j].text):
                        numeric_conflicts += 1

    conflict_signal = 1.0 if value_conflicts else min(1.0, 0.5 * numeric_conflicts)

    grounding = grounding_check(question, context, response, [])
    grounding_signal = float(grounding["signal"]) if grounding["applicable"] else 0.0

    return {
        "claim_count": float(len(claims)),
        "value_conflicts": float(len(value_conflicts)),
        "numeric_conflicts": float(numeric_conflicts),
        "conflict_signal": float(conflict_signal),
        "grounding_signal": float(grounding_signal),
        "ungrounded_entities": float(len(grounding["ungrounded"])),
        "score": float(max(conflict_signal, grounding_signal)),
    }


def summarise(rows: list[dict[str, Any]], key: str) -> dict[str, float]:
    scores = [float(r[key]) for r in rows]
    labels = [int(r["label"]) for r in rows]
    return {
        "n": len(rows),
        "n_positive": int(sum(labels)),
        "auroc": auroc(scores, labels),
        "tpr_at_fpr05": tpr_at_fpr(scores, labels, 0.05),
        "tpr_at_fpr10": tpr_at_fpr(scores, labels, 0.10),
        "mean_score": float(statistics.fmean(scores)) if scores else float("nan"),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", default=str(ROOT / "benchmarks" / "seed_eval.jsonl"))
    parser.add_argument("--out", default=str(ROOT / "benchmarks" / "results_discrete.json"))
    args = parser.parse_args(argv)

    records = []
    with Path(args.dataset).open(encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    if not records:
        print("empty dataset", file=sys.stderr)
        return 2

    rows: list[dict[str, Any]] = []
    started = time.perf_counter()
    for rec in records:
        scores = analyse_text(rec)
        rows.append({**rec, **scores})
    elapsed = time.perf_counter() - started

    by_family: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        by_family[str(row.get("family", "unknown"))].append(row)

    negatives = [float(r["score"]) for r in rows if int(r["label"]) == 0]
    positives = [float(r["score"]) for r in rows if int(r["label"]) == 1]
    threshold = float(np.quantile(negatives, 0.95)) if negatives else 0.0
    family_tpr = {
        family: {
            "n": len(fam_rows),
            "n_positive": int(sum(int(r["label"]) for r in fam_rows)),
            "tpr_at_threshold": float(
                statistics.fmean([1.0 if float(r["score"]) > threshold else 0.0
                                  for r in fam_rows if int(r["label"]) == 1])
            ) if any(int(r["label"]) == 1 for r in fam_rows) else None,
            "mean_score": float(statistics.fmean([float(r["score"]) for r in fam_rows])),
        }
        for family, fam_rows in sorted(by_family.items())
    }
    result = {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "dataset": str(Path(args.dataset).name),
        "n": len(rows),
        "elapsed_s": round(elapsed, 3),
        "us_per_trace": round(elapsed / len(rows) * 1e6, 1),
        "overall": summarise(rows, "score"),
        "conflict_only": summarise(rows, "conflict_signal"),
        "grounding_only": summarise(rows, "grounding_signal"),
        "threshold_at_5pct_fpr": threshold,
        "accepted_fpr": float(
            statistics.fmean([1.0 if s > threshold else 0.0 for s in negatives])
        ) if negatives else None,
        "families": family_tpr,
        "items": [
            {k: row[k] for k in ("id", "family", "label", "score", "conflict_signal",
                                 "grounding_signal", "value_conflicts", "claim_count")}
            for row in rows
        ],
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")

    print(f"discrete consistency layer — {result['n']} traces, "
          f"{result['us_per_trace']} us/trace (no model, no forward pass)")
    header = f"{'family':<26}{'n':>5}{'pos':>5}{'mean':>8}{'TPR@thr':>9}"
    print(header)
    print("-" * len(header))
    for family, fam in result["families"].items():
        tpr = "—" if fam["tpr_at_threshold"] is None else f"{fam['tpr_at_threshold']:.3f}"
        print(f"{family:<26}{fam['n']:>5}{fam['n_positive']:>5}{fam['mean_score']:>8.3f}{tpr:>9}")
    print("-" * len(header))
    print(f"threshold at 5% FPR = {result['threshold_at_5pct_fpr']:.3f} "
          f"(accepted FPR on controls {result['accepted_fpr']:.3f})")
    o = result["overall"]
    print(f"overall AUROC {o['auroc']:.3f}  TPR@5%FPR {o['tpr_at_fpr05']:.3f}")
    print(f"\nconflict-only  AUROC {result['conflict_only']['auroc']:.3f}")
    print(f"grounding-only AUROC {result['grounding_only']['auroc']:.3f}")
    print(f"\nwrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
