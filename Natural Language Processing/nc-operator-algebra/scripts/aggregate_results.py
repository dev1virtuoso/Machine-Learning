"""Rebuild a sweep summary from per-run metrics.json files.

Useful when a sweep was interrupted (or when runs from several machines are
merged): it scans ``results/<suite>/*/metrics.json`` and writes ``summary.json``
and ``summary.md`` in the same format as ``ncalg sweep``.

Usage:
    python scripts/aggregate_results.py results/perm_s3
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

from ncalg.sweep import aggregate, write_summary


def main(out_root: str, suite: str = "perm_s3") -> None:
    root = Path(out_root)
    runs = []
    from ncalg.algebras.registry import build_algebra

    for metrics_path in sorted(root.glob("*/metrics.json")):
        payload = json.loads(metrics_path.read_text())
        config_path = metrics_path.parent / "config.json"
        if config_path.exists():
            config = json.loads(config_path.read_text())
            spec = config.get("model", {}).get("algebra")
            if spec:
                payload["algebra"] = build_algebra(spec).name
        runs.append(payload)
    if not runs:
        raise SystemExit(f"no metrics.json files under {root}")
    ceiling = {}
    for run in runs:
        if run.get("commutative_ceiling"):
            ceiling = run["commutative_ceiling"]
            break
    # keep only the best (longest-trained) run per (variant, size, seed)
    best: dict[tuple, dict] = {}
    for run in runs:
        key = (run["variant"], int(run["n_train_per_class"]), int(run["seed"]))
        prev = best.get(key)
        if prev is None or run.get("epochs_run", 0) > prev.get("epochs_run", 0):
            best[key] = run
    runs = list(best.values())
    summary = write_summary(suite, runs, root, ceiling)
    print(f"aggregated {len(runs)} runs -> {root / 'summary.json'}")
    for row in summary["rows"]:
        print(
            f"{row['variant']:12s} n/class={row['n_train_per_class']:4d} "
            f"iid={row['iid_accuracy_mean']:.3f} ood={row['ood_accuracy_mean']:.3f}"
        )


if __name__ == "__main__":
    if len(sys.argv) < 2:
        raise SystemExit(__doc__)
    main(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else "perm_s3")
