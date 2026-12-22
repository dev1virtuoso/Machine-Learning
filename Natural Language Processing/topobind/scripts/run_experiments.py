#!/usr/bin/env python
"""Run the TopoBind side experiments and write JSON results.

Experiments
-----------
protection
    Measures that braid-group deformations change the local charge word but not
    the gauge-invariant readout.
readout_radius
    Maps a *continuous* semantic perturbation scale to exact-engine accuracy and
    exposes the locally-constant readout radius.
verification_value
    Measures how often structural + definedness checks catch injected compile
    errors (reported honestly per mutation type).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from topobind.bench import (
    protection_experiment,
    readout_radius_experiment,
    verification_value_experiment,
)

RESULTS = Path(__file__).resolve().parent.parent / "benchmarks" / "results"


def main(argv: list[str] | None = None) -> int:
    """Entry point."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--quick", action="store_true", help="fewer trials")
    parser.add_argument("--group", default="S3")
    args = parser.parse_args(argv)

    scale = 0.25 if args.quick else 1.0
    RESULTS.mkdir(parents=True, exist_ok=True)
    results = {
        "protection": protection_experiment(
            group_name=args.group,
            n_instances=int(120 * scale),
            n_perturbations=int(20 * scale) or 1,
        ),
        "readout_radius": readout_radius_experiment(
            group_name=args.group,
            n_instances=int(120 * scale),
            trials=int(4000 * scale),
        ),
        "verification_value": verification_value_experiment(
            group_name=args.group, n_instances=int(150 * scale)
        ),
    }
    path = RESULTS / "experiments.json"
    path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"[topobind] wrote {path}")
    for name, payload in results.items():
        print(f"\n## {name}")
        for key, value in payload.items():
            if key in ("note", "curve"):
                continue
            print(f"  {key}: {value}")
    return 0


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
    raise SystemExit(main())
