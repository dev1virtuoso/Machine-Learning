#!/usr/bin/env python
"""Generate the deterministic FRAD demo corpus (WAVs + ``manifest.jsonl``).

Run from the project root::

    PYTHONPATH=src .venv/bin/python scripts/make_demo_assets.py

The generated audio lives in ``data/demo/audio`` (gitignored); the manifest in
``data/demo/manifest.jsonl`` is a small text file suitable for committing.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(_PROJECT_ROOT / "src") not in sys.path:  # allow running without installation
    sys.path.insert(0, str(_PROJECT_ROOT / "src"))

from frad.data.demo import (  # noqa: E402
    DEMO_CLIP_SECONDS,
    DEMO_CLIPS_PER_CONCEPT,
    DEMO_DIR,
    DEMO_SAMPLE_RATE,
    generate_demo_dataset,
)
from frad.errors import FradError  # noqa: E402


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out-dir", type=Path, default=DEMO_DIR, help=f"output directory (default: {DEMO_DIR})")
    parser.add_argument(
        "--clips-per-concept",
        type=int,
        default=DEMO_CLIPS_PER_CONCEPT,
        help=f"one-second clips per concept (default: {DEMO_CLIPS_PER_CONCEPT})",
    )
    parser.add_argument("--sample-rate", type=int, default=DEMO_SAMPLE_RATE, help=argparse.SUPPRESS)
    parser.add_argument("--seconds", type=float, default=DEMO_CLIP_SECONDS, help=argparse.SUPPRESS)
    parser.add_argument("--seed", type=int, default=0, help="master RNG seed (default: 0)")
    parser.add_argument(
        "--no-overwrite",
        action="store_true",
        help="refuse to regenerate if demo assets already exist",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """Generate the demo corpus and print a short summary."""
    args = _build_parser().parse_args(argv)
    out_dir = Path(args.out_dir).expanduser()
    try:
        concept_set, items = generate_demo_dataset(
            out_dir,
            clips_per_concept=args.clips_per_concept,
            sample_rate=args.sample_rate,
            seconds=args.seconds,
            seed=args.seed,
            overwrite=not args.no_overwrite,
        )
    except FradError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    manifest_path = out_dir / "manifest.jsonl"
    audio_dir = out_dir / "audio"
    total_bytes = sum(path.stat().st_size for path in audio_dir.glob("*.wav"))
    total_bytes += manifest_path.stat().st_size
    n_test = sum(1 for item in items if item.split == "test")
    print(f"wrote {len(items)} clips for {len(concept_set)} concepts -> {out_dir.resolve()}")
    print(f"  manifest: {manifest_path}")
    print(f"  split:    {len(items) - n_test} train / {n_test} test")
    print(f"  size:     {total_bytes / 1e6:.2f} MB (limit: 3 MB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
