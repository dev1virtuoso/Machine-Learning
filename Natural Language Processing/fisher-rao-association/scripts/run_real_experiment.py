#!/usr/bin/env python
"""Run experiment 1 on real audio (ESC-50) with CLAP or Qwen2-Audio.

Examples
--------
    # CLAP, 25 clips per ESC-50 class, protocol setting (1 distractor) + hard (5)
    python scripts/run_real_experiment.py --backend clap --per-class 25 --out results

    # Qwen2-Audio on the 30 ESC-50 classes that map onto the core50 vocabulary
    python scripts/run_real_experiment.py --backend qwen --per-class 6 --out results

The script keeps the model loaded across the protocol and hard variants so the
second experiment reuses cached embeddings/logits.
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from frad.config import AppConfig, load_config  # noqa: E402
from frad.data.loaders import load_esc50  # noqa: E402
from frad.experiment.exp1 import run_experiment1  # noqa: E402
from frad.logging_utils import setup_logging  # noqa: E402
from frad.manifold.space import AssociationSpace  # noqa: E402
from frad.models.concepts import ConceptSet  # noqa: E402
from frad.types import AudioClip  # noqa: E402

#: ESC-50 category slugs that map cleanly onto `data/concepts/core50.yaml`.
ESC50_TO_CORE50 = {
    "dog": "barking",
    "cat": "meowing",
    "chirping_birds": "chirping",
    "rooster": "crowing",
    "cow": "mooing",
    "frog": "croaking",
    "insects": "buzzing",
    "rain": "rain",
    "thunderstorm": "thunder",
    "wind": "wind",
    "sea_waves": "waves",
    "crackling_fire": "fire",
    "crying_baby": "crying",
    "sneezing": "sneezing",
    "clapping": "clapping",
    "coughing": "coughing",
    "footsteps": "footsteps",
    "laughing": "laughter",
    "snoring": "snoring",
    "keyboard_typing": "typing",
    "door_wood_knock": "knocking",
    "glass_breaking": "glass",
    "clock_tick": "ticking",
    "clock_alarm": "alarm",
    "siren": "siren",
    "car_horn": "horn",
    "engine": "engine",
    "train": "train",
    "airplane": "aircraft",
    "vacuum_cleaner": "vacuum",
}


def sample_balanced(items, per_class: int, seed: int = 0):
    groups: dict[str, list] = {}
    for item in items:
        groups.setdefault(item.concept_id, []).append(item)
    rng = np.random.default_rng(seed)
    selected = []
    for concept_id in sorted(groups):
        rows = groups[concept_id]
        order = rng.permutation(len(rows))
        selected.extend(rows[i] for i in order[: min(per_class, len(rows))])
    return selected


def build_clap_dataset(data_root: Path, per_class: int, seed: int):
    concepts, items = load_esc50(data_root)
    selected = sample_balanced(items, per_class, seed)
    clips = []
    for item in selected:
        clip = AudioClip.from_file(item.audio_path, id=item.id)
        clip.label = item.concept_id
        clip.metadata["concept_id"] = item.concept_id
        clips.append(clip)
    return concepts, clips


def build_qwen_dataset(data_root: Path, per_class: int, seed: int):
    concepts_all = ConceptSet.from_yaml(PROJECT_ROOT / "data" / "concepts" / "core50.yaml")
    _, items = load_esc50(data_root)
    selected = []
    for item in items:
        mapped = ESC50_TO_CORE50.get(item.concept_id)
        if mapped is not None:
            selected.append((item, mapped))
    by_concept: dict[str, list] = {}
    for item, mapped in selected:
        by_concept.setdefault(mapped, []).append(item)
    rng = np.random.default_rng(seed)
    clips = []
    for concept_id in sorted(by_concept):
        rows = by_concept[concept_id]
        order = rng.permutation(len(rows))
        for index in order[: min(per_class, len(rows))]:
            item = rows[index]
            clip = AudioClip.from_file(item.audio_path, id=item.id)
            clip.label = concept_id
            clip.metadata.update({"concept_id": concept_id, "esc50_category": item.concept_id})
            clips.append(clip)
    concepts = concepts_all.subset(sorted({clip.label for clip in clips}))
    return concepts, clips


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--backend", choices=["clap", "qwen"], default="clap")
    parser.add_argument("--config", default=None, help="config path (defaults to configs/<backend>.yaml)")
    parser.add_argument("--data-root", default=str(PROJECT_ROOT / "data" / "esc50"))
    parser.add_argument("--per-class", type=int, default=25)
    parser.add_argument("--out", default=str(PROJECT_ROOT / "results"))
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--n-distractors", type=int, default=1, help="primary protocol setting")
    parser.add_argument("--n-trials", type=int, default=300)
    parser.add_argument("--hard-distractors", type=int, default=5)
    parser.add_argument("--skip-hard", action="store_true")
    parser.add_argument("--limit", type=int, default=None, help="debug: cap number of clips")
    args = parser.parse_args()

    config_path = args.config or str(PROJECT_ROOT / "configs" / ("clap.yaml" if args.backend == "clap" else "qwen_audio.yaml"))
    config = load_config(config_path)
    setup_logging(config.log_level)
    data_root = Path(args.data_root)

    if args.backend == "clap":
        concepts, clips = build_clap_dataset(data_root, args.per_class, args.seed)
        dataset_name = "esc50"
    else:
        concepts, clips = build_qwen_dataset(data_root, args.per_class, args.seed)
        dataset_name = "esc50-core50map"
    if args.limit:
        clips = clips[: args.limit]
    labels = [clip.label for clip in clips]
    print(f"dataset: {len(clips)} clips, {len(concepts)} concepts, {len(set(labels))} classes", flush=True)

    config.experiment.n_trials = args.n_trials
    config.experiment.n_distractors = args.n_distractors
    config.experiment.seed = args.seed
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    space = AssociationSpace.from_parts(config, concepts, prepare=True)
    started = datetime.now().strftime("%Y%m%d_%H%M%S")

    summary = {"backend": args.backend, "dataset": dataset_name, "n_clips": len(clips), "runs": {}}
    primary = run_experiment1(
        space,
        clips,
        labels,
        config=config.experiment,
        dataset_name=dataset_name,
        baseline=config.geometry.baseline,
        output_dir=None,
    )
    primary.save(out_dir, f"exp1_{args.backend}_{dataset_name}_{started}_primary")
    summary["runs"]["primary"] = primary["verdict"]
    print("PRIMARY:", json.dumps(primary["verdict"], indent=2), flush=True)

    if not args.skip_hard:
        config.experiment.n_distractors = args.hard_distractors
        config.experiment.n_trials = args.n_trials
        hard = run_experiment1(
            space,
            clips,
            labels,
            config=config.experiment,
            dataset_name=f"{dataset_name}-hard",
            baseline=config.geometry.baseline,
            output_dir=None,
        )
        hard.save(out_dir, f"exp1_{args.backend}_{dataset_name}_{started}_hard")
        summary["runs"]["hard"] = hard["verdict"]
        print("HARD:", json.dumps(hard["verdict"], indent=2), flush=True)

    summary_path = out_dir / f"summary_{args.backend}_{started}.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("summary:", summary_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
