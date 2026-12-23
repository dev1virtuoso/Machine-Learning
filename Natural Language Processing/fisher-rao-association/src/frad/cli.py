"""Command line interface: ``frad <command>``.

The CLI is the reproducible entry point: every paper number can be regenerated
with one command, and ``frad serve`` starts the same engine as an HTTP service.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

from . import __version__
from .config import AppConfig, load_config
from .errors import FradError
from .logging_utils import get_logger, setup_logging
from .types import AudioClip
from .utils import format_float

__all__ = ["main", "build_parser"]

logger = get_logger("cli")


# --------------------------------------------------------------------- helpers
def _json_default(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.floating, np.integer)):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    raise TypeError(type(value).__name__)


def _print_json(payload: Any) -> None:
    print(json.dumps(payload, indent=2, ensure_ascii=False, default=_json_default))


def _print_table(rows: list[dict], columns: list[str]) -> None:
    if not rows:
        print("(empty)")
        return
    widths = {column: max(len(column), *(len(str(row.get(column, ""))) for row in rows)) for column in columns}
    header = "  ".join(column.ljust(widths[column]) for column in columns)
    print(header)
    print("  ".join("-" * widths[column] for column in columns))
    for row in rows:
        print("  ".join(str(row.get(column, "")).ljust(widths[column]) for column in columns))


def _load_space(config: AppConfig, state: str | None = None, inference: bool = True):
    from .manifold.space import AssociationSpace

    space = AssociationSpace.from_config(config, prepare=True)
    if state:
        space.load_state(state)
    elif inference:
        space.prepare_for_inference()
    return space


def _read_audio(args) -> AudioClip:
    clip = AudioClip.from_file(args.audio)
    if args.max_seconds:
        clip = clip.pad_or_trim(float(args.max_seconds))
    return clip


# --------------------------------------------------------------------- commands
def cmd_info(args) -> int:
    from .models.backends import available_backends

    config = load_config(args.config)
    payload = {"version": __version__, "config": config.model_dump(), "backends": available_backends()}
    if args.json:
        _print_json(payload)
        return 0
    print(f"FRAD {__version__}")
    print(f"backend: {config.backend.name}  device={config.backend.device}  dtype={config.backend.dtype}")
    print(f"concepts: {config.concepts.path}")
    print(f"geometry: floor={config.geometry.floor} anchor_mode={config.geometry.anchor_mode} "
          f"calibration={config.geometry.calibration} baseline={config.geometry.baseline}")
    print("backends:")
    for name, status in payload["backends"].items():
        mark = "OK " if status["available"] else "MISS"
        print(f"  [{mark}] {name}: {status['reason']}")
    return 0


def cmd_doctor(args) -> int:
    config = load_config(args.config)
    report: dict[str, Any] = {"version": __version__, "checks": []}

    def check(name: str, ok: bool, detail: str) -> None:
        report["checks"].append({"name": name, "ok": bool(ok), "detail": detail})

    import platform

    check("python", sys.version_info >= (3, 10), platform.python_version())
    for module in ("numpy", "scipy", "soundfile", "pydantic", "yaml"):
        try:
            imported = __import__(module)
            check(module, True, getattr(imported, "__version__", "installed"))
        except ImportError as exc:
            check(module, False, str(exc))
    try:
        from .models.concepts import ConceptSet

        concepts = ConceptSet.from_yaml(config.resolve_path(config.concepts.path))
        check("concepts", True, f"{len(concepts)} concepts from {config.concepts.path}")
    except Exception as exc:
        check("concepts", False, str(exc))
    try:
        from .models.backends import backend_status

        status = backend_status(config.backend.name)
        check(f"backend:{config.backend.name}", status["available"], status["reason"])
    except Exception as exc:
        check(f"backend:{config.backend.name}", False, str(exc))
    try:
        import torch

        check("torch", True, f"{torch.__version__} mps={torch.backends.mps.is_available()} cuda={torch.cuda.is_available()}")
    except ImportError:
        check("torch", True, "not installed (only needed for clap/qwen backends)")
    report["ok"] = all(item["ok"] for item in report["checks"])
    if args.json:
        _print_json(report)
    else:
        for item in report["checks"]:
            print(f"[{'OK ' if item['ok'] else 'FAIL'}] {item['name']:<28} {item['detail']}")
        print(f"\noverall: {'OK' if report['ok'] else 'FAIL'}")
    return 0 if report["ok"] else 1


def cmd_concepts(args) -> int:
    from .models.concepts import ConceptSet

    config = load_config(args.config)
    concepts = ConceptSet.from_yaml(
        config.resolve_path(config.concepts.path), include=config.concepts.include, exclude=config.concepts.exclude
    )
    if args.json:
        _print_json(concepts.to_dict())
        return 0
    rows = [{"id": c.id, "label": c.label, "category": c.category, "token": c.lm_token} for c in concepts]
    _print_table(rows, ["id", "label", "category", "token"])
    print(f"\n{len(concepts)} concepts, fingerprint {concepts.fingerprint()}")
    return 0


def cmd_analyze(args) -> int:
    config = load_config(args.config)
    setup_logging(config.log_level)
    space = _load_space(config, state=args.state)
    clip = _read_audio(args)
    q = space.q_one(clip)
    ranking = space.associate(clip, top_k=args.top, metric=args.metric)
    payload = {
        "clip": clip.to_dict(),
        "backend": space.model.backend.name,
        "entropy_bits": space.geometry.entropy(q),
        "temperature": space.temperature,
        "top_concepts": [item.to_dict() for item in ranking],
        "distribution": [{"concept_id": cid, "p": float(p)} for cid, p in zip(space.concept_ids, q, strict=True)],
    }
    if args.json:
        _print_json(payload)
    else:
        print(f"clip: {clip.id}  backend: {space.model.backend.name}  H(q) = {payload['entropy_bits']:.3f} bits")
        _print_table(
            [
                {
                    "rank": item.rank + 1,
                    "concept": item.label,
                    "p(c|a)": round(item.probability, 4),
                    "d_FR": round(item.distance, 4),
                    "strength": round(item.strength, 4),
                }
                for item in ranking
            ],
            ["rank", "concept", "p(c|a)", "d_FR", "strength"],
        )
    return 0


def cmd_associate(args) -> int:
    config = load_config(args.config)
    setup_logging(config.log_level)
    space = _load_space(config, state=args.state)
    clip = _read_audio(args)
    ranking = space.associate(clip, top_k=args.top, metric=args.metric)
    payload: dict[str, Any] = {
        "clip": clip.to_dict(),
        "metric": args.metric,
        "top_concepts": [item.to_dict() for item in ranking],
    }
    if args.target:
        path = space.association_path(clip, args.target, method=args.method)
        direction = space.directionality(clip, args.target)
        payload["path"] = {
            "target": args.target,
            "method": args.method,
            "length": path.length,
            "baseline_length": path.baseline_length,
            "n_points": int(path.points.shape[0]),
            "points": path.points.round(6).tolist(),
            "metadata": path.metadata,
        }
        payload["directionality"] = direction.to_dict()
        payload["drift_angle"] = space.drift_angle(clip, args.target)
        payload["path_surprise_nats"] = space.path_surprise(path)
    if args.json:
        _print_json(payload)
        return 0
    _print_table(
        [
            {
                "rank": item.rank + 1,
                "concept": item.label,
                "p(c|a)": round(item.probability, 4),
                "distance": round(item.distance, 4),
                "strength": round(item.strength, 4),
            }
            for item in ranking
        ],
        ["rank", "concept", "p(c|a)", "distance", "strength"],
    )
    if args.target:
        print(
            f"\npath to {args.target} ({args.method}): length={payload['path']['length']:.4f} "
            f"(baseline {payload['path']['baseline_length']:.4f}), "
            f"directionality={payload['directionality']['value']:+.4f} "
            f"({payload['directionality']['interpretation']}), "
            f"drift={payload['drift_angle']['angle_rad']:.4f} rad"
        )
    return 0


def cmd_geometry(args) -> int:
    config = load_config(args.config)
    setup_logging(config.log_level)
    space = _load_space(config, state=args.state)
    if len(args.concepts) != 3:
        raise SystemExit("geometry requires exactly three --concepts")
    clip = _read_audio(args) if args.audio else None
    holonomy = space.holonomy(args.concepts)
    payload: dict[str, Any] = {
        "geometry": space.geometry_report(),
        "holonomy": holonomy.to_dict(),
        "gauss_bonnet_consistent": holonomy.gauss_bonnet_relative_error < 1e-6,
        "holonomy_stability": space.holonomy_stability(args.concepts, n_samples=args.stability_samples),
    }
    if clip is not None:
        payload["source"] = clip.id
        payload["distances"] = {
            cid: space.geometry.distance(space.q_one(clip), space.anchor_for(cid)) for cid in args.concepts
        }
        payload["directionality"] = {
            cid: space.directionality(clip, cid).to_dict() for cid in args.concepts
        }
    if args.json:
        _print_json(payload)
        return 0
    print("Fisher-Rao geometry:", json.dumps(payload["geometry"], default=_json_default, indent=2))
    print(
        f"\nholonomy {args.concepts}: angle={holonomy.transport_angle_deg:.3f}°, "
        f"area={holonomy.area:.4f}, angle/area={payload['holonomy']['metadata']['curvature_estimate']:.4f} "
        f"(theory K=0.25), Gauss-Bonnet rel.err={holonomy.gauss_bonnet_relative_error:.2e}"
    )
    print(
        f"stability: curvature ratio {payload['holonomy_stability']['curvature_ratio_mean']:.4f} "
        f"± {payload['holonomy_stability']['curvature_ratio_std']:.4f}"
    )
    return 0


def _build_dataset(args, config: AppConfig):
    """Return ``(space, clips, labels, dataset_name)`` for exp1/fit."""
    from .data.loaders import load_esc50, load_speech_commands, materialize_clips
    from .data.manifest import load_manifest
    from .manifold.space import AssociationSpace
    from .models.concepts import ConceptSet

    dataset = args.dataset
    if dataset == "manifest":
        if not args.manifest:
            raise SystemExit("--manifest is required for dataset=manifest")
        concepts = ConceptSet.from_yaml(
            config.resolve_path(config.concepts.path),
            include=config.concepts.include,
            exclude=config.concepts.exclude,
            prompt_templates=config.concepts.prompt_templates,
        )
        items = load_manifest(args.manifest)
        clips_all = materialize_clips(items, limit=args.limit)
        space = AssociationSpace.from_parts(config, concepts, prepare=True)
        dataset_name = args.name or Path(args.manifest).stem
    elif dataset == "esc50":
        if not args.data_root:
            raise SystemExit("--data-root is required for dataset=esc50")
        concepts, items = load_esc50(args.data_root)
        clips_all = materialize_clips(items, limit=args.limit)
        space = AssociationSpace.from_parts(config, concepts, prepare=True)
        dataset_name = "esc50"
    elif dataset == "speech_commands":
        if not args.data_root:
            raise SystemExit("--data-root is required for dataset=speech_commands")
        concepts, items = load_speech_commands(args.data_root)
        clips_all = materialize_clips(items, limit=args.limit)
        space = AssociationSpace.from_parts(config, concepts, prepare=True)
        dataset_name = "speech_commands"
    else:
        raise SystemExit(f"unknown dataset {dataset!r}")
    labels = [clip.label for clip in clips_all]
    if any(label is None for label in labels):
        raise SystemExit("dataset items are missing concept_id labels")
    if args.train_fraction is not None:
        config.experiment.train_fraction = float(args.train_fraction)
    return space, clips_all, labels, dataset_name


def cmd_exp1(args) -> int:
    from .experiment.exp1 import run_experiment1

    config = load_config(args.config)
    if args.backend:
        config.backend.name = args.backend
    setup_logging(config.log_level)
    space, clips, labels, dataset_name = _build_dataset(args, config)
    human = None
    if args.human_labels:
        human = {}
        for line in Path(args.human_labels).read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            human[str(row["clip_id"])] = str(row["concept_id"])
    results = run_experiment1(
        space,
        clips,
        labels,
        config=config.experiment,
        dataset_name=dataset_name,
        baseline=args.baseline,
        human_choices=human,
        output_dir=args.out or config.output_dir,
        run_latency=not args.no_latency,
    )
    if args.json:
        _print_json({key: value for key, value in results.items() if key != "trials"})
        return 0
    verdict = results["verdict"]
    print(f"\nExperiment 1 — {dataset_name} / {space.model.backend.name}")
    print(f"verdict: {'SUPPORTED' if verdict['supported'] else 'NOT SUPPORTED'}")
    print(
        f"accuracy: Fisher-Rao {verdict['accuracy_fisher']:.4f} vs baseline "
        f"{verdict['accuracy_baseline']:.4f} (diff {verdict['difference']:+.4f}, "
        f"95% CI [{verdict['bootstrap_95_ci'][0]:+.4f}, {verdict['bootstrap_95_ci'][1]:+.4f}])"
    )
    print(f"McNemar exact p = {verdict['pvalue']:.6f} (alpha={verdict['alpha']})")
    print(f"artifacts: {results.get('artifacts', {})}")
    return 0


def cmd_fit(args) -> int:
    from .data.loaders import materialize_clips
    from .data.manifest import load_manifest
    from .manifold.space import AssociationSpace
    from .models.concepts import ConceptSet

    config = load_config(args.config)
    setup_logging(config.log_level)
    concepts = ConceptSet.from_yaml(
        config.resolve_path(config.concepts.path),
        include=config.concepts.include,
        exclude=config.concepts.exclude,
        prompt_templates=config.concepts.prompt_templates,
    )
    items = load_manifest(args.manifest)
    clips = materialize_clips(items, limit=args.limit)
    labels = [clip.label for clip in clips]
    if any(label is None for label in labels):
        raise SystemExit("manifest items are missing concept ids")
    space = AssociationSpace.from_parts(config, concepts, prepare=True)
    report = space.fit(clips, labels)
    out = Path(args.state)
    space.save_state(out)
    payload = {"state": str(out), "fit": report.to_dict(), "geometry": space.geometry_report()}
    if args.json:
        _print_json(payload)
    else:
        print(f"saved state to {out}")
        print(f"temperature={report.temperature:.4f} anchor_mode={report.anchor_mode} n_train={report.n_train}")
        if report.calibration:
            print(
                f"calibration: acc={report.calibration.accuracy:.3f} "
                f"NLL {report.calibration.nll_before:.3f} -> {report.calibration.nll_after:.3f} "
                f"ECE {report.calibration.ece_before:.3f} -> {report.calibration.ece_after:.3f}"
            )
    return 0


def cmd_benchmark(args) -> int:
    from .experiment import benchmark_geometry, benchmark_inference

    config = load_config(args.config)
    setup_logging(config.log_level)
    space = _load_space(config, state=args.state)
    clip = _read_audio(args)
    payload = {
        "backend": space.model.backend.name,
        "device": space.model.backend.device,
        "geometry": benchmark_geometry(space, clip, args.target, repeats=args.repeats),
        "inference": benchmark_inference(space, [clip], repeats=3),
    }
    _print_json(payload) if args.json else print(json.dumps(payload, indent=2, default=_json_default))
    return 0


def cmd_demo(args) -> int:
    """Self-contained demo: synthetic manifold + full experiment 1."""
    from .experiment.exp1 import run_experiment1
    from .manifold.space import AssociationSpace
    from .models.concepts import ConceptSet

    overrides = {
        "backend": {
            "name": "synthetic",
            "device": "cpu",
            "target_sample_rate": 16000,
            "max_audio_seconds": 5.0,
            "synthetic_noise": 2.0,
            "synthetic_sigma": 3.0,
        },
        "geometry": {"anchor_mode": "prototype", "calibration": "temperature", "baseline": "euclidean"},
        "experiment": {"n_trials": 300, "n_distractors": 5, "bootstrap_samples": 1000, "latency_repeats": 200},
        "seed": 0,
    }
    config = load_config(args.config, overrides=overrides)
    setup_logging("WARNING")
    concepts_all = ConceptSet.from_yaml(config.resolve_path(config.concepts.path))
    concepts = concepts_all
    space = AssociationSpace.from_parts(config, concepts, prepare=True)
    rng = np.random.default_rng(config.seed)
    clips, labels = [], []
    for concept in concepts:
        for i in range(8):
            waveform = rng.normal(scale=0.1, size=int(1.0 * 16000)).astype(np.float32)
            clip = AudioClip.from_array(
                waveform,
                16000,
                id=f"{concept.id}_{i}",
                label=concept.id,
                metadata={"concept_id": concept.id},
            )
            clips.append(clip)
            labels.append(concept.id)
    results = run_experiment1(
        space, clips, labels, config=config.experiment, dataset_name="synthetic-demo", baseline="euclidean"
    )
    verdict = results["verdict"]
    print(f"FRAD demo — {len(concepts)} concepts, {len(clips)} clips")
    print(f"verdict: {'SUPPORTED' if verdict['supported'] else 'NOT SUPPORTED'}")
    print(
        f"accuracy: Fisher-Rao {verdict['accuracy_fisher']:.3f} vs Euclidean "
        f"{verdict['accuracy_baseline']:.3f} (p={verdict['pvalue']:.4f})"
    )
    print(f"calibration: {results['fit']['calibration'] and results['fit']['calibration']['usable']}")
    print(f"holonomy curvature ratio: {results['holonomy']['mean_curvature_ratio']:.4f} (theory 0.25)")
    print(f"examples: {[item['label'] for item in results['examples'][0]['fisher_top'][:3]]}")
    if args.out:
        paths = results.save(args.out, "demo")
        print(f"artifacts: {paths}")
    return 0


def cmd_serve(args) -> int:
    import uvicorn

    config = load_config(args.config)
    config.log_level = args.log_level or config.log_level
    setup_logging(config.log_level)
    from .api.app import create_app

    app = create_app(config, state=args.state)
    uvicorn.run(app, host=args.host, port=args.port, log_level=config.log_level.lower())
    return 0


# --------------------------------------------------------------------- parser
def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="frad",
        description="Fisher-Rao association dynamics: geometry of audio-to-concept association.",
    )
    parser.add_argument("--version", action="version", version=f"frad {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    def add_config(p: argparse.ArgumentParser, state: bool = True) -> None:
        p.add_argument("--config", help="YAML config path (defaults to the built-in defaults)")
        p.add_argument("--json", action="store_true", help="machine-readable JSON output")
        if state:
            p.add_argument("--state", help="load fitted calibration/anchors state (.npz)")

    p = sub.add_parser("info", help="show configuration and backend availability")
    add_config(p, state=False)
    p.set_defaults(func=cmd_info)

    p = sub.add_parser("doctor", help="check environment, concepts and model availability")
    add_config(p, state=False)
    p.set_defaults(func=cmd_doctor)

    p = sub.add_parser("concepts", help="list the concept vocabulary")
    add_config(p, state=False)
    p.set_defaults(func=cmd_concepts)

    p = sub.add_parser("analyze", help="predict the concept distribution for an audio file")
    add_config(p)
    p.add_argument("--audio", required=True)
    p.add_argument("--top", type=int, default=10)
    p.add_argument("--metric", default="fisher", choices=["fisher", "chordal", "euclidean", "embedding"])
    p.add_argument("--max-seconds", type=float, default=None)
    p.set_defaults(func=cmd_analyze)

    p = sub.add_parser("associate", help="rank associations and optionally trace one path")
    add_config(p)
    p.add_argument("--audio", required=True)
    p.add_argument("--top", type=int, default=10)
    p.add_argument("--metric", default="fisher", choices=["fisher", "chordal", "euclidean", "embedding"])
    p.add_argument("--target", help="concept id whose association path is traced")
    p.add_argument("--method", default="geodesic", choices=["geodesic", "chordal", "euclidean", "relaxation"])
    p.add_argument("--max-seconds", type=float, default=None)
    p.set_defaults(func=cmd_associate)

    p = sub.add_parser("geometry", help="holonomy, curvature and directionality of a concept triple")
    add_config(p)
    p.add_argument("--concepts", nargs=3, required=True)
    p.add_argument("--audio", help="optional source audio for directionality")
    p.add_argument("--stability-samples", type=int, default=64)
    p.add_argument("--max-seconds", type=float, default=None)
    p.set_defaults(func=cmd_geometry)

    p = sub.add_parser("exp1", help="run experiment 1 (geodesic vs flat baseline)")
    add_config(p, state=False)
    p.add_argument("--dataset", default="manifest", choices=["manifest", "esc50", "speech_commands"])
    p.add_argument("--manifest")
    p.add_argument("--data-root")
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--name", default=None)
    p.add_argument("--baseline", default=None, choices=["euclidean", "embedding", "chordal"])
    p.add_argument("--out", default=None)
    p.add_argument("--backend", default=None, choices=["synthetic", "clap", "qwen_audio"])
    p.add_argument("--train-fraction", type=float, default=None)
    p.add_argument("--human-labels", default=None, help="JSONL with {'clip_id','concept_id'} human choices")
    p.add_argument("--no-latency", action="store_true")
    p.set_defaults(func=cmd_exp1)

    p = sub.add_parser("fit", help="fit calibration/anchors and persist a serving state")
    add_config(p, state=False)
    p.add_argument("--manifest", required=True)
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--state", required=True)
    p.set_defaults(func=cmd_fit)

    p = sub.add_parser("benchmark", help="measure geometry and inference latency")
    add_config(p)
    p.add_argument("--audio", required=True)
    p.add_argument("--target", default=None)
    p.add_argument("--repeats", type=int, default=100)
    p.add_argument("--max-seconds", type=float, default=None)
    p.set_defaults(func=cmd_benchmark)

    p = sub.add_parser("demo", help="self-contained synthetic demonstration (no downloads)")
    p.add_argument("--config", default=None)
    p.add_argument("--out", default=None)
    p.set_defaults(func=cmd_demo)

    p = sub.add_parser("serve", help="start the HTTP service")
    p.add_argument("--config", default=None)
    p.add_argument("--state", default=None)
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8000)
    p.add_argument("--log-level", default=None)
    p.set_defaults(func=cmd_serve)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return int(args.func(args) or 0)
    except FradError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        return 130


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
