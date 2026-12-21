"""Command line interface.

Examples
--------
::

    mtg lexicon-check
    mtg parse "Every man who runs sleeps."
    mtg world new --seed 7 --out data/world.json
    mtg ground "Every teacher runs." --world-id w0007
    mtg verify --facts facts.txt --claim "Anna likes Ben."
    mtg data build --n-worlds 20 --out data/corpus
    mtg extract --data data/corpus --features data/features
    mtg train --features data/features --out artifacts/probes
    mtg evaluate --data data/corpus --features data/features --probes artifacts/probes
    mtg serve --port 8000
    mtg demo            # fully offline, no model download
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Optional

import typer

from . import __version__
from .app import GroundingSystem
from .backends.registry import build_backend
from .config import Config
from .data import (
    build_dataset,
    load_dataset,
    read_jsonl,
    save_dataset,
)
from .evaluate import evaluate_all, evaluate_probes, save_report
from .lexicon import load_lexicon
from .parser import ChartParser
from .probes.extract import ExtractConfig, extract_features
from .probes.train import ProbeTrainConfig, train_probes
from .terms import beta_normalize, pretty
from .worlds import World, generate_world, induct_model

app = typer.Typer(
    add_completion=False,
    no_args_is_help=True,
    help="Model-theoretic grounding for language models.",
)
world_app = typer.Typer(no_args_is_help=True, help="Create and inspect finite worlds.")
data_app = typer.Typer(no_args_is_help=True, help="Build datasets and probe features.")
app.add_typer(world_app, name="world")
app.add_typer(data_app, name="data")

CONFIG_OPTION = typer.Option(None, "--config", "-c", help="YAML config file.")
LEXICON_OPTION = typer.Option(None, "--lexicon", help="Lexicon YAML (default from config).")
JSON_OPTION = typer.Option(False, "--json", help="Emit machine readable JSON.")


def _config(config: Optional[str], lexicon: Optional[str] = None) -> Config:
    cfg = Config.load(config)
    if lexicon:
        cfg.data["paths"]["lexicon"] = lexicon
    return cfg


def _echo(payload: Any, as_json: bool) -> None:
    if as_json:
        typer.echo(json.dumps(payload, indent=2, default=str))
    else:
        typer.echo(json.dumps(payload, indent=2, default=str))


def _fail(message: str, code: int = 2) -> None:
    typer.echo(f"error: {message}", err=True)
    raise typer.Exit(code)


# ---------------------------------------------------------------------------
# Basics
# ---------------------------------------------------------------------------


@app.command()
def version() -> None:
    """Print the package version."""
    typer.echo(f"mtg {__version__}")


@app.command()
def info(
    config: Optional[str] = CONFIG_OPTION,
    no_model: bool = typer.Option(False, "--no-model", help="Do not load the encoder."),
    json_out: bool = JSON_OPTION,
) -> None:
    """Show the active configuration and available artifacts."""
    cfg = _config(config)
    system = GroundingSystem.create(cfg, load_model=not no_model)
    _echo(system.status().to_json(), json_out)


@app.command("lexicon-check")
def lexicon_check(
    lexicon: Optional[str] = LEXICON_OPTION,
    config: Optional[str] = CONFIG_OPTION,
    json_out: bool = JSON_OPTION,
) -> None:
    """Type-check every lexical entry against its category."""
    cfg = _config(config, lexicon)
    lex = load_lexicon(cfg.path("paths.lexicon"))
    problems = lex.validate()
    payload = {"stats": lex.stats(), "problems": problems}
    _echo(payload, json_out)
    if problems:
        raise typer.Exit(1)


@app.command()
def parse(
    text: str = typer.Argument(..., help="Sentence to parse."),
    lexicon: Optional[str] = LEXICON_OPTION,
    config: Optional[str] = CONFIG_OPTION,
    max_parses: int = typer.Option(8, help="Number of derivations to keep."),
    tree: bool = typer.Option(False, "--tree", help="Print the proof tree."),
    json_out: bool = JSON_OPTION,
) -> None:
    """Parse a sentence into typed logical forms."""
    cfg = _config(config, lexicon)
    lex = load_lexicon(cfg.path("paths.lexicon"))
    parser = ChartParser(lex, max_parses=max_parses)
    result = parser.parse(text)
    payload = {
        "text": text,
        "reason": result.reason,
        "oov": result.oov,
        "n_parses": len(result.parses),
        "parses": [
            {
                "lf": pretty(beta_normalize(p.term)),
                "type": str(p.sem_type),
                "rules": p.rules,
                "constituents": p.constituents(),
            }
            for p in result.parses
        ],
    }
    _echo(payload, json_out)
    if tree:
        typer.echo("")
        for parse in result.parses:
            typer.echo(parse.derivation_text())
            typer.echo("")


# ---------------------------------------------------------------------------
# Worlds
# ---------------------------------------------------------------------------


@world_app.command("new")
def world_new(
    seed: int = typer.Option(0, help="Random seed."),
    out: Optional[str] = typer.Option(None, help="Write the world as JSON."),
    n_entities: int = typer.Option(3),
    n_nouns: int = typer.Option(2),
    n_attributes: int = typer.Option(2),
    n_transitive: int = typer.Option(2),
    config: Optional[str] = CONFIG_OPTION,
    json_out: bool = JSON_OPTION,
) -> None:
    """Generate a random finite world and its natural-language description."""
    cfg = _config(config)
    lex = load_lexicon(cfg.path("paths.lexicon"))
    world = generate_world(
        seed=seed,
        lexicon=lex,
        n_entities=n_entities,
        n_nouns=n_nouns,
        n_attributes=n_attributes,
        n_transitive=n_transitive,
    )
    payload = world.to_json()
    if out:
        path = Path(out)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    _echo(payload, json_out)
    if not json_out:
        typer.echo("\nFacts:")
        typer.echo(world.context_text())


@world_app.command("show")
def world_show(
    world_id: str = typer.Argument(..., help="World identifier."),
    data: Optional[str] = typer.Option(None, "--data", help="Dataset directory."),
    config: Optional[str] = CONFIG_OPTION,
    json_out: bool = JSON_OPTION,
) -> None:
    """Print one world from a dataset directory."""
    cfg = _config(config)
    directory = Path(data) if data else cfg.path("paths.data")
    rows = read_jsonl(directory / "worlds.jsonl")
    for row in rows:
        if row.get("id") == world_id:
            world = World.from_json(row)
            _echo(world.to_json(), json_out)
            if not json_out:
                typer.echo(world.context_text())
            return
    _fail(f"world {world_id!r} not found in {directory}")


@world_app.command("from-facts")
def world_from_facts(
    facts_file: str = typer.Argument(..., help="One fact per line."),
    out: Optional[str] = typer.Option(None, help="Write the induced model as JSON."),
    config: Optional[str] = CONFIG_OPTION,
    json_out: bool = JSON_OPTION,
) -> None:
    """Induce a finite model from atomic natural-language facts."""
    cfg = _config(config)
    lex = load_lexicon(cfg.path("paths.lexicon"))
    parser = ChartParser(lex)
    lines = Path(facts_file).read_text(encoding="utf-8").splitlines()
    model, ledger = induct_model(lines, lex, parser)
    payload = {"model": model.to_json(), "ledger": ledger.to_json()}
    if out:
        Path(out).write_text(json.dumps(payload, indent=2), encoding="utf-8")
    _echo(payload, json_out)


# ---------------------------------------------------------------------------
# Grounding
# ---------------------------------------------------------------------------


def _load_system(
    config: Optional[str],
    backend: Optional[str],
    probes: Optional[str],
    data: Optional[str],
    load_model: bool = True,
) -> GroundingSystem:
    overrides: Dict[str, Any] = {}
    if backend:
        overrides["backend"] = {"kind": backend}
        if backend == "hash":
            overrides["backend"]["layers"] = [0]
    if probes:
        overrides.setdefault("paths", {})["probes"] = probes
    if data:
        overrides.setdefault("paths", {})["data"] = data
    cfg = Config.load(config, overrides or None)
    return GroundingSystem.create(cfg, load_model=load_model)


@app.command()
def ground(
    text: str = typer.Argument(..., help="Claim to ground."),
    world_id: Optional[str] = typer.Option(None, "--world-id"),
    data: Optional[str] = typer.Option(None, "--data", help="Dataset directory with worlds."),
    probes: Optional[str] = typer.Option(None, "--probes", help="Probe bundle directory."),
    backend: Optional[str] = typer.Option(None, "--backend", help="qwen | hash | auto."),
    config: Optional[str] = CONFIG_OPTION,
    no_probes: bool = typer.Option(False, "--no-probes", help="Symbolic check only."),
    json_out: bool = JSON_OPTION,
) -> None:
    """Ground a claim against a world and print the verdict."""
    system = _load_system(config, backend, probes, data)
    try:
        result = system.ground(text, world_id=world_id, use_probes=not no_probes)
    except KeyError as exc:
        _fail(str(exc))
        return
    _echo(result.to_json(), json_out)
    if not json_out:
        typer.echo("")
        typer.echo(f"verdict     : {result.status} ({result.reason})")
        typer.echo(f"logical form: {result.lf}")
        typer.echo(f"model check : {result.symbolic.status} {result.symbolic.reason}")
        if result.probe:
            typer.echo(f"probe       : {result.probe.get('label')} p(true)={result.probe.get('p_true'):.3f}")
        typer.echo("explanation :")
        for line in result.explanation:
            typer.echo(f"  - {line}")


@app.command()
def verify(
    claim: str = typer.Option(..., "--claim", help="Claim to verify."),
    facts: Optional[str] = typer.Option(None, "--facts", help="File with one fact per line."),
    world_id: Optional[str] = typer.Option(None, "--world-id"),
    data: Optional[str] = typer.Option(None, "--data"),
    probes: Optional[str] = typer.Option(None, "--probes"),
    backend: Optional[str] = typer.Option(None, "--backend"),
    config: Optional[str] = CONFIG_OPTION,
    json_out: bool = JSON_OPTION,
) -> None:
    """Verify a claim either against a stored world or against supplied facts."""
    system = _load_system(config, backend, probes, data)
    if facts:
        lines = [
            row for row in Path(facts).read_text(encoding="utf-8").splitlines() if row.strip()
        ]
        result = system.verify(lines, claim)
    else:
        result = system.ground(claim, world_id=world_id)
    _echo(result.to_json(), json_out)
    if not json_out:
        typer.echo(f"{result.status}: {result.reason}")
        for line in result.explanation:
            typer.echo(f"  - {line}")


@app.command()
def generate(
    prompt: str = typer.Option(..., "--prompt", help="Generation prompt."),
    world_id: Optional[str] = typer.Option(None, "--world-id"),
    data: Optional[str] = typer.Option(None, "--data"),
    probes: Optional[str] = typer.Option(None, "--probes"),
    backend: Optional[str] = typer.Option(None, "--backend"),
    max_new_tokens: int = typer.Option(64, "--max-new-tokens"),
    config: Optional[str] = CONFIG_OPTION,
    json_out: bool = JSON_OPTION,
) -> None:
    """Generate text with the frozen model and ground every sentence."""
    system = _load_system(config, backend, probes, data)
    world = system.require_world(world_id)
    payload = system.generate(prompt, world, max_new_tokens=max_new_tokens, verify=True)
    _echo(payload, json_out)
    if not json_out:
        typer.echo(payload["completion"])
        for claim in payload["claims"]:
            typer.echo(f"  [{claim['status']:12s}] {claim['text']}  ({claim['reason']})")


# ---------------------------------------------------------------------------
# Data / probes
# ---------------------------------------------------------------------------


@data_app.command("build")
def data_build(
    out: Optional[str] = typer.Option(None, help="Output directory."),
    n_worlds: Optional[int] = typer.Option(None, help="Number of worlds."),
    items_per_world: Optional[int] = typer.Option(None),
    seed: int = typer.Option(0),
    config: Optional[str] = CONFIG_OPTION,
    json_out: bool = JSON_OPTION,
) -> None:
    """Generate a dataset of claims with exact model-derived labels."""
    cfg = _config(config)
    lexicon = load_lexicon(cfg.path("paths.lexicon"))
    settings = cfg.section("data")
    n_worlds = n_worlds or int(settings.get("n_worlds", 60))
    items_per_world = items_per_world or int(settings.get("items_per_world", 15))
    world_kwargs = {
        key: settings[key]
        for key in (
            "n_entities",
            "n_nouns",
            "n_attributes",
            "n_intransitive",
            "n_transitive",
            "closed_world_facts",
            "include_places",
            "relation_density",
            "attribute_density",
        )
        if key in settings
    }
    items, worlds, stats = build_dataset(
        n_worlds=n_worlds,
        items_per_world=items_per_world,
        seed=seed,
        lexicon=lexicon,
        world_kwargs=world_kwargs,
        include_ill_typed=bool(settings.get("include_ill_typed", True)),
    )
    directory = Path(out) if out else cfg.path("paths.data")
    manifest = save_dataset(directory, items, worlds, stats)
    _echo(manifest, json_out)


@data_app.command("stats")
def data_stats(
    data: Optional[str] = typer.Option(None, "--data"),
    config: Optional[str] = CONFIG_OPTION,
    json_out: bool = JSON_OPTION,
) -> None:
    """Show dataset statistics."""
    cfg = _config(config)
    directory = Path(data) if data else cfg.path("paths.data")
    items, worlds = load_dataset(directory)
    counts: Dict[str, int] = {}
    templates: Dict[str, int] = {}
    for item in items:
        counts[item.gold_verdict] = counts.get(item.gold_verdict, 0) + 1
        templates[item.template] = templates.get(item.template, 0) + 1
    _echo(
        {
            "items": len(items),
            "worlds": len(worlds),
            "verdicts": counts,
            "templates": templates,
            "splits": {
                split: sum(1 for i in items if i.split == split)
                for split in ("train", "val", "test")
            },
        },
        json_out,
    )


@app.command()
def extract(
    data: Optional[str] = typer.Option(None, "--data"),
    features: Optional[str] = typer.Option(None, "--features"),
    backend: Optional[str] = typer.Option(None, "--backend", help="qwen | hash | auto."),
    layers: Optional[str] = typer.Option(None, "--layers", help="Comma separated layer indices."),
    config: Optional[str] = CONFIG_OPTION,
    json_out: bool = JSON_OPTION,
) -> None:
    """Encode the dataset once and cache probe features."""
    cfg = _config(config)
    lexicon = load_lexicon(cfg.path("paths.lexicon"))
    items, _ = load_dataset(Path(data) if data else cfg.path("paths.data"))
    backend_spec = dict(cfg.section("backend"))
    if backend:
        backend_spec = {"kind": backend}
        if backend == "hash":
            backend_spec["layers"] = [0]
    encoder = build_backend(backend_spec)
    requested_layers = None
    if layers:
        requested_layers = [int(x) for x in layers.split(",") if x.strip()]
    else:
        configured = cfg.get("probe.layers")
        requested_layers = [int(x) for x in configured] if configured else None
    feature_set = extract_features(
        items,
        encoder,
        lexicon,
        ExtractConfig(layers=requested_layers),
        verbose=not json_out,
    )
    directory = Path(features) if features else cfg.path("paths.features")
    feature_set.save(directory)
    _echo(
        {
            "features": str(directory),
            "shape": list(feature_set.feat.shape),
            "layers": feature_set.layers,
            "stats": feature_set.stats,
            "backend": feature_set.backend_info,
        },
        json_out,
    )


@app.command()
def train(
    features: Optional[str] = typer.Option(None, "--features"),
    out: Optional[str] = typer.Option(None, "--out"),
    epochs: Optional[int] = typer.Option(None),
    seed: Optional[int] = typer.Option(None),
    config: Optional[str] = CONFIG_OPTION,
    json_out: bool = JSON_OPTION,
) -> None:
    """Train the type, denotation and verity probes on cached features."""
    from .probes.extract import FeatureSet

    cfg = _config(config)
    directory = Path(features) if features else cfg.path("paths.features")
    feature_set = FeatureSet.load(directory)
    settings = cfg.section("probe")
    train_config = ProbeTrainConfig(
        epochs=int(epochs or settings.get("epochs", 40)),
        batch_size=int(settings.get("batch_size", 64)),
        lr=float(settings.get("lr", 3e-3)),
        weight_decay=float(settings.get("weight_decay", 1e-2)),
        hidden=int(settings.get("hidden", 256)),
        dropout=float(settings.get("dropout", 0.1)),
        embed_dim=int(settings.get("embed_dim", 64)),
        seed=int(seed if seed is not None else settings.get("seed", 0)),
        device=str(settings.get("device", "auto")),
        patience=int(settings.get("patience", 8)),
        verbose=not json_out,
    )
    output = Path(out) if out else cfg.path("paths.probes")
    bundle, report = train_probes(feature_set, output, train_config)
    _echo(
        {
            "output": str(output),
            "parameters": bundle.n_params(),
            "report": report,
        },
        json_out,
    )


@app.command()
def evaluate(
    data: Optional[str] = typer.Option(None, "--data"),
    features: Optional[str] = typer.Option(None, "--features"),
    probes: Optional[str] = typer.Option(None, "--probes"),
    report: Optional[str] = typer.Option(None, "--report"),
    split: str = typer.Option("test"),
    backend: Optional[str] = typer.Option(None, "--backend", help="qwen | hash | auto."),
    config: Optional[str] = CONFIG_OPTION,
    json_out: bool = JSON_OPTION,
) -> None:
    """Evaluate probes and end-to-end grounding, and write a markdown report."""
    from .probes.extract import FeatureSet

    cfg = _config(config)
    lexicon = load_lexicon(cfg.path("paths.lexicon"))
    items, worlds = load_dataset(Path(data) if data else cfg.path("paths.data"))
    feature_set = FeatureSet.load(Path(features) if features else cfg.path("paths.features"))
    probe_dir = Path(probes) if probes else cfg.path("paths.probes")
    from .probes.bundle import ProbeBundle

    bundle = ProbeBundle.load(probe_dir)
    backend_spec = dict(cfg.section("backend"))
    if backend:
        backend_spec = {"kind": backend}
        if backend == "hash":
            backend_spec["layers"] = [0]
    encoder = build_backend(backend_spec)
    system = GroundingSystem(lexicon, encoder, bundle, cfg, worlds)
    payload = evaluate_all(items, worlds, feature_set, bundle, system.grounder, split=split)
    payload["probe_summary"] = evaluate_probes(feature_set, bundle, worlds, split=split)
    report_path = Path(report) if report else cfg.path("paths.reports") / "eval.md"
    save_report(payload, report_path)
    if json_out:
        typer.echo(json.dumps(payload, indent=2, default=str))
    else:
        typer.echo(report_path.read_text(encoding="utf-8"))
        typer.echo(f"\nwrote {report_path}")


@app.command()
def pipeline(
    data: Optional[str] = typer.Option(None, "--data"),
    features: Optional[str] = typer.Option(None, "--features"),
    probes: Optional[str] = typer.Option(None, "--probes"),
    report: Optional[str] = typer.Option(None, "--report"),
    backend: Optional[str] = typer.Option(None, "--backend", help="qwen | hash."),
    n_worlds: Optional[int] = typer.Option(None),
    items_per_world: Optional[int] = typer.Option(None),
    seed: int = typer.Option(0),
    config: Optional[str] = CONFIG_OPTION,
    json_out: bool = JSON_OPTION,
) -> None:
    """Run the whole recipe: build data, extract features, train, evaluate."""
    cfg = _config(config)
    lexicon = load_lexicon(cfg.path("paths.lexicon"))
    settings = dict(cfg.section("data"))
    world_kwargs = {
        key: settings[key]
        for key in (
            "n_entities",
            "n_nouns",
            "n_attributes",
            "n_intransitive",
            "n_transitive",
            "closed_world_facts",
            "include_places",
            "relation_density",
            "attribute_density",
        )
        if key in settings
    }
    items, worlds, stats = build_dataset(
        n_worlds=int(n_worlds or settings.get("n_worlds", 60)),
        items_per_world=int(items_per_world or settings.get("items_per_world", 15)),
        seed=seed,
        lexicon=lexicon,
        world_kwargs=world_kwargs,
        include_ill_typed=bool(settings.get("include_ill_typed", True)),
    )
    data_dir = Path(data) if data else cfg.path("paths.data")
    save_dataset(data_dir, items, worlds, stats)
    typer.echo(f"dataset: {len(items)} items, coverage {stats['coverage']:.3f}")

    backend_kind = backend or str(cfg.get("backend.kind", "auto"))
    backend_spec = dict(cfg.section("backend"))
    if backend_kind == "hash":
        backend_spec = {"kind": "hash"}
    elif backend:
        backend_spec = {**backend_spec, "kind": backend}
    encoder = build_backend(backend_spec)
    typer.echo(f"backend: {encoder.name} ({encoder.hidden_size}d, layers {list(encoder.layers)})")

    requested = cfg.get("probe.layers") or None
    feature_set = extract_features(
        items,
        encoder,
        lexicon,
        ExtractConfig(layers=[int(x) for x in requested] if requested else None),
        verbose=not json_out,
    )
    feature_dir = Path(features) if features else cfg.path("paths.features")
    feature_set.save(feature_dir)
    typer.echo(f"features: {feature_set.feat.shape}")

    probe_settings = cfg.section("probe")
    train_config = ProbeTrainConfig(
        epochs=int(probe_settings.get("epochs", 40)),
        batch_size=int(probe_settings.get("batch_size", 64)),
        lr=float(probe_settings.get("lr", 3e-3)),
        weight_decay=float(probe_settings.get("weight_decay", 1e-2)),
        hidden=int(probe_settings.get("hidden", 256)),
        dropout=float(probe_settings.get("dropout", 0.1)),
        embed_dim=int(probe_settings.get("embed_dim", 64)),
        seed=int(probe_settings.get("seed", 0)),
        device=str(probe_settings.get("device", "auto")),
        patience=int(probe_settings.get("patience", 8)),
        verbose=not json_out,
    )
    probe_dir = Path(probes) if probes else cfg.path("paths.probes")
    bundle, train_report = train_probes(feature_set, probe_dir, train_config)
    typer.echo(f"probes: {bundle.n_params():,} parameters")

    system = GroundingSystem(lexicon, encoder, bundle, cfg, worlds)
    payload = evaluate_all(items, worlds, feature_set, bundle, system.grounder, split="test")
    payload["train"] = train_report
    payload["data"] = stats
    report_path = Path(report) if report else cfg.path("paths.reports") / "eval.md"
    save_report(payload, report_path)
    if json_out:
        typer.echo(json.dumps(payload, indent=2, default=str))
    else:
        typer.echo(report_path.read_text(encoding="utf-8"))
        typer.echo(f"\nwrote {report_path}")


# ---------------------------------------------------------------------------
# Serving, demo, selftest
# ---------------------------------------------------------------------------


@app.command()
def serve(
    host: Optional[str] = typer.Option(None, "--host"),
    port: Optional[int] = typer.Option(None, "--port"),
    config: Optional[str] = CONFIG_OPTION,
) -> None:
    """Start the HTTP API (uvicorn)."""
    import os

    import uvicorn

    cfg = _config(config)
    if config:
        os.environ["MTG_CONFIG"] = str(config)
    uvicorn.run(
        "mtg.api.main:app",
        host=host or str(cfg.get("server.host", "127.0.0.1")),
        port=int(port or cfg.get("server.port", 8000)),
    )


@app.command()
def demo(
    config: Optional[str] = CONFIG_OPTION,
    seed: int = typer.Option(0),
    n_worlds: int = typer.Option(6),
    items_per_world: int = typer.Option(12),
) -> None:
    """Offline end-to-end demo (hash backend, no downloads)."""
    cfg = Config.load(
        config,
        {
            "backend": {"kind": "hash"},
            "data": {"n_worlds": n_worlds},
            # the demo must never overwrite the reference artifacts
            "paths": {
                "data": "data/demo",
                "features": "data/demo/features",
                "probes": "artifacts/demo",
            },
        },
    )
    lexicon = load_lexicon(cfg.path("paths.lexicon"))
    items, worlds, stats = build_dataset(
        n_worlds=n_worlds,
        items_per_world=items_per_world,
        seed=seed,
        lexicon=lexicon,
        world_kwargs={"n_entities": 3, "n_transitive": 2},
    )
    typer.echo(f"1/4 dataset: {len(items)} claims across {len(worlds)} worlds "
               f"(coverage {stats['coverage']:.2%})")
    encoder = build_backend({"kind": "hash"})
    feature_set = extract_features(items, encoder, lexicon, ExtractConfig())
    typer.echo(f"2/4 features: {feature_set.feat.shape}")
    bundle, _ = train_probes(
        feature_set,
        cfg.path("paths.probes"),
        ProbeTrainConfig(epochs=30, hidden=128, embed_dim=32),
    )
    typer.echo(f"3/4 probes: {bundle.n_params():,} parameters")
    system = GroundingSystem(lexicon, encoder, bundle, cfg, worlds)
    world = worlds[0]
    typer.echo(f"\n4/4 grounding against world {world.world_id}:")
    typer.echo(world.context_text()[:400] + " ...\n")
    payload = evaluate_all(items, worlds, feature_set, bundle, system.grounder, split="test")
    typer.echo(f"probe type accuracy : {payload['probes']['type']['accuracy']}")
    typer.echo(f"verity accuracy     : {payload['probes']['verity']['accuracy']}")
    typer.echo(f"grounding status acc: {payload['grounding']['combined']['status_accuracy']}")
    typer.echo("")
    examples = [item for item in items if item.world_id == world.world_id][:4]
    for item in examples:
        result = system.ground(item.claim, world)
        typer.echo(
            f"  {item.claim:38s} -> {result.status:14s} "
            f"(gold: {item.gold_verdict}, {result.reason})"
        )


@app.command()
def selftest(config: Optional[str] = CONFIG_OPTION) -> None:
    """Check lexicographic, syntactic and semantic invariants."""
    cfg = _config(config)
    system = GroundingSystem.create(cfg, load_model=False, load_probes=False)
    problems = system.selftest()
    if problems:
        for problem in problems:
            typer.echo(f"FAIL: {problem}", err=True)
        raise typer.Exit(1)
    typer.echo("selftest ok")
    typer.echo(f"lexicon: {system.lexicon.stats()['entries']} entries, "
               f"{system.lexicon.stats()['words']} words")


def main() -> None:
    app()


if __name__ == "__main__":  # pragma: no cover
    main()
