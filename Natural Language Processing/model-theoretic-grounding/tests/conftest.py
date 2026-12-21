"""Shared fixtures: lexicon, parser, a fixed world, and a tiny trained system."""

from __future__ import annotations

from pathlib import Path

import pytest

from mtg.backends.hash import HashBackend
from mtg.config import Config
from mtg.data import build_dataset
from mtg.lexicon import load_lexicon
from mtg.model import Model
from mtg.parser import ChartParser
from mtg.probes.extract import ExtractConfig, extract_features
from mtg.probes.train import ProbeTrainConfig, train_probes
from mtg.types import E, Fun, T
from mtg.worlds import World

REPO_ROOT = Path(__file__).resolve().parents[1]
LEXICON_PATH = REPO_ROOT / "configs" / "lexicon" / "core.yaml"


@pytest.fixture(scope="session")
def lexicon():
    return load_lexicon(LEXICON_PATH)


@pytest.fixture(scope="session")
def parser(lexicon):
    return ChartParser(lexicon)


def _fixed_model() -> Model:
    model = Model(name="test-world")
    for name in ("anna", "ben", "cara"):
        model.add_entity(name)
    for noun in ("man", "woman", "teacher", "child", "doctor"):
        model.declare(noun, Fun(E, T))
    for attr in ("tall", "happy"):
        model.declare(attr, Fun(E, T))
    model.declare("run", Fun(E, T))
    model.declare("sleep", Fun(E, T))
    model.declare("like", Fun(E, Fun(E, T)))
    model.declare("see", Fun(E, Fun(E, T)))
    model.declare("garden", Fun(E, T))
    model.add_entity("place_garden")
    model.assert_tuple("garden", "place_garden")
    model.declare("in", Fun(E, Fun(E, T)))

    model.assert_tuple("man", "anna")
    model.assert_tuple("man", "ben")
    model.assert_tuple("woman", "cara")
    model.assert_tuple("teacher", "anna")
    model.assert_tuple("tall", "anna")
    model.assert_tuple("run", "anna")
    model.assert_tuple("run", "ben")
    model.assert_tuple("sleep", "cara")
    model.assert_tuple("like", "anna", "ben")
    model.assert_tuple("see", "ben", "cara")
    model.assert_tuple("in", "anna", "place_garden")
    return model


@pytest.fixture(scope="session")
def fixed_world() -> World:
    model = _fixed_model()
    world = World(world_id="test-world", model=model, facts=["Anna runs."], seed=7)
    return world


@pytest.fixture(scope="session")
def tiny_bundle(tmp_path_factory, lexicon):
    """A fully trained (tiny) system on the hash backend, built once."""
    config = Config(
        {
            "backend": {"kind": "hash"},
            "data": {"n_worlds": 6, "items_per_world": 10},
            "probe": {"epochs": 8, "hidden": 64, "embed_dim": 16},
        },
        root=REPO_ROOT,
    )
    items, worlds, stats = build_dataset(
        n_worlds=6, items_per_world=10, seed=3, lexicon=lexicon,
        world_kwargs={"n_entities": 3, "n_transitive": 2},
    )
    backend = HashBackend(hidden_size=64)
    features = extract_features(items, backend, lexicon, ExtractConfig())
    directory = tmp_path_factory.mktemp("probes")
    bundle, _ = train_probes(
        features, directory, ProbeTrainConfig(epochs=8, hidden=64, embed_dim=16, seed=0)
    )
    return {
        "items": items,
        "worlds": worlds,
        "stats": stats,
        "backend": backend,
        "features": features,
        "bundle": bundle,
        "config": config,
    }
