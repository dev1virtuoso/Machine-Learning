"""World generation, dataset generation, and the grammar round-trip."""

from __future__ import annotations

from mtg.data import (
    TEMPLATES,
    build_dataset,
    canonical_key,
    load_dataset,
    save_dataset,
)


def test_world_generation_is_deterministic(lexicon):
    from mtg.worlds import generate_world

    first = generate_world(seed=11, lexicon=lexicon)
    second = generate_world(seed=11, lexicon=lexicon)
    assert first.model.fingerprint() == second.model.fingerprint()
    assert first.facts == second.facts
    assert first.model.validate() == []


def test_every_generated_fact_parses(lexicon, parser):
    from mtg.worlds import generate_world

    for seed in (0, 1, 2, 3):
        world = generate_world(seed=seed, lexicon=lexicon, n_entities=3)
        for fact in world.facts:
            assert parser.parse(fact).ok, f"fact does not parse: {fact}"


def test_all_templates_round_trip(lexicon, parser):
    """Every template's surface sentence must parse back to its logical form."""
    import random

    from mtg.terms import beta_normalize
    from mtg.worlds import generate_world

    world = generate_world(seed=5, lexicon=lexicon, n_entities=3, n_transitive=2)
    rng = random.Random(0)
    for name, template in TEMPLATES.items():
        sentence, gold = template(rng, world)
        parsed = parser.parse(sentence)
        assert parsed.ok, f"{name}: no parse for {sentence}"
        assert canonical_key(parsed.best.term) == canonical_key(beta_normalize(gold)), (
            f"{name}: parse differs from specification for {sentence}"
        )


def test_dataset_is_balanced_and_covered(lexicon):
    items, worlds, stats = build_dataset(
        n_worlds=6, items_per_world=9, seed=2, lexicon=lexicon,
        world_kwargs={"n_entities": 3, "n_transitive": 2},
    )
    assert stats["coverage"] > 0.9
    verdicts = {item.gold_verdict for item in items}
    assert {"true", "false", "undefined", "ill_typed"} <= verdicts
    assert all(item.split in ("train", "val", "test") for item in items)
    assert {item.world_id for item in items} == {world.world_id for world in worlds}


def test_dataset_labels_match_model(lexicon):

    from mtg.terms import beta_normalize

    items, worlds, _ = build_dataset(
        n_worlds=3, items_per_world=6, seed=4, lexicon=lexicon,
        world_kwargs={"n_entities": 3, "n_transitive": 2},
    )
    by_id = {world.world_id: world for world in worlds}
    for item in items:
        if item.gold_verdict == "ill_typed":
            continue
        world = by_id[item.world_id]
        parsed = __import__("mtg.parser", fromlist=["ChartParser"]).ChartParser(
            lexicon
        ).parse(item.claim)
        check = world.model.check(beta_normalize(parsed.best.term))
        assert check.status == item.gold_verdict, item.claim


def test_dataset_roundtrip_on_disk(tmp_path, lexicon):
    items, worlds, stats = build_dataset(
        n_worlds=2, items_per_world=6, seed=6, lexicon=lexicon,
        world_kwargs={"n_entities": 2, "n_transitive": 1},
    )
    save_dataset(tmp_path, items, worlds, stats)
    restored_items, restored_worlds = load_dataset(tmp_path)
    assert len(restored_items) == len(items)
    assert len(restored_worlds) == len(worlds)
    assert restored_items[0].claim == items[0].claim


def test_world_induction_recovers_atoms(lexicon, parser):
    from mtg.worlds import generate_world, induct_model

    world = generate_world(seed=9, lexicon=lexicon, n_entities=2, n_transitive=1,
                           include_places=False)
    model, ledger = induct_model(world.facts, lexicon, parser)
    assert ledger.errors == []
    source = set(world.model.truth_table())
    induced = set(model.truth_table())
    missing = source - induced
    assert not missing, f"induction lost atoms: {sorted(missing)[:5]}"
