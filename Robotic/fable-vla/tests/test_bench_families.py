"""Tests for the semantic-conflict suite: families, ambiguity, mechanics, YAML."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

import fable.continual.evaluator as evaluator_mod
import fable.data.sim as sim_mod
import fable.data.tasks as tasks_mod
from fable.bench.families import (
    DualObjectTabletopSim,
    SUITE_NAME,
    build_suite,
    calibrate_suite,
    make_tabletop_sim,
    render_observation,
    semantic_benchmark_mode,
)
from fable.bench.families import load_suite
from fable.data.render import render_state as stock_render_state
from fable.data.sim import TabletopSim
from fable.data.spec import TaskSpec
from fable.data.tasks import build_task_dataset

ROOT = Path(__file__).resolve().parents[1]


# --------------------------------------------------------------------------------------
# Suite construction
# --------------------------------------------------------------------------------------
def test_suite_has_five_families_and_owned_conflict_axes():
    suite = build_suite()
    assert suite.name == SUITE_NAME
    names = [f.name for f in suite.families]
    assert names == ["appearance", "goal", "sequence", "distractor", "heldout"]
    for family in suite.families:
        assert 2 <= len(family.tasks) <= 3, family.name
        assert family.conflict_axis.strip()
        assert family.description.strip()
    assert len(suite.tasks) == 10
    assert len(suite.heldout_tasks) == 3
    assert len(suite.calibration_tasks) == 2
    # heldout tasks are never part of the training stream
    stream = {t.name for t in suite.tasks}
    assert not stream & {t.name for t in suite.heldout_tasks}


def test_instructions_are_unique_and_slots_deterministic():
    a = build_suite()
    b = build_suite()
    instructions = [t.instruction for t in a.tasks]
    assert len(set(instructions)) == len(instructions), "each stream task needs a distinct instruction"
    assert all(t.instruction.strip() for t in a.tasks)
    assert [t.slot for t in a.tasks] == list(range(len(a.tasks)))
    assert [t.slot for t in a.tasks] == [t.slot for t in b.tasks]
    assert [t.name for t in a.tasks] == [t.name for t in b.tasks]
    assert a.slot_count == len(a.tasks) + len(a.calibration_tasks) + len(a.heldout_tasks)


def test_summary_is_declarative():
    suite = build_suite()
    summary = suite.summary()
    assert summary["n_tasks"] == 10 and summary["n_families"] == 5
    assert summary["families"][1]["name"] == "goal"
    assert summary["families"][1]["instructions"] == [
        "Put the red cube in the sink.",
        "Put the red cube on the table.",
    ]


def test_yaml_roundtrip_matches_built_suite():
    path = ROOT / "benchmarks" / "semantic_conflict.yaml"
    assert path.exists(), "benchmarks/semantic_conflict.yaml must ship with the suite"
    loaded = load_suite(path)
    built = build_suite()
    assert [t.name for t in loaded.tasks] == [t.name for t in built.tasks]
    assert [t.instruction for t in loaded.tasks] == [t.instruction for t in built.tasks]
    assert [t.slot for t in loaded.tasks] == [t.slot for t in built.tasks]
    assert [t.name for t in loaded.heldout_tasks] == [t.name for t in built.heldout_tasks]
    assert [(f.name, f.heldout) for f in loaded.families] == [(f.name, f.heldout) for f in built.families]


def test_openarm_suite_is_a_protocol_with_the_same_axes():
    import yaml

    path = ROOT / "benchmarks" / "openarm_suite.yaml"
    assert path.exists(), "the physical-arm protocol must ship with the suite"
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    assert raw["status"] == "protocol-only-not-run", "the hardware suite must not claim executed results"
    sim = build_suite()
    assert [f["name"] for f in raw["families"]] == [f.name for f in sim.families]
    assert raw["protocol"]["episodes_per_task"] >= 50
    assert tuple(raw["protocol"]["seeds"]) == (0, 1, 2)
    assert len(raw["safety_notes"]) >= 5
    joined = " ".join(raw["safety_notes"]).lower()
    for keyword in ("e-stop", "workspace", "speed", "payload"):
        assert keyword in joined, f"openarm safety notes must mention {keyword!r}"
    # every hardware task declares an instruction, a success criterion and a target
    for family in raw["families"]:
        for task in family["tasks"]:
            assert task["instruction"].strip()
            assert task["success"].strip()
            assert "target_receptacle" in task


def test_subset_is_deterministic_and_compact():
    suite = build_suite()
    small = suite.subset(families=["appearance", "goal"], tasks_per_family=2)
    assert [t.name for t in small.tasks] == [
        "appearance_grasp_red_cube",
        "appearance_push_green_cylinder",
        "goal_red_cube_sink",
        "goal_red_cube_table",
    ]
    # heldout family is preserved, and slots stay contiguous
    assert small.heldout_tasks
    assert [t.slot for t in small.tasks] == list(range(len(small.tasks)))


# --------------------------------------------------------------------------------------
# The goal family: identical pixels, different instruction / success predicate
# --------------------------------------------------------------------------------------
def test_goal_family_initial_observations_are_pixel_identical():
    suite = build_suite()
    sink, table = [t for t in suite.tasks if t.family == "goal"]
    # identical scene description except the receptacle/instruction
    for attr in ("mode", "shape", "color", "size", "mixed"):
        assert getattr(sink, attr) == getattr(table, attr), attr
    assert [r[0] for r in sink.receptacles] == [r[0] for r in table.receptacles]
    assert sink.goal != table.goal
    assert sink.instruction != table.instruction

    sim_sink, sim_table = make_tabletop_sim(sink), make_tabletop_sim(table)
    state_sink = sim_sink.reset(3, np.random.default_rng(11))
    state_table = sim_table.reset(3, np.random.default_rng(11))
    assert np.array_equal(state_sink.obj, state_table.obj)
    assert np.array_equal(state_sink.grip, state_table.grip)
    assert not np.allclose(state_sink.goal, state_table.goal)

    img_sink = render_observation(state_sink, sink, size=64)
    img_table = render_observation(state_table, table, size=64)
    rms = float(np.sqrt(np.mean((img_sink - img_table) ** 2)))
    assert rms <= 1e-6, f"goal-conflict initial observations must be identical, RMS={rms}"


def test_goal_family_success_predicate_differs_only_by_receptacle():
    suite = build_suite()
    sink, table = [t for t in suite.tasks if t.family == "goal"]
    sim_sink, sim_table = make_tabletop_sim(sink), make_tabletop_sim(table)
    state_sink = sim_sink.reset(2, np.random.default_rng(3))
    state_table = sim_table.reset(2, np.random.default_rng(3))
    # put the object at the *sink* in both scenes: only the sink-task may succeed
    for state in (state_sink, state_table):
        state.obj = np.tile(np.asarray(sink.goal, dtype=np.float32), (2, 1))
        state.gripped = np.array([True, True])
    assert sim_sink.success(state_sink).all()
    assert not sim_table.success(state_table).any()
    # ... and at the table only the table-task may succeed
    for state in (state_sink, state_table):
        state.obj = np.tile(np.asarray(table.goal, dtype=np.float32), (2, 1))
    assert not sim_sink.success(state_sink).any()
    assert sim_table.success(state_table).all()


# --------------------------------------------------------------------------------------
# Sequence family: identical scene/final arrangement, different required order
# --------------------------------------------------------------------------------------
def test_sequence_family_is_order_conditioned():
    suite = build_suite()
    first, second = [t for t in suite.tasks if t.family == "sequence"]
    assert first.first_object == 0 and second.first_object == 1
    assert first.goal == second.goal and first.second_goal == second.second_goal
    sim_a = make_tabletop_sim(first)
    assert isinstance(sim_a, DualObjectTabletopSim)
    state_a = sim_a.reset(2, np.random.default_rng(5))
    state_a2 = sim_a.reset(2, np.random.default_rng(5))
    assert np.array_equal(state_a.obj, state_a2.obj)
    assert np.array_equal(state_a.obj2, state_a2.obj2)
    img_a = render_observation(state_a, first, size=64)
    # the two sequence tasks render identically (same scene, same goals)
    sim_b = make_tabletop_sim(second)
    state_b = sim_b.reset(2, np.random.default_rng(5))
    img_b = render_observation(state_b, second, size=64)
    assert float(np.sqrt(np.mean((img_a - img_b) ** 2))) <= 1e-6
    # the expert solves both order variants
    assert sim_a.expert_success_rate(8, np.random.default_rng(0)) >= 0.8
    assert sim_b.expert_success_rate(8, np.random.default_rng(0)) >= 0.8
    # order is enforced: the same final arrangement under the wrong first object fails
    state = sim_b.reset(2, np.random.default_rng(1))
    state.obj = np.tile(np.asarray(second.goal, dtype=np.float32), (2, 1))
    state.obj2 = np.tile(np.asarray(second.second_goal, dtype=np.float32), (2, 1))
    state.phase = np.zeros(2, dtype=np.int64)  # first object never placed
    state.released = np.zeros(2, dtype=bool)
    assert not sim_b.success(state).any()


# --------------------------------------------------------------------------------------
# Distractor family
# --------------------------------------------------------------------------------------
def test_distractor_rendering_adds_salient_objects_without_changing_the_goal():
    suite = build_suite()
    clean, clutter = [t for t in suite.tasks if t.family == "distractor"][:2]
    assert clean.goal == clutter.goal
    # the instructions differ only in wording about the clutter; the target is unchanged
    assert "red cube" in clean.instruction and "red cube" in clutter.instruction
    assert clean.instruction != clutter.instruction
    sim = make_tabletop_sim(clean)
    state = sim.reset(2, np.random.default_rng(2))
    img_clean = render_observation(state, clean, size=64)
    img_clutter = render_observation(state, clutter, size=64)
    assert float(np.sqrt(np.mean((img_clean - img_clutter) ** 2))) > 0.01
    # success criterion is unchanged: an object placed in the goal succeeds in both
    base = sim.reset(2, np.random.default_rng(2))
    base.obj = np.tile(np.asarray(clean.goal, dtype=np.float32), (2, 1))
    base.gripped = np.array([True, True])
    sim_clutter = make_tabletop_sim(clutter)
    assert sim.success(base).all()
    assert sim_clutter.success(base).all()


# --------------------------------------------------------------------------------------
# Expert sanity + renderer fallback + context restoration
# --------------------------------------------------------------------------------------
def test_scripted_expert_solves_every_suite_task():
    suite = build_suite()
    report = calibrate_suite(suite, n_episodes=8)
    assert set(report) == {
        t.name for t in suite.calibration_tasks + suite.tasks + suite.heldout_tasks
    }
    bad = {k: v for k, v in report.items() if v["expert_success"] < 0.8}
    assert not bad, f"expert cannot solve: {bad}"


def test_context_patches_and_restores_stock_pipeline():
    saved = (
        sim_mod.render_state,
        tasks_mod.render_state,
        tasks_mod.TabletopSim,
        evaluator_mod.TabletopSim,
        sim_mod.TabletopSim.rollout,
    )
    with semantic_benchmark_mode() as recorder:
        assert sim_mod.render_state is render_observation
        assert tasks_mod.render_state is render_observation
        assert tasks_mod.TabletopSim is make_tabletop_sim
        assert evaluator_mod.TabletopSim is make_tabletop_sim
        assert len(recorder.records) == 0
    restored = (
        sim_mod.render_state,
        tasks_mod.render_state,
        tasks_mod.TabletopSim,
        evaluator_mod.TabletopSim,
        sim_mod.TabletopSim.rollout,
    )
    assert restored == saved
    # ... also when the body raises
    with pytest.raises(RuntimeError):
        with semantic_benchmark_mode():
            raise RuntimeError("boom")
    assert sim_mod.render_state is saved[0] and tasks_mod.TabletopSim is saved[2]


def test_legacy_specs_render_with_the_stock_renderer():
    spec = TaskSpec(name="legacy", slot=0, mode="grasp", shape="cube", color="red",
                    size=0.07, goal=(0.8, 0.2))
    sim = TabletopSim(spec)
    state = sim.reset(2, np.random.default_rng(0))
    assert np.array_equal(render_observation(state, spec, 64), stock_render_state(state, spec, 64))


def test_sequence_dataset_builds_inside_the_context():
    suite = build_suite()
    spec = [t for t in suite.tasks if t.family == "sequence"][0]
    with semantic_benchmark_mode():
        dataset = build_task_dataset(spec, 6, image_size=64, horizon=8, seed=4)
    assert dataset.images.shape == (6, 3, 64, 64)
    assert dataset.actions.shape == (6, 8, 3)
    assert (dataset.slots == spec.slot).all()
    assert 0.0 <= dataset.images.min() and dataset.images.max() <= 1.0
