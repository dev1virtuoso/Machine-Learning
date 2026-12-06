"""Tests for the procedural data layer: renderer, simulator, expert, datasets."""

import numpy as np
import pytest

from fable.data.render import render_state
from fable.data.sim import TabletopSim
from fable.data.spec import STREAM_TASKS, pretrain_tasks
from fable.data.tasks import build_task_dataset


def test_stream_has_five_distinct_tasks():
    assert len(STREAM_TASKS) == 5
    assert len({t.name for t in STREAM_TASKS}) == 5
    assert {t.mode for t in STREAM_TASKS} == {"grasp", "push"}
    # the two push tasks must have their own instruction slots
    assert len({t.slot for t in STREAM_TASKS}) == 5


def test_pretrain_tasks_are_different_from_stream():
    pre = pretrain_tasks(5)
    assert len(pre) == 5
    assert all(t.mixed for t in pre)
    assert all(t.name not in {s.name for s in STREAM_TASKS} for t in pre)


def test_renderer_shapes_and_range():
    sim = TabletopSim(STREAM_TASKS[0])
    state = sim.reset(4, np.random.default_rng(0))
    images = render_state(state, STREAM_TASKS[0], size=64)
    assert images.shape == (4, 3, 64, 64)
    assert images.dtype == np.float32
    assert 0.0 <= images.min() and images.max() <= 1.0


def test_render_is_deterministic():
    sim = TabletopSim(STREAM_TASKS[1])
    state = sim.reset(2, np.random.default_rng(3))
    a = render_state(state, STREAM_TASKS[1], size=64)
    b = render_state(state, STREAM_TASKS[1], size=64)
    assert np.array_equal(a, b)


def test_render_reflects_gripper_motion():
    sim = TabletopSim(STREAM_TASKS[0])
    state = sim.reset(1, np.random.default_rng(4))
    before = render_state(state, STREAM_TASKS[0], size=96)
    state.grip = state.grip + np.array([[0.2, 0.0]], dtype=np.float32)
    after = render_state(state, STREAM_TASKS[0], size=96)
    assert np.abs(before - after).mean() > 1e-3


@pytest.mark.parametrize("task", STREAM_TASKS, ids=[t.name for t in STREAM_TASKS])
def test_expert_solves_each_task(task):
    sim = TabletopSim(task)
    rate = sim.expert_success_rate(64, np.random.default_rng(0))
    assert rate >= 0.9, f"expert only solved {rate:.2f} of {task.name}"


def test_dataset_shapes_and_dtypes():
    ds = build_task_dataset(STREAM_TASKS[0], 32, 64, 8, seed=0)
    assert ds.images.shape == (32, 3, 64, 64)
    assert ds.actions.shape == (32, 8, 3)
    assert ds.slots.shape == (32,)
    assert ds.images.dtype == np.float32 and ds.actions.dtype == np.float32
    assert ds.horizon == 8
    assert len(list(ds.batches(8, shuffle=False))) == 4


def test_dataset_is_deterministic():
    a = build_task_dataset(STREAM_TASKS[2], 16, 64, 8, seed=7)
    b = build_task_dataset(STREAM_TASKS[2], 16, 64, 8, seed=7)
    assert np.array_equal(a.images, b.images)
    assert np.array_equal(a.actions, b.actions)


def test_push_dynamics():
    spec = STREAM_TASKS[2]
    sim = TabletopSim(spec)
    state = sim.reset(64, np.random.default_rng(5))
    start = state.obj.copy()
    for _ in range(6):
        state = sim.step(state, sim.expert_action(state))
    moved = np.linalg.norm(state.obj - start, axis=1)
    assert moved.mean() > 0.02, "the push expert did not move the object"


def test_grasp_requires_closing_the_gripper():
    spec = STREAM_TASKS[0]
    sim = TabletopSim(spec)
    state = sim.reset(8, np.random.default_rng(6))
    state.obj = state.grip + np.array([[0.02, 0.0]], dtype=np.float32)
    open_action = np.tile(np.array([[0.0, 0.0, -1.0]], dtype=np.float32), (8, 1))
    opened = sim.step(state, open_action)
    assert not opened.gripped.any(), "opening the gripper must not grasp"
    closed_action = np.tile(np.array([[0.0, 0.0, 1.0]], dtype=np.float32), (8, 1))
    closed = sim.step(state, closed_action)
    assert closed.gripped.all(), "closing next to the object must grasp"


def test_step_scale():
    sim = TabletopSim(STREAM_TASKS[0])
    state = sim.reset(4, np.random.default_rng(7))
    state.grip[:] = 0.5
    out = sim.step(state, np.tile(np.array([[1.0, 0.0, -1.0]], dtype=np.float32), (4, 1)))
    assert np.allclose(out.grip[:, 0], 0.5 + sim.step_scale, atol=1e-6)
