"""Simulation tests: scene composition, force tracking, no self-collision."""
import mujoco
import numpy as np
import pytest

from pdl_openarm.config import EnvConfig, SceneConfig
from pdl_openarm.sim.env import PHASE_ID, PressEnv
from pdl_openarm.sim.scene import build_model, dump_scene


@pytest.fixture(scope="module")
def env():
    return PressEnv(EnvConfig(), render=False)


def test_scene_compiles_with_pdl_entities():
    model = build_model(SceneConfig())
    for name in ("pdl_pad", "pdl_tool_mount", "pdl_tool_tip", "pdl_tool_foam"):
        if name.startswith("pdl_tool_"):
            kind = mujoco.mjtObj.mjOBJ_GEOM if name in ("pdl_tool_tip", "pdl_tool_foam") else mujoco.mjtObj.mjOBJ_BODY
        else:
            kind = mujoco.mjtObj.mjOBJ_BODY
        assert mujoco.mj_name2id(model, kind, name) >= 0, name
    assert mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, "cam_side") >= 0
    # the arm, the plate, the tool joint and the lifter are all present
    assert model.nq == 20


def test_force_tracking_and_compression(env):
    for force in (8.0, 31.0):
        env.reset((0.0, 0.0), 0.0)
        ep = env.run_episode(force, record_frames=False)
        assert ep.valid, ep.notes
        hold = ep.log["force_n"][ep.log["phase"] == PHASE_ID["hold"]]
        steady = hold[int(0.4 * len(hold)):]
        assert abs(steady.mean() - force) / force < 0.05
        compression = float(ep.log["compression"].max())
        expected = force / env.cfg.scene.tool.stiffness
        assert abs(compression - expected) < 0.3 * expected


def test_tip_only_touches_the_plate(env):
    """A regression test for the self-collision that plagued the tool mounting."""
    violations = []

    def check(e, phase):
        if phase != "hold":
            return
        for i in range(e.data.ncon):
            contact = e.data.contact[i]
            if e.tip_geom in (contact.geom1, contact.geom2):
                other = contact.geom2 if contact.geom1 == e.tip_geom else contact.geom1
                name = mujoco.mj_id2name(e.model, mujoco.mjtObj.mjOBJ_GEOM, other)
                if name != "pdl_pad_geom":
                    violations.append(name)

    env.step_callback = check
    env.reset((0.0, 0.0), 0.0)
    env.run_episode(22.0, record_frames=False)
    env.step_callback = None
    assert not violations, f"tool tip collided with {sorted(set(violations))}"


def test_contact_force_agrees_with_sea_deflection(env):
    env.reset((0.0, 0.0), 0.0)
    ep = env.run_episode(22.0, record_frames=False)
    steady = ep.log["force_n"][-200:]
    sea = ep.log["sea_force"][-200:]
    # the measured wrench and the series-elastic deflection must agree
    assert abs(np.mean(steady) - np.mean(sea)) < 0.15 * abs(np.mean(steady))


def test_scene_dump_roundtrip(tmp_path):
    path = dump_scene(SceneConfig(), tmp_path / "scene.xml")
    model = mujoco.MjModel.from_xml_path(path)
    assert model.nbody > 10
