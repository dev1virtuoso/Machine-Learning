"""Simulation tests: Galbot gripper + silicone grasp scene, force tracking."""
import mujoco
import numpy as np
import pytest

from pdl_openarm.config import EnvConfig, SceneConfig
from pdl_openarm.sim.env import PHASE_ID, GraspEnv
from pdl_openarm.sim.scene import build_model, dump_scene


@pytest.fixture(scope="module")
def env():
    return GraspEnv(EnvConfig(), render=False)


def test_scene_compiles_with_gripper_and_pads():
    model = build_model(SceneConfig())
    for name in ("pdl_object", "pdl_silicone_r", "pdl_silicone_l"):
        assert mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, name) >= 0, name
    for name in ("pdl_silicone_joint_r", "pdl_silicone_joint_l"):
        assert mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name) >= 0, name
    for name in ("pdlg_right_gripper_joint", "pdlg_galbot_gripper_ctrl"):
        kind = mujoco.mjtObj.mjOBJ_JOINT if name.endswith("joint") else mujoco.mjtObj.mjOBJ_ACTUATOR
        assert mujoco.mj_name2id(model, kind, name) >= 0, name
    assert mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, "cam_grasp") >= 0
    # the stock OpenArm right fingers were removed in favour of the Galbot gripper
    assert mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "openarm_right_ee_inner_finger") < 0
    assert model.nq == 32


def test_force_tracking_and_compression(env):
    for force in (8.0, 31.0):
        env.reset((0.0, 0.0), 0.0)
        ep = env.run_episode(force, record_frames=False)
        assert ep.valid, ep.notes
        hold = ep.log["force_n"][ep.log["phase"] == PHASE_ID["hold"]]
        steady = hold[int(0.4 * len(hold)):]
        assert abs(steady.mean() - force) / force < 0.05
        # F = k * (x_left + x_right): the total pad compression follows the force
        compression = float(np.median(ep.log["compression"][ep.log["phase"] == PHASE_ID["hold"]]))
        k = env.cfg.scene.silicone.stiffness
        assert abs(compression - force / k) < 0.3 * (force / k)


def test_object_is_lifted(env):
    env.reset((0.0, 0.0), 0.0)
    z0 = env.object_z()
    ep = env.run_episode(16.0, record_frames=False)
    lift = ep.log["object_z"][ep.log["phase"] == PHASE_ID["lift"]]
    assert lift.max() - z0 > 0.02, ep.notes
    # after release the object is back on the table
    assert abs(ep.log["object_z"][-1] - z0) < 0.02


def test_gripper_only_touches_object_with_pads(env):
    """The fingertips/finger links must not touch the object, only the silicone."""
    violations = []

    def check(e, phase):
        if phase not in ("hold", "lift"):
            return
        for i in range(e.data.ncon):
            contact = e.data.contact[i]
            geoms = (contact.geom1, contact.geom2)
            if e.object_geom not in geoms:
                continue
            other = geoms[0] if geoms[1] == e.object_geom else geoms[1]
            if other in e.pad_geoms:
                continue
            name = mujoco.mj_id2name(e.model, mujoco.mjtObj.mjOBJ_GEOM, other)
            # the table / cell is expected; the gripper's own links are not
            if "gripper" in name or name.startswith("link"):
                violations.append(name)

    env.step_callback = check
    env.reset((0.0, 0.0), 0.0)
    env.run_episode(22.0, record_frames=False)
    env.step_callback = None
    assert not violations, f"object touched by {sorted(set(violations))}"


def test_contact_force_agrees_with_silicone_deflection(env):
    env.reset((0.0, 0.0), 0.0)
    ep = env.run_episode(22.0, record_frames=False)
    mask = ep.log["phase"] == PHASE_ID["hold"]
    steady = ep.log["force_n"][mask][int(0.4 * mask.sum()):]
    sea = ep.log["sea_force"][mask][int(0.4 * mask.sum()):]
    assert abs(np.mean(steady) - np.mean(sea)) < 0.15 * abs(np.mean(steady))


def test_pads_are_the_specified_silicone_geometry():
    cfg = SceneConfig()
    model = build_model(cfg)
    gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "pdl_silicone_geom_r")
    size = model.geom_size[gid]
    assert np.allclose(size, [cfg.silicone.length / 2, cfg.silicone.thickness / 2,
                              cfg.silicone.width / 2])


def test_scene_dump_roundtrip(tmp_path):
    path = dump_scene(SceneConfig(), tmp_path / "scene.xml")
    model = mujoco.MjModel.from_xml_path(path)
    assert model.nbody > 10
