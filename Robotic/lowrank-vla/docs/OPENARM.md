# The OpenArm v2 MuJoCo digital twin

This document describes the real-embodiment backend that turns the project from
an abstract-kinematics study into a closed-loop evaluation on the OpenArm v2
digital twin. It complements [`METHOD.md`](METHOD.md) (the learning method) and
[`DEPLOYMENT.md`](DEPLOYMENT.md) (the hardware path).

## Why a digital twin, and what it changes

The original experiments ran on two idealised serial arms described by screw
data. Joint limits, link inertias, actuator behaviour and collision geometry
were all idealised. The OpenArm backend replaces the target arm with the
**official OpenArm v2 MJCF** from [`enactic/openarm_mujoco`](https://github.com/enactic/openarm_mujoco),
which contains:

* the real 7-DoF kinematic chain and joint ranges (`joint1` `[-1.3963, 3.4907]`
  rad, wrist joints at ±0.7854 rad, …);
* real link masses and inertia tensors from the CAD;
* convex-hull collision meshes for every link and the gripper;
* the official position actuators with their `kp`/`kv` gains and force limits
  (`±40 N·m` shoulder, `±27 N·m` elbow, `±7 N·m` wrist);
* the OpenArm Cell environment: table, white sheet, frame, lighting and the
  official camera set.

Consequently the Jacobian used for the analytic projection baseline is
`mj_jacSite` of the real model at the real grasp point, not a symbolic Jacobian
of idealised links. The `rho` diagnostic and the projection baseline are
therefore measured on the embodiment that the deployment code talks to.

## What is loaded, exactly

`lowrank_vla.sim.openarm.spec.build_spec` loads the official XML via MuJoCo's
`MjSpec` API and adds this project's task layer programmatically. The official
files are never copied or modified; the version is pinned by the
`openarm-mujoco` dependency.

| model (`openarm.model`) | official entry point |
|---|---|
| `cell` (default) | `v2/cell/cell.xml` — OpenArm Cell, table + cameras |
| `bimanual` | `v2/bimanual/bimanual.xml` — dual arm, no table |
| `pedestal` | `v2/pedestal/pedestal.xml` — single-arm pedestal |

The task layer adds:

1. **A grasp-point site** `openarm_{side}_tool_point` on
   `openarm_{side}_ee_base_link`. The official control site
   (`right_ee_control_point`) sits at the EE base; the grasp point between the
   finger tips is `openarm.tool_offset = -0.09 m` along the EE local z axis.
2. **Two task objects** (`openarm_task_target`, `openarm_task_distractor`),
   each with a free joint and *two* geoms: a 4 cm box and a 4 cm cylinder.
   The env toggles which geom is visible, so the instruction's shape attribute
   is grounded in the image. Collision always uses the box geom: under the Cell
   contact parameters a cylinder-sheet contact sinks slowly, while the box is
   stable. This is documented rather than hidden; it affects contact geometry,
   not the reach task.
3. **The official Cell cameras and lighting**, untouched.

Arm self-collision is disabled for tractability: the Cell arm carries many
convex collision meshes per link, and the task is a reach-to-pre-grasp, not
contact-rich manipulation. Arm-vs-table and arm-vs-object collisions are still
resolved; the choice is recorded here and in `LIMITATIONS.md`.

The other arm is not driven: it is held at the `home` keyframe. This is the
"single-arm component" usage of the bimanual cell model, and it keeps the
standard environment (table, walls, camera) intact.

### Axis conventions

The arm's natural grasp orientation (fingers forward at home) is
`arm.task_rotation = R(home)`. The tool point is then 9 cm in front of the EE
base site. This is deliberately different from the analytic `S6` arm, whose
tool points down (`DOWN_ROTATION`): each embodiment has its own physical
grasp orientation, and the canonical action is still a 6-D end-effector twist.

## Actuation: position and torque

`openarm.control_mode` selects the controller:

* `position` — the official `<position>` actuators. `ctrl` is a joint target;
  MuJoCo applies the official `kp`/`kv` gains and enforces the official force
  limits. This is the default for data generation and evaluation.
* `effort` — the same actuators are converted to torque motors at runtime
  (`gainprm=1`, `biastype=NONE`, `ctrlrange=forcerange`), and the loop applies
  a clipped PD torque `tau = kp(q* - q) - kv q̇` through `ctrl`. This mirrors
  the hardware's MIT mode. `OpenArmModel.step_targets` reports the saturation
  fraction against the official force ranges.

Both modes expose the same `step_targets(q_target, gripper_target)` interface,
so the environment, the expert and the evaluation code are independent of the
choice.

## Physics loop and episode semantics

* Physics timestep: the model's `0.001 s`.
* Control period: `openarm.control_dt = 0.02 s` (`substeps = 20`).
* A VLA action is a joint-position delta; the environment clips it to
  `sim.dq_max` and applies `q_target = clip(q + Δq)`.
* The gripper activation `g ∈ [0, 1]` maps linearly to a finger target between
  `GRIPPER_OPEN = 0.0` and `GRIPPER_CLOSED = -0.70`.
* Collisions are resolved by MuJoCo. The environment counts **table contacts**
  and **unintended object contacts** (gripper–object contacts are intended) and
  reports them, with the actuator saturation fraction, in every `info` dict.

## Task and success criterion

Two 4 cm objects sit on the white sheet (`z = 1.0095 m`) inside the Cell:

* a **target** and a **distractor**, differing in colour (`red`/`blue`) and
  shape (`cube`/`cylinder`);
* the instruction names the target by its attributes, in the same closed
  vocabulary as the source arm;
* **success** is a final grasp-point distance below 2 cm to a point 5 cm above
  the target object's centre **and** a closed gripper command.

The 5 cm hover offset is deliberate: the task is *reach-to-grasp-pose*, not a
contact-rich grasp. The expert reaches it in closed loop inside the same
physics; a 2.5 cm offset made the finger tips collide with the object and
turned the task into pushing, which is a different (and much harder) problem
reserved for future work.

## Observations

* Camera: `camera_ceiling` by default (the official Cell overview camera),
  `camera_head_left/right` and `camera_wrist_*` are also available.
* The renderer draws at `openarm.render_size = 320 px` square, then applies a
  fixed world-space crop (`openarm.crop`) and bilinearly resizes to
  `openarm.image_size` (96 px). The crop is computed from the camera's actual
  intrinsics/extrinsics read from the model, so it stays correct if the camera
  changes.
* Native MuJoCo OpenGL rendering is the primary path. On headless machines
  without a GL context, a NumPy projector-based fallback renders the same
  geometry with the same camera matrices; the run metadata records
  `render_backend = native | numpy` so results are never silently mixed.

## Diagnostics emitted by the twin

Every rollout returns, in addition to task metrics:

| field | meaning |
|---|---|
| `limit_hits` | number of joints within 0.01 rad of a mechanical limit |
| `table_contacts` | contacts between arm geoms and the table/sheet |
| `object_contacts` | unintended contacts between arm body and task objects |
| `actuator_saturation` | max `|force| / force_limit` over the seven joints |
| `max_contact_force` | peak contact force (N) during the control period |
| `render_backend` | `native` or `numpy` |

These are what turn a success-rate drop into an explanation ("the projection
baseline lost 12 points because 15 % of steps saturate the wrist actuators and
8 % of episodes hit a joint limit"), and they are reported next to every
baseline in `results/REPORT.md`.

## Verification

`lvla openarm-check` checks the installation and the physics on the target
machine:

```bash
lvla openarm-check --out results/openarm_check --episodes 8
```

It verifies that the MJCF loads, that the grasp-point Jacobian matches finite
differences (`< 1e-4`), that the expert reaches sampled goals, that the camera
renders and that the crop contains the workspace. The pytest suite contains the
same checks plus position/effort control tests (`tests/test_openarm.py`).

## Integration with the rest of the code

Only two seams exist:

1. `sim/embodiments.make_arm("OPENARM")` returns an `OpenArmModel` implementing
   the `Embodiment` protocol (FK, Jacobian, limits, `twist_to_joint_velocity`),
   so the projection initialisation and the theory instantiation work unchanged.
2. `sim/envs.make_env` returns `OpenArmCellEnv` instead of `TabletopEnv` for a
   MuJoCo arm; the episode format, the training loop, the theory and the analysis
   are backend-agnostic.

This is what allows the same `lvla pretrain / adapt / sweep / analyze` commands
to run on the analytic source arm and the OpenArm target arm.
