# Robot layer — implementation notes, assumptions and known gaps

Scope: `fable/robot/{kinematics,safety,mock,openarm,ros2_types,base}.py`,
`scripts/openarm_smoke.py`, `tests/test_robot_*.py`.  Owner: robot subsystem.

## Verification status (important)

* Everything in this subsystem is verified against **software test doubles only**:
  the NumPy tabletop twin, arm models transcribed into `configs/robots/*.yaml`,
  and `FakeRos2`.  **No physical OpenArm was available while this was written, so
  no hardware test is claimed anywhere in the repository.**
* The on-robot acceptance gate is
  `python3 scripts/openarm_smoke.py --config configs/robots/openarm_v2.yaml --execute`
  (default `--dry-run`).  `--fake-ros2` exists only to exercise the script's
  ROS branch on a laptop; it is not evidence about the robot.
* Measured in this repo (deterministic, `python3 -m pytest tests/test_robot_*.py -q`):
  analytic Jacobian vs central differences ≤ 1e-10; 100/100 FK→IK round trips
  from ±0.15 rad perturbations on `openarm_v2` (mean 4.4 iterations); 113 robot
  tests pass in ≈10 s.

## Frames, units and conventions (unchanged across the layer)

* World/base frame = `base_link`, ROS REP-103 (+X forward, +Y left, +Z up).
* Joint angles rad, lengths m, time monotonic ns.
* `RobotCommand.eef_delta` is a **world-frame** Cartesian delta (not tool-frame);
  IK preserves the current tool orientation (documented in `kinematics.py`).
* `RobotCommand.gripper` is normalised `[0, 1]`, `0 = closed`, `1 = open`.

## Deviations / decisions worth knowing

1. **`eef_frame` is an alias for the last chain child.**  Both shipped models
   declare `eef_frame: arm_end_link` while the last joint's `child` is `link7`.
   The loader assumes a **zero fixed transform** between them (the
   `openarm_description` leaf link convention) and records a warning.  Verify
   with TF on the robot (`openarm_smoke.py` FK-vs-TF check) before trusting FK.

2. **The shipped Cartesian envelope does not contain every joint-space pose.**
   `FK(nominal_posture)` for `openarm_v2` is ≈ `(0.18, -0.31, -0.28)` m, i.e. its
   z is below `workspace.min[2] = -0.05` / `table_z = -0.02`.  Consequently the
   safety supervisor enforces the workspace AABB (`+ table_z`) on **Cartesian
   commands only**; joint-space commands are governed by joint limits, the
   per-tick joint step and the joint-velocity scale, and `kinematics` is used for
   a *diagnostic* FK-vs-state consistency warning (never a clamp).  Enforcing the
   AABB on joint commands would freeze the arm at its nominal posture.
   **Action before a real deployment:** reconcile `workspace.*` in
   `configs/robots/*.yaml` (or `safety.workspace_*`) with the actual mounting;
   the current values look like they were copied from a different cell frame.

3. **Gripper normalisation direction.**  `configs/robots/*.yaml` says
   "`g in [0, 1]` maps to joint angle `g * normalised_lower`", with
   `normalised_lower = -0.7854`, `normalised_upper = 0`.  `GripperSpec` follows
   that explicit statement (so `g=0` (closed) → `normalised_upper`, `g=1` (open) →
   `normalised_lower`) and generalises it to a linear blend.  Which physical end
   is open is *not* derivable from the config alone; verify on hardware by
   commanding `g=1` and `g=0` and watching the fingers (the smoke script only
   checks that the gripper moves, not the direction).  If the direction is
   inverted, swap `normalised_lower/upper` in the model file (preferred) rather
   than special-casing the backend.

4. **Mock twin mapping.**  The twin cannot use the world frame directly (the 2-D
   simulator lives in `[0, 1]^2`), so at `connect()` it deterministically picks a
   well-conditioned, reachable joint configuration (`TwinAnchor`) inside the
   declared workspace envelope and maps table `(x, y)` onto a 0.18 m world box
   around it, with a fixed tool orientation.  Tool `z` is a synthetic offset in a
   small range clamped inside the envelope (the simulator is planar).  Motion is
   rate-limited by the simulator step (≈1.8 cm per tick); the joints reported in
   `RobotState` are always IK solutions for the pose the twin actually reached
   (residual in `state.extra["ik_residual_m"]`).  This is a test double — do not
   interpret its numbers as robot performance.

5. **Mock camera images.**  `read()` renders one supersampled frame per tick when
   `render_images=True` (≈3–6 ms at 96 px, `render_every` can amortise it): the
   scene camera is the 2× box-filtered render, the wrist camera is a 2× zoom crop
   around the gripper.  These are camera *stand-ins*; no real image pipeline or
   calibration is modelled.  `read()` always returns fresh servo-rate state even
   when images are cached at a lower rate.

6. **ROS 2 topic/controller assumptions.**  Defaults follow the OpenArm docs:
   100 Hz `ros2_control`, `/joint_states`, joint names
   `<joint_prefix>joint1..7`, gripper `<joint_prefix>finger_joint1` (+ mimic
   `finger_joint2`), `trajectory_msgs/JointTrajectory` on
   `/right_arm_controller/joint_trajectory`, or `std_msgs/Float64MultiArray` on
   `command_topic` when configured (`forward_position_controller`).  Arm
   trajectories are **single-point** with `time_from_start = 10 ms` (one servo
   period), i.e. a position stream; this assumes the controller accepts streaming
   single-point trajectories.  `JointTrajectoryController` may interpolate or
   reject very short horizons on some configurations — check on hardware and
   switch to `command_topic` if needed.

7. **`docs/OPENARM.md` is referenced but does not exist in this checkout.**
   Error messages and the smoke script point at it because it is the intended
   deployment doc.  The robot subsystem did not create it (shared documentation);
   whoever owns `docs/` should add it (the smoke script usage above is a good
   starting point).  `README`/`docs/architecture.md` do not yet mention
   `fable.robot`.

8. **`read_observation()` is an extension, not part of `RobotBackend`.**  The
   deployment control loop looks for it (`ControlLoop._OBSERVATION_METHODS`), so
   both backends implement it (mock delegates to `observe`, OpenArm returns
   `read()` + `render_observation()` and tolerates zero camera frames).  The
   twin-only oracle methods (`reset`, `expert_action`, `expert_chunk`,
   `episode_success`) are **not** on the protocol and deliberately absent from the
   OpenArm backend; `docs`/`engine` must treat them as simulator stand-ins for
   teleoperated demonstrations and a human success judge.

## Known gaps

* No hardware validation of any kind (kinematics, limits, CAN FD/Damiao
  behaviour, controller semantics, gripper polarity, camera drivers).
* `Ros2Adapter` (the real `rclpy` translation layer) is only import-guarded and
  reviewed by eye; its conversion paths are exercised only through the
  `ros2_types` shapes, not a ROS graph.  The `rclpy` install path is therefore
  the least-tested code in the subsystem.
* No TF listener in the backend: FK is used for the eef pose; `openarm_smoke.py`
  can compare it with TF when `tf2_ros` exists.
* Camera support decodes `rgb8`/`bgr8`/`rgba8`/`bgra8`/`mono8` only; no
  compressed/depth topics, no calibration, no timestamps alignment with
  `/joint_states`.
* The mock twin is a 2-D tabletop simulator dressed as an arm; it does not model
  dynamics, contact forces, joint velocity profiles or the real camera.
* Safety supervisor assumes one command per nominal servo tick (100 Hz) when
  converting speed limits to per-tick steps; a slower control loop gets a
  conservative (smaller) allowed step, which is safe but may limit throughput.
