# OpenArm integration guide

This document is the hardware-facing half of the deployment stack. It explains how
FABLE talks to an [OpenArm](https://docs.openarm.dev) 7-DoF arm through ROS 2, what
must be verified before the first motion, and what is *not* covered.

> **Scope, stated honestly.** The code paths here are tested against an in-memory
> ROS 2 double (`FakeRos2`) and against the transcribed OpenArm kinematics. They have
> **not** been executed on a physical arm in this repository. The first run on your
> hardware is an acceptance test *you* perform, with the arm on a clear bench and the
> e-stop in reach. `docs/SAFETY.md` is required reading before that run.

---

## 1. What "OpenArm support" means here

| layer | provided by FABLE | provided by you |
|---|---|---|
| kinematics (`FK`, Jacobian, DLS IK) | `fable/robot/kinematics.py` + `configs/robots/openarm_v{1,2}.yaml` | verify against your URDF/TF |
| joint limits / velocity limits | transcribed from `openarm_description` | confirm on hardware |
| command interface | joint-trajectory or forward-position publishing, 100 Hz | launch `openarm_ros2` |
| state interface | `/joint_states`, freshness-checked | correct CAN bring-up |
| gripper | normalised `[0,1]` → finger joint angle | confirm open width |
| safety envelope | `fable/robot/safety.py` (clamps, watchdog, e-stop latch) | set the workspace box for your cell |
| cameras | `sensor_msgs/Image` → `(H,W,3) uint8` | start your camera drivers |
| policy | `sim` (proxy) / `hf` / `openvla` / `smolvla` / `lerobot` adapters | train on **your** data |

The arm model lives in `configs/robots/openarm_v2.yaml`, transcribed from the upstream
[`openarm_description`](https://github.com/enactic/openarm_description) package
(Apache-2.0, Enactic Inc.): joint origins, axes and limits for `joint1..joint7`, the
pinch-gripper finger joint, the payload figures (4.1 kg nominal, 6.0 kg peak) and a
mid-range nominal posture used by the IK null-space bias. Keep it pinned to the URDF
you actually built; a mismatched model produces a confident, wrong IK.

## 2. Prerequisites

Hardware (v2.0 or v1.0):

* 7-DoF arm with Damiao QDD motors, CAN FD interface (e.g. CANable 2.0),
* the pinch gripper (`finger_joint1`, with `finger_joint2` mimicking it),
* one or two cameras (wrist + scene recommended; a wrist-only policy is supported).

Software:

* Ubuntu 22.04, ROS 2 Humble,
* [`openarm_ros2`](https://github.com/enactic/openarm_ros2) built in a colcon workspace,
* `openarm_can` (`sudo apt install -y libopenarm-can-dev openarm-can-utils`, or build
  from source),
* Python ≥ 3.9 with this package installed **inside the ROS 2 environment**
  (`source /opt/ros/humble/setup.bash && source ~/ros2_ws/install/setup.bash`).

> The two most common setup failures are (a) `rclpy` importable in one shell but not
> the one running FABLE, and (b) the CAN interface renamed after replug (`can0` vs
> `can1`). `fable preflight` checks the first; `ip link show type can` checks the
> second.

## 3. Verify the arm without FABLE first

Do not debug two systems at once. Bring the arm up using the vendor instructions and
confirm the standard interfaces work:

```bash
# v2.0, real hardware, both arms (adapt prefixes/interfaces to your cell)
ros2 launch openarm_bringup openarm.bimanual.launch.py \
    arm_type:=v2.0 use_fake_hardware:=false \
    right_can_interface:=can0 left_can_interface:=can1

# in another shell: the topics FABLE uses
ros2 topic list | grep -E "joint_states|right_arm|right_gripper"
ros2 topic echo /joint_states --once

# a small, slow move of the right arm (from the OpenArm control docs)
ros2 action send_goal /right_joint_trajectory_controller/follow_joint_trajectory \
  control_msgs/action/FollowJointTrajectory \
  '{trajectory: {joint_names: ["openarm_right_joint1"], points: [{positions: [0.15], time_from_start: {sec: 3, nanosec: 0}}]}}'
```

Two things to note from the upstream docs: the default gains are deliberately low (the
arm may not reach large angles), and the gripper bridge is under active development. If
the trajectory action does not exist in your build, use the forward position
controller (`robot_controller:=forward_position_controller`) and set
`robot.command_topic` instead of `robot.controller_topic` in the FABLE config.

## 4. Configuration mapping

`configs/deploy/openarm_v2.yaml` is the reference. The mapping is one-to-one:

| FABLE config | ROS 2 / hardware meaning |
|---|---|
| `robot.backend: openarm` | use the ROS 2 backend |
| `robot.arm_model: openarm_v2` | `configs/robots/openarm_v2.yaml` (v1.0: `openarm_v1`) |
| `robot.side: right` | `right` or `left` arm |
| `robot.joint_prefix: openarm_right_` | prepended to `joint1..joint7`, `finger_joint1` |
| `robot.state_topic: /joint_states` | joint state source (freshness-checked) |
| `robot.controller_topic` | `JointTrajectoryController` input, one point per tick |
| `robot.command_topic` | alternative `Float64MultiArray` for `forward_position_controller` |
| `robot.gripper_topic` | gripper controller input |
| `robot.camera_topics` | `sensor_msgs/Image` topics, any names |
| `robot.control_mode: eef_delta` | policy emits Cartesian deltas → IK → joint targets |
| `robot.control_mode: joint_position` | policy emits 7 joint targets directly |
| `runtime.servo_hz: 100.0` | must match `controller_manager.update_rate` (100 in `openarm_ros2`) |
| `runtime.control_hz: 5.0` | policy/VLA inference rate — start low |
| `safety.*` | the envelope the supervisor enforces before every publish |

**Action space.** With `eef_delta`, each policy action row `[dx, dy, dz, gripper]` is
scaled by `policy.action_scale` (metres per unit), clipped by
`safety.max_eef_step`, converted to a Cartesian target, and solved with the damped
least-squares IK against the current joint configuration. If the IK does not converge
(`ok=False`), the command is dropped and the previous safe command is held — never
"trusted anyway". With `joint_position`, the row is used directly as joint targets
(clipped to limits) and no IK is involved.

## 5. Cameras

The backend subscribes to `robot.camera_topics` and decodes `sensor_msgs/Image`
(`rgb8`/`bgr8`) into `(H, W, 3)` `uint8` arrays. The policy sees them as
`Observation.images[name]` and applies its own resize/normalisation. Requirements:

* keep the *same* camera names and mounting between demonstration collection and
  deployment — the frozen backbone's features are only meaningful under that setup;
* latency: a 30 fps camera adds ≤ 33 ms of observation staleness; the supervisor checks
  `state_freshness_ms`, not image age, so a camera that silently dies is a **policy**
  failure, not a safety failure — the policy will keep emitting stale-conditioned
  actions. Watch `observation` age in telemetry if this matters to you.

## 6. Bringing FABLE up (staged)

```bash
# stage 0 — no hardware, no motion: does the config + model load?
python -m fable preflight --config configs/deploy/openarm_v2.yaml

# stage 1 — read-only acceptance: connect, rate, freshness, limit margins
python -m fable robot-check --config configs/deploy/openarm_v2.yaml

# stage 2 — tiny motions, one joint at a time, ±0.02 rad
python -m fable robot-check --config configs/deploy/openarm_v2.yaml \
        --execute --step-rad 0.02 --i-understand-the-robot-moves

# stage 3 — one task, one episode, slow policy rate, watch it
python -m fable deploy --config configs/deploy/openarm_v2.yaml \
        --tasks 1 --episodes 1 --eval-episodes 1 \
        --set runtime.control_hz=2 safety.max_eef_speed=0.02 \
        --i-understand-the-robot-moves

# stage 4 — the real stream (after stage 3 produced a run with a PASS audit)
python -m fable deploy --config configs/deploy/openarm_v2.yaml --tasks 5 --episodes 5 \
        --i-understand-the-robot-moves
```

Stage 3 is where the closed loop is exercised end to end: policy → action space →
supervisor → `/joint_trajectory` → `/joint_states` → policy. Keep a hand on the e-stop
and watch the `runs/<name>/REPORT.md` telemetry. If the arm moves further than
`safety.max_eef_step` per tick, stop and check the units of `policy.action_scale`
(metres vs millimetres is the classic error).

## 7. Collecting demonstrations (what the adaptation worker learns from)

The certificate is built from labelled `(h, y)` pairs — action-head inputs and the
demonstrated action chunks. On hardware these come from teleoperation or from a human
correcting the robot. The deployment config expects them via the demonstration source
that the engine calls `collect_demonstrations()`:

* **Recommended today:** record with LeRobot (`lerobot-record` with the OpenArm
  follower), fine-tune SmolVLA/π0 on that dataset, then deploy the resulting checkpoint.
  The FABLE adaptation then uses corrections/demonstrations collected in the same
  action space.
* **Adapter hook:** `fable.deploy.engine.DeploymentEngine.collect_demonstrations` reads
  from a backend that exposes `expert_chunk(horizon)`. For OpenArm, supply a
  teleoperation bridge that yields the last `horizon` commanded actions — the mock
  backend's scripted expert is the in-repo stand-in for exactly this interface.

Do **not** adapt from policy rollouts alone: without an action target there is no
`y`, hence no loss, hence no certificate. Self-supervised or RL adaptation would need a
different (and currently unsupported) certificate.

## 8. Latency expectations

| stage | typical | where it is measured |
|---|---|---|
| `/joint_states` → `read()` | < 1 ms | `robot-check`, `ticks.jsonl` |
| action space + IK (7-DoF DLS) | 0.3–2 ms | `latency.json` (`tick` stage) |
| supervisor checks | < 0.2 ms | `latency.json` |
| publish → controller | 1–2 servo ticks | physical |
| VLA inference | **model-dependent, 20–200 ms** | `policy_ms` in telemetry |
| gate (background, d=4096, 5 tasks) | 5–50 ms | `fable latency-bench` |

The control loop only ever waits for the *policy* at the policy rate; the gate runs
behind it. That is why the servo rate is independent of the gate cost — see
`docs/LATENCY.md` for measured numbers and the synchronous-vs-deferred experiment.

## 9. Troubleshooting

| symptom | likely cause | check |
|---|---|---|
| `rclpy` import error | ROS 2 not sourced in this shell | `fable preflight` |
| `healthy=False`, no states | wrong topic/prefix, CAN down | `ros2 topic hz /joint_states` |
| IK `ok=False` at start | arm far from the nominal posture / target outside reach | `robot-check`, move to home first |
| arm drifts slowly | gravity / low gains, no integrator | expected at low gains; raise them per upstream docs, slowly |
| gripper does nothing | gripper controller type differs (action vs topic) | `ros2 action list`, upstream notes on the gripper bridge |
| `SAFE_HOLD` immediately | state freshness or watchdog trip | `events.jsonl`, `safety.state_freshness_ms` |
| arm stops mid-episode | e-stop latched or `stop_ms` exceeded | `events.jsonl`, reset explicitly |
| policy produces zero motion | action scale too small, or random weights | `preflight` checkpoint check, `task_*.json` |

## 10. What this integration does not do

* It does not plan or avoid obstacles: the workspace box is the only spatial guard.
* It does not calibrate cameras, hands/eyes, or gripper width for you.
* It does not verify the URDF against the physical arm (run `robot-check --execute`
  and compare a commanded joint move against `/joint_states`; a mismatch in sign or
  offset is a model error, and it will look like "the arm goes the wrong way").
* It does not claim real-hardware numbers anywhere in this repository. The place to
  put them is `benchmarks/`, with the run directory and the config fingerprint.
