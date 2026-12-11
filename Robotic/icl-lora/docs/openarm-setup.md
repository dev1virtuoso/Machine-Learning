# OpenArm setup

This page is the hardware-side checklist: what the arm is, how to bring up the
ROS 2 stack that owns the motors, and how to point this repository at it.

> **Safety first.** Read `docs/safety.md` before powering the arm. The software
> in this repository is a supervision layer on top of the vendor stack, not a
> replacement for a physical emergency stop.

---

## 1. The arm

The repository supports the OpenArm 2.0 (`v2`) and OpenArm 1.0 (`v1`) 7-DOF
arms, left and right. Parameters are extracted from the upstream
[`enactic/openarm_mujoco`](https://github.com/enactic/openarm_mujoco) description
(Apache-2.0) at a pinned commit; see `THIRD_PARTY_NOTICES.md`.

OpenArm 2.0 headline numbers (from the vendor documentation):

| property | value |
|---|---|
| degrees of freedom | 7 per arm |
| payload | 6.0 kg peak / 4.1 kg nominal |
| actuation | quasi-direct-drive (QDD) back-drivable motors |
| joints 1–2 | DM8009, ±40 N m |
| joints 3–4 | DM4340, ±27 N m |
| joints 5–7 | DM4310, ±7 N m |
| communication | CAN-FD (5 Mbit/s data phase recommended) |
| ROS 2 | `openarm_ros2`, `ros2_control` + MoveIt |

Joint names, ranges, limits, and gains are in the specification:

```bash
icl-lora sim info --version v2 --side left
```

| joint | range (rad) | τ limit (N m) | q̇ limit (rad/s) |
|---|---|---|---|
| `openarm_left_joint1` | −3.491 … +1.396 | 40 | 16.75 |
| `openarm_left_joint2` | −3.316 … +0.175 | 40 | 16.75 |
| `openarm_left_joint3` | −1.571 … +1.571 | 27 | 5.45 |
| `openarm_left_joint4` | 0.000 … +2.443 | 27 | 5.45 |
| `openarm_left_joint5` | −1.571 … +1.571 | 7 | 20.94 |
| `openarm_left_joint6` | −0.785 … +0.785 | 7 | 20.94 |
| `openarm_left_joint7` | −1.571 … +1.571 | 7 | 20.94 |

The **joint order above is the contract** between this repository and the
vendor stack. Checkpoints record it and the runtime refuses to drive a robot
whose `/joint_states` order or names disagree (`deploy doctor` catches this).

---

## 2. Host and network

- Ubuntu 22.04 (ROS 2 Humble) or 24.04 (ROS 2 Jazzy), real-time-friendly kernel
  recommended but not required for the 100–500 Hz rates used here.
- One CAN interface per arm. The vendor bringup defaults are `can0` (right) and
  `can1` (left); a bimanual setup needs both.
- CAN-FD adapter supported by SocketCAN (the vendor electrical BOM lists the
  tested device).
- The arm on a rigid mount, with the workspace clear, and the physical E-stop
  within reach of the operator.

### 2.1 CAN interface

```bash
# identify the interfaces
ip link show

# CAN-FD, 1 Mbit/s arbitration, 5 Mbit/s data (recommended by the vendor)
sudo ip link set can1 down
sudo ip link set can1 type can bitrate 1000000 dbitrate 5000000 fd on
sudo ip link set can1 up

# CAN 2.0 fallback
sudo ip link set can1 down
sudo ip link set can1 type can bitrate 1000000
sudo ip link set can1 up

# verify
ip -details link show can1
candump can1     # should show motor traffic after the driver starts
```

The vendor's `openarm-can-utils` package wraps the same commands
(`openarm-can-configure-socketcan can1 -fd -b 1000000 -d 5000000`).

### 2.2 ROS 2 workspace

```bash
mkdir -p ~/openarm_ws/src && cd ~/openarm_ws/src
git clone https://github.com/enactic/openarm_ros2.git
cd ~/openarm_ws
rosdep install --from-paths src --ignore-src -y
colcon build --symlink-install
source install/setup.bash
```

Verify the controllers are available:

```bash
ros2 control list_controller_types | grep -E "forward_command|joint_trajectory"
```

### 2.3 Fake hardware first

Before touching the real motors, run the vendor stack against fake hardware and
confirm that controllers activate and `/joint_states` publishes:

```bash
source ~/openarm_ws/install/setup.bash

# fake hardware, default controller (joint trajectory)
ros2 launch openarm_bringup openarm.bimanual.launch.py \
    arm_type:=v20 use_fake_hardware:=true use_rviz:=false

# in a second terminal
ros2 topic hz /joint_states
ros2 control list_controllers
```

---

## 3. Bring up the real arm for streaming position commands

This repository streams **position** setpoints through ros2_control's
`forward_position_controller`, which is the interface the vendor firmware
expects for high-rate command streaming (the position loop closes at 750 Hz in
the controller manager).

```bash
source ~/openarm_ws/install/setup.bash

ros2 launch openarm_bringup openarm.bimanual.launch.py \
    arm_type:=v20 \
    hardware_type:=real \
    robot_controller:=forward_position_controller \
    left_can_interface:=can1 \
    right_can_interface:=can0 \
    can_fd:=true \
    use_rviz:=false
```

Notes:

- `hardware_type:=real` starts the `openarm_hardware/OpenArmHW` plugin against
  the CAN interfaces. `hardware_type:=mock` or `use_fake_hardware:=true` runs
  the same controller graph without motors — useful to validate the ROS graph
  before power is applied.
- `robot_controller:=forward_position_controller` must be the active controller
  for this repository's `ros2` backend. Confirm:

```bash
ros2 control list_controllers
# left_forward_position_controller    forward_command_controller/ForwardCommandController   active
```

- The command topic the backend publishes to is
  `<controller>/commands` (`std_msgs/msg/Float64MultiArray`), e.g.
  `/left_forward_position_controller/commands`. Its joint order is the order in
  `openarm_bringup/config/controllers/openarm_bimanual_controllers.yaml`, which
  matches the table above.

### 3.1 Check the command path without moving far

With the arm powered and the controllers active, send a *tiny* setpoint change
from a separate terminal and confirm the arm moves a little and the state
tracks:

```bash
# read the current state
ros2 topic echo --once /joint_states

# command a 0.5 mrad step on joint 1 (values in the controller's joint order)
ros2 topic pub --once /left_forward_position_controller/commands \
    std_msgs/msg/Float64MultiArray \
    "{data: [<q1>, <q2>, <q3>, <q4>, <q5>, <q6>, <q7>]}"
```

Do this with the workspace clear, the E-stop in hand, and the arm supported if
it is not yet gravity-compensated by the firmware.

---

## 4. Point this repository at the arm

### 4.1 Install

On the robot controller PC (ROS 2 sourced), install the package without the
optional training dependencies:

```bash
cd icl-lora
python3 -m pip install -e ".[sim]"     # numpy, pyyaml; mujoco only for dry runs
```

`rclpy`, `sensor_msgs`, and `std_msgs` come from the ROS 2 distribution, not
from PyPI; run this repository **inside** the sourced ROS 2 environment.

### 4.2 Configure

Copy and edit `configs/runtime_ros2.yaml`:

```yaml
backend:
  type: ros2
  node_name: icl_lora_deploy
  controller_name: left_forward_position_controller
  state_topic: /joint_states
  namespace: ""            # e.g. "left" if the bringup is namespaced
  command_mode: position   # position | velocity
  qos_depth: 10
  state_timeout: 0.25      # s; the runtime watchdog uses the same value
```

The remaining sections (`robot`, `controller`, `runtime`, `safety`,
`reference`, `checkpoint`) are identical to the mock configuration used in CI;
see `configs/runtime_mock.yaml` for the annotated reference.

### 4.3 Preflight

```bash
icl-lora deploy doctor --config configs/runtime_ros2.yaml
```

`doctor` validates the robot spec, gains, checkpoint compatibility, reference,
backend mode, joint order, connectivity, and gravity model. Any `FAIL` means
do not run; `WARN` items are documented caveats.

The shipped `configs/runtime_ros2.yaml` points at a placeholder checkpoint path.
Until you transfer (or adapt) a checkpoint for your task, the checkpoint check is
expected to `FAIL`; pass `--checkpoint path/to/adapter.npz` or edit the
`checkpoint:` field before running the arm.

### 4.4 Commission

```bash
icl-lora deploy calibrate --config configs/runtime_ros2.yaml \
    --out results/deploy/calibration_hw
```

This runs, in order: joint mapping, gravity-model residual at static poses,
joint-sign check, and home-offset estimate. It respects the safety limits and
aborts on the first failure. See `docs/calibration.md`.

### 4.5 Run

```bash
icl-lora deploy run --config configs/runtime_ros2.yaml \
    --checkpoint artifacts/checkpoints/joint_curl_r4.npz \
    --duration 10 --out results/deploy/hw
```

The runtime streams position setpoints at `runtime.rate_hz`, holds the arm on
any watchdog/safety event, and writes `results/deploy/hw/run_*/episode.npz` +
`run.json`. `icl-lora deploy replay <run dir>` recomputes the tracking metrics
offline.

---

## 5. Which arm is which

| spec key | version | side | notes |
|---|---|---|---|
| `v2_left` | 2.0 | left | default in the configs |
| `v2_right` | 2.0 | right | joint 6 axis differs from left |
| `v1_left` | 1.0 | left | hand + two-finger gripper frame |
| `v1_right` | 1.0 | right | |

The left and right arms are **not** mirror-identical in the CAD: joint 6's axis
differs on the v2 right arm. Do not copy an adapter trained on one side to the
other without adapting it — the checkpoint guard will reject a mismatched joint
order, and a silently mirrored gain would be worse.

---

## 6. What has been verified here, and what has not

| item | status |
|---|---|
| model parameters match the upstream description | verified at extraction time with SHA-256 provenance (`openarm_params.json`) |
| forward/inverse kinematics, Jacobian | unit-tested against MuJoCo body frames |
| gravity/dynamics model | unit-tested against `mj_rne` to 1e-13 |
| controller and safety layer | unit-tested; end-to-end on mock and MuJoCo |
| ROS 2 command encoding / state decoding | unit-tested with an injected fake transport (no rclpy in CI) |
| real-arm motion | **not run in this repository's CI**; the commissioning steps above are the operator's responsibility |
| CAN wiring, motor IDs, firmware | vendor procedure; see the OpenArm documentation for the current revision |

The honest summary: everything up to the ROS 2 topic boundary is tested in CI;
the boundary itself is code-reviewed and unit-tested against a fake transport,
but moving a physical arm requires the commissioning run in section 4.4.
