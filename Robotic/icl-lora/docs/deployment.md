# Deployment

This page describes how the adapted linear head gets from a training host to a
moving OpenArm, and what has been proven about each step. The short version:

```bash
icl-lora sim adapt --task joint_curl --rank 4 --out artifacts/checkpoints/joint_curl_r4.npz
icl-lora deploy doctor  --config configs/runtime_mock.yaml
icl-lora deploy run     --config configs/runtime_mock.yaml
icl-lora deploy run     --config configs/runtime_mujoco.yaml
icl-lora deploy calibrate --config configs/runtime_ros2.yaml --out results/deploy/calibration_hw
icl-lora deploy run       --config configs/runtime_ros2.yaml --duration 10
```

---

## 1. What moves to the robot

One `.npz` file: an `AdapterCheckpoint`.

| field | content |
|---|---|
| `head_w0` | base head, `(n_actions, n_features)` float64 |
| `delta` | rank-`r` adapter, same shape |
| `meta` | schema version, creation time, feature config, robot spec key, joint names, task description, adaptation metrics, method/rank/ridge, provenance |
| `array_sha256` | digest over the arrays |

Loading uses `np.load(..., allow_pickle=False)`; there is no pickle, no class
instantiation, and no code execution. The digest, schema version, and joint
order are validated before the runtime connects to a backend:

```
FAIL  checkpoint ...: unsupported schema
FAIL  checkpoint ...: digest mismatch (corrupted or edited file)
FAIL  checkpoint joint order does not match the robot
```

The runtime merges `W_eff = head_w0 + delta` once. If you want a different
adapter for a different instruction, swap files; the adapter bank in
`icl_lora.lora.LoRABank` is the in-memory equivalent.

---

## 2. Configuration

A deployment is one YAML file with six sections. The annotated reference is
`configs/runtime_mock.yaml`; `configs/runtime_mujoco.yaml` and
`configs/runtime_ros2.yaml` are the same file with a different `backend`.

```yaml
robot:      {version: v2, side: left}       # or spec: v2_left
controller: {kp: null, kd: null, gravity_compensation: true, soft_start_time: 0.5}
runtime:    {rate_hz: 100, duration_s: 5, settle_s: 0.5, real_time: false, command_mode: position}
safety:     {watchdog_timeout: 0.25, limit_margin: 0.05, velocity_scale: 0.5, ...}
backend:    {type: ros2, controller_name: left_forward_position_controller, ...}
reference:  {type: hold, home: true}         # or type: trajectory, file: ...
checkpoint: ../artifacts/checkpoints/joint_curl_r4.npz
```

Unknown keys are hard errors. A silently ignored safety parameter is worse than
a startup failure.

---

## 3. The control loop

```
read state ──► reference.at(t) ──► policy.joint_velocity(state.q, ref)
   ▲                                          │
   │                                          ▼
backend ◄── write(sanitized) ◄── SafetySupervisor ◄── integrate to q_des
   │                                          │
   └──────────── EpisodeLogger ◄──────────────┘
```

- **Rate.** Fixed-rate deadline scheduling at `runtime.rate_hz` (100–500 Hz is
  the practical range; 200 Hz is used by the commissioning configs). The runtime
  records mean/max jitter and overrun counts.
- **Settle phase.** For `settle_s` seconds the runtime moves the arm to the
  first reference sample before the policy is engaged.
- **Command modes.**
  - `position`: the integrated setpoint goes to the vendor position loop
    (ros2_control `position` interface, or the vendor position actuators in the
    MuJoCo parity scene). This is the hardware mode.
  - `velocity`: ros2_control `forward_velocity_controller`, if the deployment
    uses it.
  - `torque`: direct torque with the PD + gravity feed-forward controller
    (MuJoCo effort scene or a torque-capable test bench).
- **Fault handling.** A watchdog, invalid state, or over-current trip writes a
  hold command and stops the loop. The hold is position-hold in position mode
  and gravity feed-forward in torque mode (zero torque would drop the arm).
  Resuming requires a new process; the e-stop latch is not cleared
  automatically.
- **Shutdown.** `SIGINT`/`SIGTERM` latches a stop, writes a hold, disconnects,
  and finalizes the log.

---

## 4. Running the three backends

### 4.1 Mock (no hardware, no MuJoCo)

```bash
icl-lora deploy checkpoint --out artifacts/deploy/mock_head.npz   # synthetic head for CI
icl-lora deploy doctor --config configs/runtime_mock.yaml
icl-lora deploy run    --config configs/runtime_mock.yaml
icl-lora deploy replay results/deploy/mock/run_*/episode.npz
```

The mock is a deterministic kinematic plant with a first-order position servo,
optional gravity load, and fault injection (frozen state, duplicate state,
invalid state, over-current). It exercises the real runtime, safety, and
logging code paths; it is what CI runs.

### 4.2 MuJoCo dry run (deployment parity)

```bash
icl-lora deploy run --config configs/runtime_mujoco.yaml
# optional: record frames
icl-lora deploy run --config configs/runtime_mujoco.yaml \
    --render-every 5 --record results/deploy/mujoco/dry_run.mp4
```

The `position` scene uses the vendor's position-actuator gains extracted from
the upstream MJCF, so the runtime's command encoding, rate, and safety path are
the same ones the robot sees. The measured tracking error in this dry run is a
hardware-independent baseline (`results/deploy/mujoco/`).

### 4.3 ROS 2 (the real arm)

See `docs/openarm-setup.md` for the bringup, CAN, and controller activation.
Then:

```bash
icl-lora deploy doctor    --config configs/runtime_ros2.yaml
icl-lora deploy calibrate --config configs/runtime_ros2.yaml --out results/deploy/calibration_hw
icl-lora deploy run       --config configs/runtime_ros2.yaml --duration 10
```

The backend subscribes to `/joint_states` and publishes
`std_msgs/Float64MultiArray` on `<controller>/commands`. Importing the module
never imports ROS; `rclpy` is loaded in `connect()`, and the entire
command/state path is unit-tested in CI against an injected fake transport.

---

## 5. Operations

### 5.1 Preflight (`deploy doctor`)

Nine checks: robot spec, configuration, controller gains, checkpoint
compatibility, reference, backend mode support, joint names/order, backend
connectivity, and gravity-model availability. `FAIL` exits non-zero; `WARN`
items are documented caveats (for example a torque-mode gain with little
discrete-time stability margin, or a position-mode backend with no device-side
gravity model). `--dry-run` skips all I/O and checks the files only.

### 5.2 Calibration (`deploy calibrate`)

See `docs/calibration.md`. Result is a `calibration.json` with per-check
verdicts and numbers; a WARN on joint coupling is normal for the serial chain.

### 5.3 Logs and replay

Each run writes:

```
results/deploy/<backend>/run_<UTC>/
├── episode.npz     # per-cycle arrays: t, q, qd, tau, q_cmd, qd_cmd, tau_cmd,
│                   # ref_q, ref_qd, ref_p, safety_level, safety_flags
└── run.json        # config, checkpoint digest, safety stats, timing stats,
                    # tracking metrics, wall-clock
```

`icl-lora deploy replay <file-or-dir>` recomputes the tracking metrics from the
arrays (joint RMSE/ADE, EE ADE, final error) and prints a report. The same
computation runs live at the end of `deploy run`, so the two numbers are
expected to agree exactly — a mismatch means the log was edited.

### 5.4 Real-time tuning

For 200 Hz+ control on a normal Ubuntu host:

- `chrt -f 80` (SCHED_FIFO) for the runtime process, or a systemd unit with
  `CPUSchedulingPolicy=fifo`, `CPUSchedulingPriority=80`;
- isolate a core (`isolcpus=`/`taskset`) and keep the CAN IRQ off it if you can;
- disable power management (`cpupower frequency-set -g performance`);
- keep the logger on tmpfs or a fast disk;
- watch `jitter max` and `overruns` in the run summary: sustained overruns mean
  the host cannot hold the rate and the rate should be lowered.

A systemd unit example:

```ini
[Unit]
Description=ICL-LoRA OpenArm policy
After=network.target

[Service]
Type=simple
User=robot
WorkingDirectory=/opt/icl-lora
Environment=ROS_DOMAIN_ID=7
ExecStart=/opt/icl-lora/.venv/bin/icl-lora deploy run \
    --config /opt/icl-lora/configs/runtime_ros2.yaml \
    --duration 86400 --out /var/log/icl-lora
Restart=no
CPUSchedulingPolicy=fifo
CPUSchedulingPriority=80
KillSignal=SIGINT
TimeoutStopSec=10

[Install]
WantedBy=multi-user.target
```

A long `--duration` acts as "until stopped": SIGINT latches a stop, the runtime
writes a hold command, disconnects, and finalizes the log before exiting.

---

## 6. Failure modes and what the operator sees

| event | runtime behaviour | operator action |
|---|---|---|
| `/joint_states` stops | watchdog → hold → abort, exit 2 | check driver, CAN, power; reset |
| policy output non-finite | safety clip/jump guard → hold (NaN rejected) | check checkpoint, report bug |
| joint limit excursion | command clamp + anti-windup; measured violation → e-stop latch | check calibration, limits |
| over-current | latch e-stop after N cycles | inspect the arm, clear the obstruction, acknowledge |
| CAN error / controller inactive | backend unhealthy → watchdog → hold | `ros2 control list_controllers`, restart bringup |
| host cannot hold the rate | overruns in the summary | lower `rate_hz`, fix scheduling |
| operator Ctrl-C | hold + disconnect + log finalized | safe to power down |

The runtime never retries automatically after a safety abort. That is
deliberate: a robot that resumes motion without an operator in the loop is a
hazard, not a feature.

---

## 7. Verification status

| item | evidence |
|---|---|
| checkpoint format, digest, joint-order guard | `tests/test_checkpoint.py` |
| safety layer (limits, watchdog, jump guard, over-current, e-stop) | `tests/test_safety.py` |
| runtime end-to-end on the mock, hold-on-fault, log/replay | `tests/test_runtime.py` |
| MuJoCo parity path | `tests/test_calibrate.py`, `results/deploy/mujoco/` |
| ROS 2 encoding/decoding, staleness, joint order | `tests/test_ros2_backend.py` (fake transport) |
| doctor / calibrate | `tests/test_calibrate.py`, `results/deploy/calibration/` |
| real arm | **requires the commissioning run** on the robot; not executed by this repository's CI |

---

## 8. Troubleshooting

**`doctor` fails on joint names.** The ROS backend expects the vendor joint
order. If the bringup is namespaced, set `backend.namespace: left` and the state
topic becomes `/left/joint_states`; the command topic becomes
`/left/left_forward_position_controller/commands` only if the controller is
namespaced too — check `ros2 control list_controllers` and set both.

**`doctor` fails on the checkpoint.** The checkpoint was adapted for a different
arm side, feature kind, or action count. Re-adapt (`icl-lora sim adapt`) or pick
the right file; do not edit the `.npz` (the digest will reject it).

**The arm sags when torque mode starts.** `controller.gravity_compensation`
must be true for torque mode, and the gains must be large enough to carry the
static error at the configured control rate. Run `deploy calibrate` and read the
gravity residual; on the real arm the vendor firmware usually provides gravity
compensation for position mode, so torque mode is a test-bench path.

**The run reports watchdog events.** In simulation the MuJoCo backend uses the
simulation clock, so a watchdog with a wall-clock threshold is not meaningful
there (documented in the backend module); on hardware the watchdog is exactly
what catches a stalled driver.

**Position commands are rejected or ignored.** Confirm the controller is
`active` and is the `forward_position_controller` variant; the
`joint_trajectory_controller` uses a different topic and expects trajectories,
not streaming setpoints.
