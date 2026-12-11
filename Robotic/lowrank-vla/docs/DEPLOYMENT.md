# Deployment on a real OpenArm v2

This is the end-to-end hardware path: from a trained checkpoint to a policy
running closed-loop on a physical OpenArm v2 through the official Enactic CAN
driver, with a camera and a safety layer.

> **Scope.** The digital-twin results in this repository are *not* evidence of
> hardware performance. This document describes the deployment software that is
> included and tested (`deploy-selftest`), and the procedure to run it on a real
> arm. The sim-to-real gap is real and is discussed at the end; read it before
> putting the arm in motion.

## 0. Bill of materials

| Item | Notes |
|---|---|
| OpenArm v2 arm | 7-DoF, Damiao motors, CAN-FD |
| OpenArm Cell (or pedestal) | the physical cell the MJCF models |
| CAN interface | SocketCAN-compatible (Linux), e.g. `can0`/`can1` at 1 Mbit/s |
| Camera | USB or RealSense, mounted at the Cell ceiling viewpoint |
| Emergency stop | physical, in reach of the operator |
| Host | Linux recommended (SocketCAN + real-time scheduling) |

## 1. Install and verify the software stack

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev,openarm,deploy]"   # core + MuJoCo twin + CAN driver + OpenCV

# the digital twin and the exact MJCF used for training
lvla openarm-check --out results/openarm_check --episodes 8
```

`openarm-check` validates the MJCF, the Jacobian against finite differences,
the expert, the camera and the goal pool on *this* machine. Do not continue if
any check is false.

## 2. Train or obtain a policy bundle

There are two deployment routes, and they differ in what was measured:

**A. Pose-conditioned policy + calibrated colour perception (shipped default).**
The reference policy consumes the target pose (`model.use_target_pose=true`).
On hardware that pose is estimated by a calibrated colour-blob detector, because
the objects are colour-coded on a white sheet under a fixed camera. On the twin
this policy reaches **87.5 %** success (full-trunk adaptation,
`results/extensions.json`); the deployment self-test exercises the same path
without hardware.

```bash
lvla export --config configs/openarm_cell.yaml \
  --ckpt runs/openarm_pose/adapt_full40/best.pt \
  --rp 6 --rl 8 --scope full --out runs/openarm_pose/bundle
```

**B. Vision-only policy (research path).** The vision-only configuration
(`configs/openarm_cell_vision.yaml`, `use_target_pose: false`) removes the
perception shortcut. At the scale of this reference model it does **not**
converge (3–4 % on the twin; see `results/vision/REPORT.md`), so it is included
for research completeness, not as a working deployment policy. A real VLA with
a stronger visual backbone would be the right starting point for this route
(see `docs/INTEGRATION.md`).

The export command records the bundle's joint order, limits, gripper mapping,
camera crop, observation calibration and the colour-detection configuration.

A bundle contains:

```
runs/openarm_vision/bundle/
├── policy.ts        # TorchScript, CPU, no training code required
├── manifest.json    # joint order/limits, gripper mapping, camera crop, versions, git commit
├── deploy.yaml      # CAN interface, camera, safety limits (edit this)
└── README.md        # the three commands to run
```

## 3. Test without hardware

```bash
# Simulated camera + mock arm + the OpenArm MuJoCo renderer.
lvla deploy-selftest --bundle runs/openarm_vision/bundle --steps 120
```

`ok: true` means the bundle loads, TorchScript inference runs, the observation
preprocessing and proprioception match training, the safety layer accepts the
command shapes, and the loop runs to completion. `reached: true` additionally
means the policy reached the simulated target — useful, but not required for
the integration test.

## 4. Dry-run against the real arm

A dry-run reads the real joint state over CAN, captures real frames, runs the
policy, applies the safety layer and logs everything, but **sends no command**:

```bash
lvla deploy --bundle runs/openarm_vision/bundle \
  --backend openarm_can --dry-run --duration 10 \
  --config configs/openarm_cell_vision.yaml
```

Check the log (`runs/deploy/deploy_*.jsonl`):

* `q` should be close to the manifest home pose and move smoothly;
* `safety_reason` should mostly be null;
* `inference_ms_p95` should be well below the control period (33 ms at 30 Hz);
* the gripper readings should be in the finger range.

## 5. Run the policy

```bash
# 30 s closed loop; Ctrl-C performs a controlled stop
lvla deploy --bundle runs/openarm_vision/bundle \
  --backend openarm_can --duration 30
```

The runner logs every control tick to `runs/deploy/deploy_<timestamp>.jsonl`
and writes a JSON summary next to it. The physics is *not* in the loop: the
policy consumes the real camera frame and the real joint state.

## 6. Hardware configuration

### CAN

```bash
sudo ip link set can0 up type can bitrate 1000000 dbitrate 5000000 fd on
sudo ip link set can1 up type can bitrate 1000000 dbitrate 5000000 fd on
```

The driver picks the interface from the bundled `openarm_cell` config; override
it in `deploy.yaml` (`can_interface`) or on the command line. See the Enactic
[`openarm_can`](https://github.com/enactic/openarm_can) and
[`openarm_driver`](https://github.com/enactic/openarm_driver) documentation for
wiring and motor IDs.

### Joint order and gripper

The driver's 8-value command is `[joint1 … joint7, gripper]` in the order from
the official config. The bundle's `manifest.json` records the joint names and
limits used in training; **verify that the driver order matches**. The gripper
mapping (open `0.0`, closed `-0.70`) is in the manifest and can be adjusted in
`deploy.yaml`.

### Camera and perception

Mount the camera at the OpenArm Cell ceiling position and orientation used by
the `camera_ceiling` frame in the MJCF (world position approximately
`(0.526, 0.0, 1.729)` m, looking down, 52.9° vertical FOV). The policy was
trained on a 128 px render cropped to a 96 px observation.

For a pose-conditioned bundle the target pose is estimated by
`lowrank_vla.deploy.perception.TargetPoseEstimator`:

* the detector finds the largest blob of `deploy.target_color` (default red) in
  the observation crop;
* the blob centroid is mapped to world `(x, y)` by the affine calibration
  stored in `manifest.json:task.pixel_to_world`;
* the target `z` is the fixed grasp height from `manifest.json:task.goal_z`;
* detections smaller than 20 px are rejected (partial occlusion), and the last
  valid pose is held while the gripper occludes the object.

This is a deliberate simplification for a colour-coded tabletop task, not a
general perception claim. For a different scene, replace `TargetPoseEstimator`
with a trained detector and keep the same `(x, y, z)` interface.

If the physical camera's view differs, set `deploy.camera_crop` (normalised
`x0, y0, x1, y1`) so that the crop contains the same table area:

```yaml
deploy:
  camera: opencv
  camera_index: 0
  camera_width: 1280
  camera_height: 720
  camera_crop: [0.18, 0.10, 0.82, 0.74]
```

A quick calibration procedure:

1. put the target object at a known point in the cell;
2. run a dry-run and save one frame (`--camera replay` or a one-frame capture);
3. adjust `camera_crop` until the object's pixel position matches the
   simulator observation for the same world point;
4. verify that the arm at the home pose appears at the same image location in
   the real and simulated observations.

## 7. Safety architecture

The policy is not trusted. Every command passes through
`lowrank_vla.deploy.safety.SafetyLimiter`:

| check | action |
|---|---|
| joint limits ± 0.02 rad margin | clip |
| per-tick delta > `max_delta` (default 0.05 rad) | scale down |
| implied velocity > `max_velocity` (2.5 rad/s) | scale down |
| measured velocity > 1.5× limit for 3 consecutive ticks | force stop |
| tool point outside `deploy.workspace` (if configured) | force stop |
| motor temperature > `max_motor_temp_c` (70 °C) | force stop |
| tracking error > `max_tracking_error` (0.35 rad) | force stop |

On a force stop the runner latches and calls `robot.estop()`; it does not send
another command. Recover with the physical e-stop procedure, then restart the
process. The official `openarm_driver` also performs joint-limit, command-delta
and command-velocity checks and latches its own safety stop; both layers are
active.

**Before the first real run:** start with the arm on a clear workspace, low
`control_hz` (10–15 Hz), `--dry-run` first, then a short 5 s run with a hand on
the physical e-stop.

## 8. Performance budget

| Item | Measured / default |
|---|---|
| control rate | 50 Hz (`deploy.control_hz`), matching the training control period |
| control period | 20 ms |
| physics timestep in training | 1 ms, 20 substeps per action |
| policy inference (CPU) | logged per run; typically 2–10 ms for the 186k-parameter model |
| TorchScript | CPU only, no Python training code required |
| observation | 96×96 RGB + 30-D proprio (+3-D target pose from colour perception) |

If `inference_ms_p95` approaches the control period, lower the control rate
rather than skipping safety checks.

### What the self-test measures

`lvla deploy-selftest` runs the complete stack against a mock arm: bundle load,
TorchScript inference, calibrated colour perception, the safety layer and the
robot interface. It reports `ok` (the loop ran without a force stop), `reached`
(final distance below 2 cm), and the count of safety adjustments by reason. The
shipped policy reaches **87.5 %** in the MuJoCo twin evaluation
(`results/extensions.json`); the mock arm is a first-order actuator model, so
the self-test is an integration gate, not a success-rate measurement.

## 9. Troubleshooting

| Symptom | Likely cause | Action |
|---|---|---|
| `cannot open camera index 0` | wrong index / permissions | try indices, check `v4l2-ctl --list-devices` |
| policy commands zero motion | observation mismatch (crop/colour) | compare a real frame with `results/openarm_check/observation.png` |
| repeated `delta_limit` in the log | policy output scale mismatch | check `sim.dq_max`, retrain with the deploy config |
| `robot_command_rejected` | driver safety stop | read `safety_stop_reason`, inspect arm, restart |
| `motor_overtemperature` | long run / high gains | cool down, lower control rate |
| `workspace_exceeded` | target outside the trained cell | move the object / adjust `deploy.workspace` |
| TorchScript load error | bundle from a different torch version | re-export on the host or pin the version |

## 10. What is validated, and what is not

**Validated here:** the same policy code and checkpoint run on the OpenArm
MuJoCo twin and through the deployment bundle (`deploy-selftest`); the safety
layer is unit-tested; the CAN driver interface is the official Enactic API;
the observation/proprioception pipeline is shared between training and
deployment.

**Not validated here:** real-arm success rates, camera calibration accuracy,
CAN latency, motor compliance, and contact-rich manipulation. The honest claim
is "a complete deployment path on the OpenArm digital twin, with a hardware
runner that uses the official driver", not "sim-to-real transfer proven".
See [`LIMITATIONS.md`](LIMITATIONS.md) for the full discussion.
