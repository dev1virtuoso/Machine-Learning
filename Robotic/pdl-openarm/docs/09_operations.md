# 09 · Operations, debugging, performance

## 1. Installation

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"          # or: pip install mujoco torch numpy scipy scikit-learn matplotlib pyyaml pillow pytest
pytest -q                        # 23 tests, about 40 s
```

Requirements: Python ≥ 3.10, MuJoCo ≥ 3.6 (4.0.1 locally), PyTorch ≥ 2.1.
On macOS, MuJoCo offscreen rendering uses CGL and needs no X server; on Linux without
a GPU, use `MUJOCO_GL=osmesa`.

## 2. Typical workflow

```bash
# 1) Validate the scene and grip-force tracking
pdl-openarm scene --preview artifacts/scene/preview.png
pdl-openarm sim-check --out artifacts/sim/sim_check.json

# 2) Data
pdl-openarm collect --out artifacts/data/tier1

# 3) Training (examples)
pdl-openarm train --variant task_only --tag task_only
pdl-openarm train --variant pdl_full  --tag pdl_full
pdl-openarm train --variant pdl_posthoc --tag pdl_posthoc \
    --init-from artifacts/runs/task_only/checkpoint.pt

# 4) Evaluation and reporting
pdl-openarm eval --runs artifacts/runs --out artifacts/results
pdl-openarm report --results artifacts/results --out docs/RESULTS.md

# 5) Reproduce everything
python scripts/run_experiments.py --epochs 16

# 6) Watch it run (live MuJoCo demo; see docs/DEMO.md)
./demo.sh                     # trained model if a checkpoint exists, else train on screen
./demo.sh --mode train        # train on screen, then demo the checkpoint it just saved
./demo.sh --headless --episodes 5 --record artifacts/demo/demo.gif
```

`./demo.sh` bootstraps the virtualenv and forwards everything to
`pdl-openarm demo`. It is the only entry point that does not need
`PYTHONPATH=src` set by hand.

## 3. Performance and tuning

| Symptom | Adjustment |
|---|---|
| Grip force does not reach the setpoint | raise `env.scene.gripper.torque_limit` (the stock 3.825 N·m caps it at ≈21 N); check `preclose_margin` |
| Grip force oscillates / overshoots at low setpoints | lower `grip_servo_gain`, lower `free_close_rate`, raise `preclose_margin` |
| Object slips out while closing | centre the pads (`grasp_offset`), keep object depth < 26 mm, check pad friction |
| Large position-tracking error | Increase `stiffness_scale` (25–30); watch the torque limits |
| Images too dark | `light_jitter` / `<light>` intensity, or use `cam_wide` |
| Training too slow | Compare `--batch-size 96`, `--epochs 12`, `--device cpu` |
| Out of MPS memory | Lower `batch_size`, set `n_frames=1` |
| Demo visibly slower than real time | `--display-fps 12`, `--headless`, or `--renderer gl`; rendering, not physics, is the cost (physics runs >10× real time) |
| Demo window is choppy | the Tk fallback costs ~30 ms per 960×560 frame; ensure GLFW/PyOpenGL are importable so the OpenGL window is used (`--renderer gl`) |
| Live demo epoch drags | `--max-steps-per-epoch 50` (an uncapped epoch is 210 batches) |

## 4. Known pitfalls (all encountered, all now covered by tests)

1. **IK polluting the simulation state**: an early `ArmKinematics.forward()` wrote
   directly to `self.data.qpos`, so IK iterations wrecked the live state (producing a
   phantom 1900 N force). All FK/IK now runs on a `scratch MjData`, and FK first copies
   the non-arm joints.
2. **180° orientation singularity**: `0.5·Σ cross(r_i, r*_i)` is zero at 180°, so IK
   converges to a wrong "reversed but zero-error" solution. We use the
   `mju_quat2Vel` rotation vector instead.
3. **Galbot palm overlaps the wrist**: bolted directly to the OpenArm flange, the
   Galbot gripper base penetrated the OpenArm `link5` collision mesh by ~6 mm and the
   arm could not reach the grasp pose. Fixed with a 20 mm standoff and an exclude
   between every gripper body and the right-arm links.
4. **Silicone pads hit their own knuckles**: the pad sits proud of the finger blade
   and overlaps the inner-knuckle geometry at rest (≈3.5 mm penetration, a phantom 17 N
   grip force). All pad ↔ gripper-body pairs are excluded in `sim/scene.py`.
5. **Contact-force sign**: `mj_contactForce` returns the wrench acting on `geom2`; when
   a pad is `geom1` the normal must be counted per contact. Cross-validated against the
   silicone spring force (`sea_force`).
6. **Cylinder squeezed out of the gripper**: with a round object wider than the pad the
   contact normal is not along the closing axis and the cylinder pops out at ~30 N;
   the Galbot finger tips also grazed its far side. The object is now a flat-faced block
   (depth 30 mm < pad span) and the pads are centred on it (`grasp_offset = 4 mm`).
7. **Probe leakage**: splitting by frame lets frames of the same episode appear in both
   train and test, inflating $R^2$ (measured 0.999). We now group by
   `(template, episode)`.
8. **MPS adaptive pool**: `AdaptiveAvgPool2d(3)` is unsupported on 8×8 feature maps; we
   use 4×4.
9. **YAML drifted from the data**: a model is only valid inside its data-generating
   scene. `demo/runner.py` rebuilds `cfg.env` from the dataset manifest (gripper,
   silicone stiffness, object, cameras) and replaying each template's collection-time
   scene, so a YAML edit can never silently change the pad compression behind a
   checkpoint's back.
10. **Demo-only issues (carried over)**: Tk costs ~30 ms per 960×560 frame, so the
    window is an OpenGL textured quad (GLFW/PyOpenGL) with Tk as fallback; the 128²
    encoder view is rendered natively (downscaling the 560² view shifts the reading by
    ~5.6 %) and rendered right after the display frame to avoid GL context ping-pong;
    the live score is cached instead of recomputed every frame.
11. **Retina framebuffer**: the OpenGL viewport was set from the window size in
    points (960x560) instead of `glfw.get_framebuffer_size` (1920x1120), so the
    whole demo was drawn into the bottom-left quarter of the window. The viewport
    and `read_pixels` now both use the framebuffer size, and the readback test
    checks that the frame fills it.

## 5. Path to the real robot

| Simulation | Real robot | What needs to change |
|---|---|---|
| Computed-torque PD | OpenArm DM motors in torque mode | Replace `GraspEnv.step_physics` with CAN-FD commands |
| Galbot gripper + position servo | Galbot gripper, `set_gripper_command(width_m, velocity_mps)` | `GripperSpec`; angle ↔ width from the official linkage |
| Silicone pad deflection | pad thickness from a side camera / depth, or stack a compliant caliper | `sea_force()` |
| Grip contact wrench | wrist 6-axis F/T, or a pad load cell | `grip_force()` |
| `cam_grasp` | external RealSense / head camera | `CameraSpec` |
| Grasp block | any 60 mm wide rigid block (density ~0.4 g/cm³) | `ObjectSpec` |

The PDL training pipeline is completely unchanged: as long as `(x, x', α)` and images
can be put into the same `PairDataset`, `pdl/train.py` can be reused as is.

## 6. Monitoring (deployment)

`evaluate_checkpoint` outputs:

* `corr_projection_logforce`: correlation between $u^\top z$ and $\ln F$ (should be
  near 1);
* `calibration_lo/hi`: the 1%–99% interval calibrated on in-range data;
* `fraction_out_of_calibration`: fraction of out-of-range forces falling outside that
  interval.

At deployment, treat $u^\top z$ as the force estimate: if it persistently leaves the
calibration interval, the model has left the training distribution and a fallback
controller should be triggered (report §7.4).
