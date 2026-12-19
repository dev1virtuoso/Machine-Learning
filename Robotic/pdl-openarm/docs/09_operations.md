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
# 1) Validate the scene and force tracking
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
| Force does not reach the setpoint | Increase `admittance_gain` (0.02) and `max_descend_speed` |
| Force oscillation | Decrease `admittance_gain`, increase `damping_ratio` |
| Large position-tracking error | Increase `stiffness_scale` (25–30); watch the torque limits |
| Images too dark | `light_jitter` / `<light>` intensity, or use `cam_wide` |
| Training too slow | Compare `--batch-size 96`, `--epochs 12`, `--device cpu` |
| Out of MPS memory | Lower `batch_size`, set `n_frames=1` |
| Demo visibly slower than real time | `--display-fps 12`, `--headless`, or `--renderer gl`; rendering, not physics, is the cost (physics runs ~14× real time) |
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
3. **Tool self-collides with the arm**: mounting the tool along the flange's -x
   direction pushes it into the wrist collision mesh. It now runs along the gripper
   axis (flange -z), lengthened to 0.200 m, with a regression test.
4. **Gripper hits the plate first**: the fingertips are shorter than the tool, but if the
   tool is too short (< 0.12 m) they touch first. A 0.200 m tool fixes this.
5. **Contact-force sign**: `mj_contactForce` returns the wrench acting on `geom2`; when
   the tool is `geom1` it must be negated. Cross-validated against the SEA spring force.
6. **Admittance sign**: the controller output is defined as "advance along the press
   axis", with positive meaning deeper. An early version kept the vertical-press
   "negative z" convention, so every press immediately backed off.
7. **Probe leakage**: splitting by frame lets frames of the same episode appear in both
   train and test, inflating $R^2$ (measured 0.999). We now group by
   `(template, episode)`.
8. **MPS adaptive pool**: `AdaptiveAvgPool2d(3)` is unsupported on 8×8 feature maps; we
   use 4×4.
9. **Config drifted from the data**: the shipped dataset was collected with
   `ToolSpec.stiffness = 2500` (the dataclass default, because `collect` was run
   without `--config`), while `configs/default.yaml` sets 1500. Building the demo
   environment from the YAML made the foam compress 1.67× too far for the same force,
   so every live reading came out ~1.6× high (4 N read as 6.7 N). `demo/runner.py`
   now rebuilds `cfg.env` from `artifacts/data/tier1/manifest.json`, and the live demo
   replays each template's exact collection-time scene (plate offset, camera jitter,
   light, distractor) from `data.seed` / `data.seed + 7`. This is also why the demo
   reports in-scene numbers: a model is only valid inside its data-generating scene.
10. **Tk cannot animate at demo speed**: rebuilding a `PhotoImage` or pasting into it
    costs ~30 ms per 960×560 frame on macOS (the pixels go through the Tcl
    interpreter), capping the demo at ~10 fps. The window is now an OpenGL textured
    quad via GLFW/PyOpenGL (both already MuJoCo dependencies) at ~3 ms, with Tk kept
    as an automatic fallback. Writing the encoder view with `env.render()` at its own
    cadence also ping-ponged two GL contexts (~26 ms per switch), fixed by rendering
    it immediately after the display frame.
11. **Retina framebuffer**: the OpenGL viewport was set from the window size in
    points (960x560) instead of `glfw.get_framebuffer_size` (1920x1120), so the
    whole demo was drawn into the bottom-left quarter of the window. The viewport
    and `read_pixels` now both use the framebuffer size, and the readback test
    checks that the frame fills it.

## 5. Path to the real robot

| Simulation | Real robot | What needs to change |
|---|---|---|
| Computed-torque PD | OpenArm DM motors in torque mode | Replace `PressEnv.step_physics` with CAN-FD commands |
| SEA compression | Encoder on the foam/elastic tool, or wrist F/T | `sea_force()` |
| Contact wrench | Wrist 6-axis F/T | `contact_force()` |
| `cam_side` | External RealSense / head camera | `CameraSpec` |
| Force plate | Force-calibration rig or workpiece | `PadSpec` |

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
