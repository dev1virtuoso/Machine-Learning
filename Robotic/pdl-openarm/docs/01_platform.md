# 01 · Platform and scene design

## 1. Platform: OpenArm (enactic)

OpenArm is an open-source 7-DOF humanoid robotic arm with an official MuJoCo v2
description (Apache-2.0). This project vendors the `v2/` directory of
`openarm-mujoco 2.3.0` and **modifies none of the original files**; every scene
extension is layered on at load time through the `MjSpec` API, so:

* the scene can be rebuilt bit-for-bit (same MJCF, same parameters);
* when the official model is updated, the vendor directory can be replaced directly;
* `pdl-openarm scene --dump` emits the fully composed XML for auditing.

| Item | Value |
|---|---|
| Degrees of freedom | 7 (shoulder 3 / elbow 1 / wrist 3) + 2 gripper |
| Official cell workbench | z = 1.005 m |
| Arm base (cell) | (0.185, 0, 1.34) m (on the lifter) |
| Joint torque limits | 40 / 27 / 7 N·m (by motor model) |
| Simulation physics step | 1 ms (cell default) |

## 2. Why not use the official cell's built-in tasks

The official cell ships with peg-in-hole, valve, and tool-use scenes, but in those
tasks the force is **implied by geometric error**; it is not a quantity that can be
freely specified. PDL needs:

> paired observations of the same scene and the same trajectory where **only the
> contact force differs** (report §3.3 / §4.4 Tier 1).

This project therefore defines a "force setpoint" task: a vertical force plate plus a
series-elastic tool (next section).

## 3. Task: horizontal pressing against the force plate

```
        z
        ↑        OpenArm right arm
        │      ╔══════════╗
        │      ║  flange  ║
        │      ╚════╤═════╝
        │           │  ← tool along the gripper axis (world +x)
        │        ┌──┴──┐
        │        │ SEA │  foam tip: k = 2500 N/m, stroke 45 mm
        │        └──┬──┘
        │     ══════╪══════════  ← force-plate front face x = 0.660
        └──────────┴──────────► x
```

* Force plate: 140 mm × 140 mm, 20 mm-thick vertical plate, bolted to a post and base
  (static).
* Tool: flange → collar → rigid shaft → **foam tip (prismatic joint + spring)**.
  An axial force F produces a compression x = F/k. That compression is simultaneously
  1. a **physical sensor** (SEA, equivalent to a wrist F/T sensor), and
  2. a **visual cue** (the foam shortens and widens; see the `cam_side` images).
* The controller drives the measured axial force to the setpoint (an admittance
  integral law), so each episode's ground-truth force is a **measured** value rather
  than a commanded one.

### 3.1 Why horizontal pressing rather than vertical pressing

Measurements (`tests/test_sim.py` and development records) show that making the tool
axis point straight down requires rotating the flange by about 90°, but wrist pitch
(joint 6) has only ±45° of travel and is **unreachable** above the force plate.
Forcing a solution leaves IK at the joint limits and makes the tool collide with
`link6`'s collision mesh.

Horizontal pressing keeps the tool in the gripper's natural direction:

* it avoids the wrist limit entirely (translation only);
* tool and arm collision geometry cannot interfere (regression test
  `test_tip_only_touches_the_plate`);
* the gripper fingertips (11 cm shorter than the tool) cannot hit the plate first —
  the tool is 0.200 m long and the fingertips reach only about 0.09 m.

### 3.2 Tool geometry and scale

| Parameter | Value | Description |
|---|---|---|
| `flange_to_tip` | 0.200 m | Flange to foam face |
| `collar_half_len` | 0.014 m | Clamping section |
| `shaft_length` | 0.070 m | Rigid shaft |
| `foam_length` | 0.090 m | Compressible foam |
| `tip_radius` | 0.020 m | Foam radius |
| `stiffness` | 2500 N/m | Linear spring |
| `stroke` | 0.045 m | Travel limit (saturation guard) |

The 4–45 N force range corresponds to 1.6–18 mm of compression (2%–20% of the foam
length), which is enough to identify in a 128×128 image (about 1–9 px of length
change plus visible lateral bulging) without saturating.

## 4. Scene variation (avoiding the "memorize the scene" shortcut)

In addition to force-plate position jitter (±12 mm), every template randomizes:

| Variation | Magnitude | Purpose |
|---|---|---|
| Camera position | ±20 mm | Different viewpoints; the representation must generalize |
| Camera rotation | ±3° | As above |
| Key-light intensity | ±15% | Photometric invariance |
| Distractor position/color | ±50 mm / ±0.15 RGB | Force the representation to focus on tool–plate contact |

These are **nuisance** factors: they do not affect the force label, but they stop a
high R² from being trivial. Ablations (see `docs/08_results.md`) show that adding
these variations significantly lowers the frozen representation's R², which is what
makes PDL's gain meaningful.

## 5. Cameras

| Name | Position | Purpose |
|---|---|---|
| `cam_side` | (0.520, −0.450, 1.300) → (0.665, −0.165, 1.115), fovy 32° | **Primary observation**: close side view, compression clearly visible |
| `cam_above` | (0.550, −0.520, 1.520) | Alternate viewpoint (cross-view check) |
| `cam_wide` | (0.90, −0.72, 1.58) | Whole-cell context |
| Official `camera_head_*` / `camera_wrist_right` | Built into the cell | Left available |

`cam_side` is the *only* observation the model ever gets: in training it is the
128×128 render stored by `collect`, and in the live demo ([DEMO.md](DEMO.md)) it is
rendered natively at 128×128 so the encoder sees the same thing it was trained
on. The demo shows it large on screen with a 128² inset labelled "model input",
and the `w` key toggles to `cam_above` (`cam_wide` is mostly blocked by the
lifter from the demo's viewpoint).

## 6. Risks and mitigations (simulation layer)

| Risk | Mitigation |
|---|---|
| Tool self-collides with the arm | Horizontal-press geometry + `test_tip_only_touches_the_plate` regression test |
| Rigid-body position servo too soft (sag >10 cm under load) | Switch to computed-torque PD (torque interface, matching the real robot) |
| Force plate blocks the gripper | Tool is 0.200 m long; fingertips sit 11 cm behind it |
| Force-control oscillation | Admittance integration + velocity limiting + force cap |
| Compression saturation | 45 mm stroke, 18 mm maximum in the experiments; `valid` flags saturated episodes |
| Wrong sign of the contact force | Cross-check against the SEA spring force (`test_contact_force_agrees_with_sea_deflection`) |
