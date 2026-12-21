# 01 · Platform and scene design

## 1. Platform: OpenArm arm + Galbot gripper + silicone pads

The robot in this project is:

* **Arm** — OpenArm v2 right arm (7-DOF, redundant, torque-controllable), inside the
  official OpenArm bimanual cell (lifter, workbench table at z = 1.005 m, lights).
* **End-effector** — the official **Galbot parallel-jaw gripper**
  ([GalaxyGeneralRobotics/galbot_one_golf_description](https://github.com/GalaxyGeneralRobotics/galbot_one_golf_description),
  Apache-2.0, vendored in `src/pdl_openarm/vendor/galbot_gripper/`). The OpenArm stock
  fingers are removed; the gripper is bolted to the right flange through a 20 mm
  standoff.
* **Sensor** — two soft **silicone pads**, one bonded to the inner face of each finger.
  When the gripper closes on an object the pads compress; the camera sees it; the grip
  force is `F = k·(x_L + x_R)`. The same gripper still grasps normally — no probe is
  attached to the flange, and nothing has to be pushed.

| Candidate | Assessment |
|---|---|
| **OpenArm + Galbot gripper (selected)** | torque-control arm + an open-hardware gripper with a published MJCF/URDF, flat inner finger faces and a 0–0.12 m opening; the pads are a reversible modification |
| Galbot whole robot (G1/S1) | full humanoid; 29+ DOF balance adds nothing to a tabletop contact-force task and the arm dynamics are not the subject of PDL |
| Dedicated SEA probe + force plate (previous version) | accurate and simple, but the probe occupies the flange so the arm can no longer grasp; its force reading is not available during a normal grasp |
| RealMan / Nori / Unitree / Booster / PadBot / Turtles | closed hardware, no public MuJoCo description, or no force interface |
| Custom wheeled tower / trolley | no public kinematics or dynamics model, so third parties cannot reproduce it |

---

## 2. Why the force is measured with silicone on the fingers

The PDL method needs a quantity that is (a) controllable, (b) measured in the
simulator, and (c) **visible in the observation** so a representation can learn it.
The silicone pads satisfy all three *without taking away the gripper's function*:

* a grip force compresses the pads by a known amount (`x = F/(2k)`), so the label is
  exact;
* the pads bulge sideways (volume conservation), so the compression is visible in the
  camera image;
* the pads are on the **inner** gripping faces, so grasping and measuring happen at
  the same time — the old design measured while pushing a plate, i.e. while *not*
  grasping.

The previous SEA-probe design is kept in the git history; it is no longer part of the
pipeline.

---

## 3. Task: grasp the standing block, hold a grip-force setpoint, lift, release

1. The right arm starts at the home keyframe with the gripper open.
2. The TCP (`galbot_tcp`, 0.1465 m from the gripper flange) moves in a straight line
   to a pre-grasp pose 0.11 m in front of the block, then to the grasp pose at the
   block's half-width and 0.105 m above the table. During the approach the gripper
   pre-closes to just short of the object.
3. The **grip-force servo** closes the gripper until the pads exert the requested
   force (8 setpoints: 4, 5.6, 8, 11, 16, 22, 31, 45 N), ramping over the first 45 %
   of `close_time`, then regulates it during `hold`.
4. The arm lifts the block 40 mm, lowers it, opens the gripper and retracts.

One episode is 4.25 s (2125 control steps at 500 Hz).

### 3.1 Why a standing block (and a flat pad)?

* The Galbot fingers are long blades (≈ 65 mm). A round object wider than the 26 mm
  pad lets the bare metal finger tips touch the far side of the object, so part of the
  force would bypass the silicone. The block's depth (30 mm) ends before the finger
  tips, its flat faces touch only the pads, and the contact normal is exactly the
  closing direction.
* It stands 160 mm tall and is grasped 105 mm above the table so the lower finger
  clears the table by ~4 cm (half the 0.125 m opening is below the TCP).

### 3.2 Gripper geometry (from the official description)

| Quantity | Value |
|---|---|
| Drive hinge `right_gripper_joint` | 0 … 1.703 rad; **0 = fully open**, 1.703 = closed |
| Finger face gap | 125 mm (open) → 2.3 mm (closed), ≈ −61.7 mm/rad |
| Coupled joints (equality constraints) | r/l inner knuckles, r/l knuckles, r/l fingers follow the drive with ±1 gains |
| TCP | `right_gripper_tcp_link`, 0.1465 m from the gripper root |
| Actuator | position servo, kp 200, kv 0.35; stock torque limit 3.825 N·m → **raised to 12 N·m** (the stock limit caps grip force at ≈21 N; the Galbot SDK accepts higher effort) |
| Mount | gripper +x → flange −z (approach), gripper +y → flange +y (opening); 20 mm standoff so the palm clears the wrist link |

The pads are added in `sim/scene.py` as children of the two finger bodies; they are
excluded from collision with the gripper's own links (they overlap the knuckle at
rest) and with the arm. The block rests on the table with a free joint; the gripper
and arm are bolted parts, so gripper↔arm contacts are excluded as well.

### 3.3 Silicone pads

| Quantity | Value |
|---|---|
| Size (length × width × thickness) | 26 × 18 × 12 mm |
| Material | solid silicone, Shore 00-30 (≈ 120 kPa) |
| Stiffness | k = 4.7 kN/m per pad (E·A/t) |
| Stroke | 6.5 mm per pad |
| Friction | µ = 1.2 (silicone on rigid plastic) |
| Mounting on the real cell | 3M 9448A 0.15 mm tape |

At 45 N each pad compresses 4.8 mm (40 % strain) and bulges visibly; at 4 N it is
0.43 mm. `docs/SILICONE.md` gives the full calculation and concrete Taobao products.

---

## 4. Scene variation (avoiding the "memorize the scene" shortcut)

Each of the 24 templates draws, once and deterministically from `data.seed`:

* object `(dx, dy)` offset: `N(0, 8 mm/2)` clipped to ±8 mm;
* object half-width: nominal 30 mm ± 3 mm;
* camera jitter: position `N(0, 10 mm)`, orientation `N(0, 1.5°)` per axis;
* key-light intensity ±15 %;
* a coloured distractor block on the table (never touched).

Within a template the same scene is replayed at all 8 grip-force setpoints: the only
thing that changes between two episodes of a template is the grip force, i.e. the
silicone compression. That is the Tier-1 dimensional-pair condition.

## 5. Cameras

| Name | Position → target | Purpose |
|---|---|---|
| `cam_grasp` | (0.470, −0.430, 1.430) → (0.655, −0.165, 1.075), fovy 30° | **Primary observation**: elevated side view in which both pads' compression is legible |
| `cam_side` | (0.560, −0.520, 1.220) → (0.655, −0.165, 1.075) | Second side view (cross-view / occlusion check) |
| `cam_wide` | (0.90, −0.72, 1.58) → (0.40, −0.16, 1.05) | Whole-cell context |

The encoder only ever sees `cam_grasp` at 128×128; the live demo shows it large with
a 128² inset labelled "model input", and `w` toggles the display to `cam_side`.

## 6. Risks and mitigations (simulation layer)

| Risk | Mitigation |
|---|---|
| Gripper crushes the object (soft default contact) | pad/object contacts use `solref=[0.002, 1]`, `solimp=[0.95, 0.99, 0.001, 0.5, 2]`; the 3.825 N·m stock torque limit was also too low for 45 N |
| Bare finger metal touches the object | block depth < pad span; regression test `test_gripper_only_touches_object_with_pads` |
| Pads collide with their own knuckles | exclude pairs pad ↔ every gripper link; test |
| Gripper palm overlaps the wrist | 20 mm standoff + exclude gripper ↔ right-arm contacts |
| Object squeezed out sideways | pads centred on the object (`grasp_offset`), pre-close short of contact, slow final approach (0.15 rad/s) |
| Force servo overshoot | pre-close during approach, `contact_eps` hand-over, spring-force feedback, tuned integral gain |
| Low-force stiction/slip | setpoint range starts at 4 N; 192/192 collected episodes valid |
