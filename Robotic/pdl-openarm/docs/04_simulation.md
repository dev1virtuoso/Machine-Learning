# 04 · Simulation: physics, control, sensing

## 1. Time scales

| Layer | Rate | Notes |
|---|---|---|
| Physics integration | 1000 Hz | The cell's `<option timestep="0.001">` |
| Control / torque update | 500 Hz | 2 `mj_step` calls per control step |
| Image recording | 30 Hz | One frame every 17 control steps |
| Episode length | 3.55 s | 1775 control steps |

Phase durations (seconds): `settle 0.30 → traverse 0.55 → advance 0.40 → touch ≤0.8 → press 0.80 → hold 0.60 → retract 0.40`.

## 2. Low-level control: computed-torque PD

The stock cell uses `position` servos (kp = 200 / 100 / …). Measured under a 45 N
axial load, the TCP position error exceeds 12 cm and the force loop cannot converge.
During `press`, we therefore zero the servo gains for the right arm's seven joints
and instead use:

```python
tau = kp * (q_des - q) - kd * qd + qfrc_bias          # qfrc_bias = gravity + Coriolis
tau = clip(tau, ±tau_limit)                            # 40/27/7 N·m
apply(tau + qfrc_bias_other_dofs)
```

* `kp = stiffness_scale × tau_limit` (default `20 ×` → 800 / 540 / 140 N·m/rad)
* `kd = 0.08 × kp`
* Gravity feedforward reduces static sag from **9.7 mm to 0.5 mm** (measured; see the
  debugging notes in `docs/09`)

This matches the real OpenArm's torque-control interface (DM motors in torque mode);
it is not a "cheating rigid body".

## 3. Kinematics and IK

`sim/kinematics.py::ArmKinematics`

* FK/Jacobian are computed entirely on a **scratch `MjData`**, after copying the live
  `qpos` (lifter, fingers, other arm), guaranteeing exact agreement with the simulator.
* IK: damped least squares, `dq = Jᵀ(JJᵀ + 0.02²I)⁻¹[e_p; e_r]`, with joint clamping and
  a maximum of 0.05 rad per step.
* Orientation error uses the quaternion `quat2Vel` (avoiding the 180° singularity; a
  `cross`-form error vanishes at 180° and once made IK diverge).
* 7-DOF redundancy: `_follow()` does only 4 iterations per step with warm starts, and
  **pins** the lateral position and orientation to the force-plate center; tracking
  only the axial Jacobian row lets the arm drift along the null space (measured 3 cm
  of z drift).

## 4. Force control: admittance

```python
d_advance = clamp(gain * (F_target - F_measured), ±v_max) * dt
x_cmd += d_advance
q_ref  = IK(p_target(x_cmd), R_home)          # 4 iterations per control step
```

| Parameter | Value |
|---|---|
| `admittance_gain` | 0.012 m/(N·s) |
| `max_descend_speed` | 0.12 m/s |
| Force cap | 70 N (exceeding it sets `valid=False` for the episode) |
| Threshold to enter press | Contact force > 1.5 N |

The plant is a linear spring ($F = kx$), so the integrator converges directly to the
setpoint. Measured hold-force error over 4–45 N is **0.01%–0.2%**, with a standard
deviation below 0.02 N.

## 5. Sensor model

| Sensor | Source | Purpose |
|---|---|---|
| Axial force `force_n` | Contact wrench on the foam geometry projected onto the press axis | **Ground-truth label**, controller feedback |
| SEA force `sea_force` | $k\cdot q + c\cdot\dot q$ | Cross-validation (tests require the two to agree within 15%) |
| Joint position/velocity | `qpos` / `qvel` | Proprioceptive-ceiling baseline |
| Images | `cam_side` 128×128 RGB | Encoder input |

**Sign convention**: pressing is positive. `mj_contactForce` returns the wrench acting
on `geom2` along the `geom1→geom2` normal, so it must be negated when the tool is
`geom1` (the comment and tests in `PressEnv.contact_force` lock this down).

## 6. Validity criteria (`Episode.valid`)

1. Mean force over the last 60% of the hold phase is within 12% of the setpoint;
2. Peak force over the whole episode < 70 N;
3. Hold-phase position-tracking error < 2 cm;
4. Compression does not reach 95% of the stroke.

Episodes that fail are flagged and dropped during pairing
(`build_pairs(require_valid=True)`).

## 7. Force cues in the image

The foam is rendered as a "visual proxy": **length shrinks with compression and the
radius bulges to conserve volume** ($R = R_0\sqrt{L_0/L}$). This only changes
`geom_size` / `geom_pos` of the visual geom (`contype=0`); it does not affect
collision, so the physics is unchanged.

During `press` the force ramps linearly from 0 to the setpoint; during `hold` it is
steady. Comparing 4 N and 45 N hold frames, the foam length differs by 16 mm and the
radius by ~7%; at 128×128 that is about 9 px, which together with lighting and the
tool–plate gap is enough to learn from, but no longer "obvious at a glance" (see the
variation design in §01).
