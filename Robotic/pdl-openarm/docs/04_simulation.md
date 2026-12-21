# 04 · Simulation: physics, control, sensing

## 1. Time scales

| Layer | Rate | Notes |
|---|---|---|
| Physics integration | 1000 Hz | The cell's `<option timestep="0.001">` |
| Control / torque update | 500 Hz | 2 `mj_step` calls per control step |
| Image recording | 30 Hz | One frame every 17 control steps |
| Episode length | ≈ 4.5 s | ≈ 2250 control steps |

Phase durations (seconds): `settle 0.30 → traverse 0.55 → approach 0.45 → close 0.90
→ hold 0.60 → lift 0.50 → lower 0.40 → release 0.35 → retract 0.45`.

## 2. Low-level control: computed-torque PD (arm) + stock position servo (gripper)

* **Arm**: the seven right-arm joints are driven by a computed-torque PD
  (`τ = kp(q_des − q) − kd·qd + bias`, clipped to the actuator limits), exactly as in
  the previous version; gravity is feed-forward through `qfrc_bias`.
* **Gripper**: the vendored Galbot `position` actuator (kp 200, kv 0.35, torque limit
  set to 12 N·m) receives a hinge-angle command from the grip-force servo. The angle
  range is the official 0 … 1.703 rad (open … closed).
* **Silicone pads**: each pad is a body on a prismatic joint along the closing axis
  with `stiffness = 4.7 kN/m`, `damping = 8 N·s/m`, range 0 … 6.5 mm. The pads are
  the only compliant elements; the object is rigid.

## 3. Kinematics and IK

`ArmKinematics` is bound to the site `galbot_tcp` (0.1465 m from the gripper root on
the official `right_gripper_tcp_link`). IK is damped least squares on a scratch
`MjData`, 4 iterations per control step.

The grasp pose puts the TCP at the block's `(x, y)` at `table_top + 0.105 m`, plus a
`grasp_offset = 4 mm` along the approach axis: the pad centre sits 4 mm behind the
TCP, so this centres the pads on the block's side faces. The pre-grasp pose is
`pregrasp_gap = 0.110 m` in front of it.

## 4. Grip-force servo

The force loop is an integral controller on the **spring** force
`F_spring = k(x_R + x_L) + c(ẋ_R + ẋ_L)` (smooth), while the label is the **contact**
wrench (below). Per control step:

```
if F_target <= 0:            # release
    q_cmd -= open_rate * dt
elif F < 0.5 N:              # free travel until the pads touch
    q_cmd = min(q_cmd + free_rate*dt, q_measured + lead, close_angle)
else:                        # regulate
    q_cmd += clip(gain * (F_target − F), ±max_rate) * dt
```

* `close` ramps `F_target` from 0 to the setpoint over the first 45 % of `close_time`.
* The gripper **pre-closes during the approach** (open-loop to `q_touch −
  preclose_margin`), so the controlled closure starts a few millimetres from contact
  and low setpoints do not overshoot.
* The gripper's mechanical advantage is `dx/dq ≈ 31.7 mm/rad` per pad; the 12 N·m
  torque limit allows up to ≈ 190 N before saturation, the tested range is 4–45 N.
* `release` opens at `open_rate = 3 rad/s` independent of force.

Parameters (config): `grip_servo_gain = 0.05 rad/(N·s)`, `grip_servo_max_rate = 1.0
rad/s`, `free_close_rate = 0.15 rad/s`, `preclose_margin = 2 mm`, `preclose_rate =
2.5 rad/s`.

## 5. Sensor model

Two independent measurements per control step, mirroring a real cell:

| Log key | Meaning | How |
|---|---|---|
| `force_n` | **grip force, ground truth** | sum of the normal components of every pad–object contact wrench (`mj_contactForce`) |
| `sea_force` | silicone-spring force | `k(x_R + x_L) + c(ẋ_R + ẋ_L)` — an independent check that the silicone is the transducer |
| `compression` | total compression | `x_R + x_L` |
| `pad_r`, `pad_l`, `grip_angle`, `grip_cmd`, `object_z` | diagnostics | logged for every step |

In the hold phase the two must agree (test `test_contact_force_agrees_with_silicone_deflection`).

## 6. Validity criteria (`Episode.valid`)

An episode is valid when, at the requested setpoint:

1. mean hold grip force within 12 % of the setpoint (steady = last 60 % of hold);
2. peak grip force < 90 N;
3. hold-phase TCP error < 20 mm;
4. no pad reaches 95 % of its 6.5 mm stroke (no bottoming out);
5. the object is actually carried: its highest point during `lift` is ≥ 15 mm above
   its resting pose.

All 192 collected episodes (24 templates × 8 setpoints) are valid.

## 7. Force cues in the image

The visible pad geometry is re-scaled every control step as a volume-conserving
squash of thickness `T − x` with lateral scale `√(T/(T−x))` (the collision slab on the
slider is hidden; this is purely visual). At 45 N each pad is 4.8 mm thinner and ≈ 29 %
wider; at 4 N the change is 0.43 mm. The elevated side camera (`cam_grasp`) sees both
pads and the block between them, so the whole force range 4 → 45 N is a visible
squeeze at 128×128, without the object hiding the pads.

## 8. Real-time replay (the live demo)

`demo/session.py` runs the unmodified `GraspEnv` and hangs everything off
`GraspEnv.step_callback` (called after every 500 Hz control step):

| Work | Cadence | Why |
|---|---|---|
| Physics + torque control + IK + grip servo | 500 Hz | unchanged from collection |
| 128×128 encoder frame | display cadence (~15 Hz) | the model reads every ~66 ms, close to the 50–70 ms spacing of stored frame pairs |
| `ForceEstimator.predict` | 10–15 Hz | ~1.3 ms per call on CPU |
| 560×560 display render + HUD | 15–20 Hz, self-adjusting | presentation only |
| Wall-clock pacing | every step | `--speed 1.0` = real time |

Notes from measurement:

* **Physics is not the bottleneck**: an episode (2250 control steps, 4.5 s of
  simulation) computes in ~0.3 s, i.e. > 10× faster than real time. Rendering is.
* **Two GL contexts cost more than the renders**: alternating a 560² and a 128²
  `mujoco.Renderer` costs ~43 ms per pair versus ~17 ms for one 560² render, because
  each `Renderer` rebinds its own context. The demo renders the encoder view
  immediately after the display frame (one switch per display frame).
* **The encoder view is rendered natively at 128×128**, not downscaled from the 560²
  view: downscaling shifts the estimate by a median 5.6 % because the encoder was
  trained on native 128 px renders.
* Net effect on an M2 Max at 960×560: ~0.85× real time at 15–20 fps; the display
  cadence degrades gracefully rather than letting simulated time drift.
