# Calibration and commissioning

Before a new arm (or a new mounting, payload, or firmware version) is allowed to
run a policy, four things have to be true. `icl-lora deploy calibrate` checks
them in order and aborts at the first failure.

```bash
icl-lora deploy calibrate --config configs/runtime_ros2.yaml --out results/deploy/calibration_hw
```

Every motion goes through the safety supervisor, so the procedure respects the
joint, velocity, torque, jump, and watchdog limits, and leaves the arm holding
its last pose if anything goes wrong.

---

## 1. Joint mapping

**What:** the state stream carries exactly the expected joint names, in the
expected order, with finite values.

**Why:** the ROS backend maps the message by *name*, not by index, so a
reordered or renamed stream is caught here rather than becoming a silent
permutation of the control law. The checkpoint guard repeats the check at
runtime for the adapter itself.

**Pass:** names and order match `ArmSpec.joint_names`; all values finite.
**Fail:** any missing/extra/renamed joint, or a non-finite value.

---

## 2. Gravity model

**What:** move to a set of static poses, wait for steady state, and compare the
measured joint effort against the gravity torque predicted by the host
rigid-body model (`openarm/dynamics.py`, validated against `mj_rne`), or by the
backend's device model when it has one.

**Why:** every subsequent torque command in torque mode is
`τ = k_p e + k_d ė + g(q)`. If `g(q)` is wrong — wrong sign, wrong mounting,
wrong payload — the arm leans on the PD loop, droops, and the policy
evaluation is measuring the wrong plant. The residual is the single most useful
number for deciding whether the model is trustworthy.

**Scoring:** per-joint RMS residual as a fraction of that joint's torque limit.

| residual | verdict | meaning |
|---|---|---|
| < 20 % | PASS | model is usable |
| 20–40 % | WARN | usable for a supervised run; investigate payload/mounting |
| > 40 % | FAIL | do not run torque mode |

**In this repository's MuJoCo parity run** (`configs/runtime_mujoco.yaml`, home
pose hold, vendor position actuators), the worst joint was
`openarm_left_joint5` at 0.032 N m = 0.46 % of its 7 N m limit: PASS. That is a
sanity check of the plumbing (the host model and the simulator agree), not a
claim about any particular physical arm.

---

## 3. Joint signs

**What:** command a small positive offset on each joint in turn and verify the
measured position moves in the commanded direction.

**Why:** an inverted encoder or an inverted CAN mapping is a wiring/configuration
error that no gain tuning can fix; it turns a feedback loop into a runaway. The
check is cheap and decisive.

**Pass:** the measured displacement for each joint has positive projection on the
commanded direction.
**WARN:** signs are correct, but a large fraction of the commanded motion appears
in *other* joints (coupling). This is normal for a serial chain under gravity
compensation on a soft control loop — moving joint 1 changes the load on every
distal joint, and the PD loop trades that against position error. On the MuJoCo
parity run joint 1 showed 52 % coupling and the check returned WARN with all
signs correct. Treat a WARN as "read the numbers", not "do not run".

**Fail:** a sign inversion, or a joint that does not move.

---

## 4. Home offset

**What:** for `home_offset_s` seconds, hold the declared home pose and average
the measured configuration; report `mean(q) − spec.home_q` per joint.

**Why:** URDF zero poses, encoder zero offsets, and mounting tolerances differ
from unit to unit. The *policy* does not depend on the absolute zero (it works
on differences), but a large offset means the "home" keyframe in the simulator
and the real robot are different configurations — which matters for limits,
gravity calibration, and reproducibility of experiments.

**Pass:** max |offset| < 0.10 rad. **WARN:** above that; re-zero the encoders or
record the offset in the deployment config.

**MuJoCo parity run:** 0.0226 rad max — the generated model's home keyframe and
the simulator agree by construction, so this number is the floor, not a hardware
measurement.

---

## 5. Output

```
results/deploy/calibration_hw/
├── calibration.json      # schema_version, timestamp, robot spec, per-check
│                         # verdicts/numbers, overall verdict
└── (nothing else: the procedure does not write trajectories)
```

The JSON is the commissioning record. Keep it with the run logs; if a policy
misbehaves weeks later, the calibration record tells you whether the plant
changed.

---

## 6. Suggested procedure for a new arm

1. Mount the arm, connect CAN, power up with the vendor tools, verify motor IDs
   and directions with the vendor demo — **before** this repository is involved.
2. Bring up `openarm_ros2` with `use_fake_hardware:=true`; confirm controllers.
3. Switch to `hardware_type:=real`, `robot_controller:=forward_position_controller`.
4. `deploy doctor` — fix every FAIL.
5. `deploy calibrate` — expect PASS on mapping/home, PASS or WARN on gravity and
   signs; record the JSON.
6. `deploy run` with a **hold** reference for a few seconds, hand on the E-stop.
7. Only then run a policy checkpoint.
8. For torque mode (test bench), repeat the gravity check with the actual
   payload; the position-mode vendor loop hides a wrong model, torque mode does
   not.

---

## 7. What can still be wrong after calibration

- A payload added after calibration (the gravity model no longer matches).
- A different mounting orientation (the model assumes Z-up, base at `mount`).
- Encoder drift or a slipping coupling (the home offset changes over time).
- Motor current limits changed in firmware (the torque model is unchanged but
  the achievable torque is not).
- CAN-FD timing problems under load (no calibration catches this; watch the
  run's jitter and watchdog counters).

Re-run `deploy calibrate` after any of these changes.
