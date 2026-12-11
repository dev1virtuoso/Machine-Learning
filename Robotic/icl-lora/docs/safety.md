# Safety

**This software is a supervision layer, not a safety certification.** It cannot
replace a physical emergency stop, hardware current limits, or a risk
assessment of the cell. It is written to make the *software-visible* failure
modes boring and observable; everything that can hurt a person or the arm is
listed below with the mitigation that actually exists.

Read this page before a first powered run, and keep the physical E-stop in hand
the whole time.

---

## 1. Hazard analysis

| # | hazard | cause | consequence | mitigation |
|---|---|---|---|---|
| H1 | unexpected large motion | malformed policy output (NaN, huge action, sign error) | impact with cell/person | joint velocity cap, position jump guard, torque cap, joint-limit margins, soft start, supervision at fixed rate |
| H2 | gravity sag / drop | gravity compensation disabled or wrong model | arm falls to a stop, payload drops | gravity feed-forward torque in torque mode, vendor gravity compensation in position mode, droop measured by `deploy calibrate` |
| H3 | torque saturation while tracking | gains too high, policy commands too aggressive | lag, oscillation, limit cycle at the wrist | torque cap = `torque_scale × limit`, PD stability constraint on the control rate, rank/velocity caps |
| H4 | stale state (driver stall) | CAN dropout, node death, scheduler starvation | controller drives on an old measurement | watchdog on state age in the *backend clock*; hold + abort |
| H5 | over-current / obstruction | collision, pinch, mechanical bind, wrong sign | motor or gearbox damage, heating | over-current trip on measured effort (`overcurrent_ratio × limit` for N cycles) → latched e-stop |
| H6 | joint-limit violation | wrong calibration, bad reference, drift | mechanical stop impact, gear damage | command clamp inside the limits with a margin; measured-violation e-stop |
| H7 | wrong joint order / side | using a left-arm checkpoint on the right arm, remapped topics | silent misbehaviour, uncontrolled motion | joint names/order stored in the checkpoint and validated by `doctor`; ROS backend maps by name, not index |
| H8 | policy divergence | out-of-distribution state, adaptation failure | erratic motion | bounded action, velocity cap, jump guard, watchdog on jitter; operator aborts |
| H9 | command stream stops | host crash, network partition | arm holds last setpoint indefinitely | vendor position loop holds; the runtime's SIGINT/SIGTERM path writes a hold; a hardware E-stop is still required |
| H10 | runaway after a fault | automatic recovery | motion resumes with a person in the cell | safety abort never auto-resumes; e-stop latch requires explicit `acknowledge=True` |
| H11 | electrical | power, CAN transceiver, grounding | damage, fire | hardware BOM, fusing, vendor procedures — out of scope of this software |
| H12 | pinch points / human proximity | normal operation | injury | physical barriers, distance, trained operator, risk assessment — out of scope |

The software covers H1–H5, H7, H8 in code; H6 partially; H9–H12 only by
documentation and the operator's process.

---

## 2. The software safety layer

Implementation: `src/icl_lora/hardware/safety.py`, called from
`src/icl_lora/deploy/runtime.py` on every cycle. Unit tests:
`tests/test_safety.py`.

### 2.1 Checks and defaults

| mechanism | default | behaviour |
|---|---|---|
| joint-limit margin | 0.05 rad | commands clamped to `[lower+margin, upper−margin]`; measured violation latches e-stop |
| velocity cap | 0.5 × limit | velocity commands clipped; saturation reported |
| torque cap | 0.95 × limit | torque commands clipped; saturation counted |
| command jump guard | 0.20 rad/cycle | position setpoint step limited; a discontinuous policy cannot step the arm |
| watchdog | 0.25 s | state age above the timeout ⇒ hold + abort |
| over-current trip | 1.10 × limit, 10 cycles | measured effort above the ratio for N consecutive cycles ⇒ latched e-stop |
| invalid state | — | `RobotState.valid=False` ⇒ hold |
| e-stop latch | on | `trigger_estop()` latches; clearing requires `acknowledge=True` |

Per-cycle severity is reported as `SafetyLevel`: `ok`, `clipped`, `watchdog`,
`overcurrent`, `estop`, `invalid_state`; the flags tuple carries the details
(`jump_guard`, `state_out_of_limits`, ...). The runtime aborts on anything that
is not `ok`/`clipped`, and `clipped` events are counted in the run summary so a
saturated run is visible after the fact.

### 2.2 Hold semantics

- **position mode**: hold = the last measured configuration (clipped inside the
  limits). The vendor position loop keeps the arm there.
- **velocity mode**: hold = zero velocity.
- **torque mode**: hold = gravity feed-forward torque at the measured
  configuration. Zero torque would let the arm fall; that would be a safety bug,
  not a safe state.

### 2.3 Soft start

In torque mode the controller authority ramps from zero over
`controller.soft_start_time` (default 0.5 s in the deployment configs). In
position mode the vendor loop is active immediately, so the jump guard and the
velocity cap do the equivalent job; the soft start does not apply (documented in
`deploy/runtime.py`).

### 2.4 What the software cannot do

- It cannot detect a person in the workspace.
- It cannot stop a motor whose amplifier ignores commands.
- It cannot replace a physical E-stop wired to the motor power.
- It cannot catch a mechanical failure (bearing, belt) before the effort
  signature appears.
- It cannot make an out-of-distribution policy safe; it can only bound its
  output.

---

## 3. Hardware requirements (non-negotiable)

1. **Physical E-stop** within reach of the operator, wired to cut motor power.
2. **Mechanical hard stops** at the joint limits, and the arm mounted so a
   failure cannot reach a person.
3. **Current limits** configured in the motor drivers to protect the gearboxes.
4. **Barriers or markings** around the workspace, and no walkways through it.
5. **A second person** (or clear line of sight) for a first powered run.
6. **The payload and gripper** accounted for: adding mass changes the gravity
   torque and the safe gains.

The vendor's safety guide (`docs.openarm.dev`) is the authority on the hardware;
this page only describes what this repository adds on top.

---

## 4. Operator checklist

**Before power-on**

- [ ] Cell clear; barriers in place; nobody in the reachable volume.
- [ ] Physical E-stop tested (press it; motors must lose power).
- [ ] Arm bolted down; payload secured or removed.
- [ ] CAN interfaces configured and visible (`ip -details link show can1`).
- [ ] ROS 2 controllers `active`; `/joint_states` publishing.
- [ ] `icl-lora deploy doctor --config ...` prints no FAIL.
- [ ] `icl-lora deploy calibrate --config ...` prints PASS/WARN with a gravity
      residual you understand.
- [ ] Checkpoint is the intended one (printed path, sha256, joint order).
- [ ] `reference` is a hold or a trajectory you have inspected.
- [ ] `runtime.duration_s`, `rate_hz`, and `safety` values are the intended ones.

**During the run**

- [ ] Hand on the E-stop for the first minute.
- [ ] Watch the arm, not the terminal, for the first cycles.
- [ ] Abort (Ctrl-C) on any unexpected motion, noise, or heat.

**After**

- [ ] `run.json` shows the expected cycles and no watchdog/estop events.
- [ ] `episode.npz` exists; `deploy replay` metrics match the live summary.
- [ ] Power down per the vendor procedure.

---

## 5. Incident handling

1. Press the physical E-stop first; use Ctrl-C only as a secondary stop.
2. Do not re-enable until the cause is understood and documented.
3. The software e-stop latch is cleared by a *new* process, and only after an
   operator has inspected the arm; there is no remote "resume" command.
4. Preserve the run directory (`episode.npz`, `run.json`); it contains the
   per-cycle safety levels and flags that explain what happened.
5. If the incident involved a checkpoint, quarantine it; checkpoints are
   digest-checked, so editing one is detectable.

---

## 6. Reporting

A safety-relevant bug in this repository should be reported privately to the
maintainers rather than in a public issue (see `SECURITY.md`). Include the run
directory if you can; the logged safety levels and timing make the failure
reproducible.
