# Safety

FABLE moves a real, heavy arm with a learned policy. The safety argument here is
deliberately conservative: **the machine-learning parts are never trusted with
safety**. They may fail at any time, in any way, and the system must still stop.

Read this before the first `--execute`. `docs/OPENARM.md` describes the hardware
integration; this document describes the safety case.

---

## 1. What is guaranteed, and by what

| property | mechanism | where |
|---|---|---|
| Every command is inside joint limits | `SafetySupervisor.step` clamps against `RobotCapabilities` (from the URDF model) with `joint_margin_rad` | `fable/robot/safety.py` |
| Every command is inside the cell | Cartesian workspace AABB + table plane | same |
| No command exceeds the speed limit | `max_eef_speed`, `max_joint_velocity_scale`, per-tick step clamp | same |
| A stale state cannot be acted on | freshness check (`state_freshness_ms`) | same |
| A dead policy cannot drive the arm | watchdog: `watchdog_ms` → decelerate to hold; `stop_ms` → latched stop | `fable/deploy/runtime/loop.py` |
| A failure cannot leave a command latched | any exception in a tick → hold command, `DEGRADED`/`FAULT`, no retry | same |
| The physical e-stop always wins | the controller's e-stop cuts motor power; FABLE additionally latches on its own e-stop signal | hardware + `SafetySupervisor.estop` |
| Adaptation cannot widen the envelope | the gate only admits weight updates; limits live in config and are enforced *after* the policy | `gate.py` → `safety.py` |

The ordering is the point: `policy → action space → IK → **supervisor** → robot`. The
supervisor is a pure function of (state, desired command, clock) and cannot be
influenced by the certificate, the adapter version or the model's confidence.

## 2. What is **not** guaranteed

Be explicit with yourself about this list:

* **Not hard real-time.** Python on a general-purpose kernel cannot guarantee a servo
  deadline. The loop is *soft* real-time: it measures lateness, counts misses, and
  degrades, but a 200 ms scheduler hiccup is possible. For tighter bounds: a
  PREEMPT_RT kernel, CPU isolation, `nice`/affinity (the config exposes both), and a
  servo controller that holds the last command on missed updates (the OpenArm
  `joint_trajectory_controller` interpolates and holds, which is why we send one point
  per tick with a short `time_from_start`).
* **Not obstacle-aware.** The workspace box and the table plane are the only spatial
  guards. Put the box around the *actual* free space; it cannot see a human hand.
* **Not force-limited by FABLE.** Compliance comes from the OpenArm's QDD motors and
  low gains. FABLE does not implement torque/force control or collision detection.
* **Not formally verified.** There is no proof, no TLA+ model, no certified
  controller. The safety case rests on simple, testable clamps and fail-closed
  behaviour, plus your acceptance tests.
* **Not a replacement for a safety-rated system.** If your application requires
  PL-d/SIL-rated safety, FABLE is not that component.

## 3. The envelope

Configured in `safety:` (`fable/deploy/config.py: SafetyConfig`). Every field is
enforced on every tick and every projection is logged as an event.

| key | meaning | default (OpenArm) |
|---|---|---|
| `max_eef_speed` | Cartesian speed cap | 0.05 m/s |
| `max_eef_step` | per servo-tick Cartesian step | 0.005 m |
| `max_joint_step` | per servo-tick joint step | 0.02 rad |
| `max_joint_velocity_scale` | fraction of the URDF velocity limit | 0.25 |
| `workspace_min/max` | allowed EEF box (world frame) | 0.9 × 0.9 × 0.57 m |
| `table_z` | no commanded EEF below this height | −0.02 m |
| `state_freshness_ms` | reject a command if the state is older | 200 ms |
| `max_tracking_error_rad` | commanded vs measured divergence → stop | 0.40 rad |
| `joint_margin_rad` | stay this far from hard limits | 0.05 rad |

Set the workspace box by measuring your cell, not by copying the defaults. A box that
is too large is not a safety feature; a box that is too small stops the task.

## 4. Fail-closed state machine

```
        connect
   IDLE ────────▶ ARMED ──(chunk ready)──▶ RUNNING
     ▲              ▲                         │  │
     │              │            deadline miss│  │stale state / watchdog / exception
     │              │                         ▼  ▼
     │              └──── reset ◀──── SAFE_HOLD ◀┘
     │                                   │
     │                       stop_ms / e-stop / backend failure
     ▼                                   ▼
  SHUTDOWN ◀────────────────────────  STOPPED / FAULT / ESTOP
```

* `SAFE_HOLD`: the last command is held and `velocity_scale` ramps to zero. The arm
  keeps its pose; nothing new is executed.
* `STOPPED` / `FAULT` / `ESTOP`: no further commands are sent. `ESTOP` is latched and
  requires an explicit `supervisor.reset()`; a human must confirm the cell is clear.
* There is no automatic recovery from `FAULT` or `ESTOP`. This is intentional: an
  arm that restarts itself after an unknown fault is more dangerous than one that
  waits.

## 5. The e-stop

Two independent channels:

1. **Physical** — the OpenArm e-stop (or your power cut). It removes drive power.
   FABLE sees the resulting stale/frozen state and latches its own `ESTOP`.
2. **Software** — `touch $ESTEP_FILE` (default `/tmp/fable.estop` in the OpenArm
   config). The loop checks the file every tick, stops commanding, and latches.

Test both before every first run of the day:

```bash
# terminal 1
python -m fable deploy --config configs/deploy/openarm_v2.yaml --tasks 1 --episodes 1 --i-understand-the-robot-moves
# terminal 2 (≈2 s later)
touch /tmp/fable.estop
```

Expected: the arm holds within one chunk period, `events.jsonl` records `estop`, the
process exits non-zero, and the controller gets no further commands.

## 6. Staged rollout (do not skip stages)

1. **Bench, no power to motors** — `fable preflight`. Config, model, checkpoint, ROS.
2. **Read-only** — `fable robot-check`. State rate, freshness, joint margins.
3. **Tiny motions** — `fable robot-check --execute --step-rad 0.02`, one joint at a
   time, hand on the e-stop. Confirms sign/offset/units.
4. **One task, one episode, 2 Hz policy, 0.02 m/s cap** — `fable deploy ... --set
   runtime.control_hz=2 safety.max_eef_speed=0.02`. Watch the whole episode.
5. **Short stream, slow** — 2–3 tasks, 2 episodes. Check the certificate audit in
   `REPORT.md` and the gate's skip rate.
6. **Full stream** — only after stages 1–5 pass *and* the audit verdict is PASS.

Deploy only with an operator present. "Unattended continual learning" is not a
supported mode, and nothing in this repository claims it is safe.

## 7. Human factors

* Clear the cell; know where the e-stop is; never reach into the workspace.
* Keep the workspace box conservative for the first week.
* Watch `policy_ms`/`gate_ms`/`ticks_missed` in the telemetry; a rising p99 means the
  control host is overloaded (thermal throttling, other processes, a slow checkpoint).
* If the arm does something unexpected, hit the e-stop first and read
  `events.jsonl` afterwards.
* Adaptation is silent by design. If the robot's behaviour changes during a session and
  you did not expect it, that is the adapter changing — check `adapters.jsonl` and the
  gate's `decisions.jsonl`.

## 8. Incident response

1. E-stop. Make the cell safe.
2. Preserve `runs/<name>/` (all telemetry is append-only JSONL).
3. Record: config fingerprint, adapter fingerprint, the last `decisions.jsonl` lines,
   the `events.jsonl` tail, and the certificate under which the run started.
4. Do not re-run until the cause is understood. If the cause is a safety-envelope
   bug, open an issue with the *run directory* and the config, not just a description.

## 9. Reporting a safety problem

Open an issue titled `SAFETY:` with the run directory, the config fingerprint and the
adapter fingerprint. Anything that produces motion outside the declared envelope is a
release blocker for this project, not a tuning issue.
