# Architecture

FABLE is two systems in one repository, deliberately separated:

1. a **research core** (`fable/theory`, `fable/models`, `fable/data`, `fable/continual`)
   that proves and measures the forgetting identity on a proxy VLA, in seconds, on a
   laptop; and
2. a **deployment stack** (`fable/deploy`, `fable/robot`, `fable/certify`, `fable/bench`)
   that runs the same idea on a real arm with a real VLA head, with a control loop,
   safety envelope, telemetry and an auditable certificate.

The research core is the *evidence*. The deployment stack is the *product*. They share
the theory module and the task definitions, nothing else — so a change to the
deployment cannot silently invalidate a published number, and a change to the theory is
immediately exercised by both.

---

## 1. The two execution paths

Everything follows from one decision: **admission control is a training-time
decision, so it must not live on the control path.**

```mermaid
flowchart TB
    subgraph control["control path — hard deadline, every tick"]
        R[robot.read] --> O[Observation]
        O --> S[cached ActionChunk?]
        S --> I[interpolate to servo rate]
        I --> A[action space: to_robot]
        A --> V[SafetySupervisor.step]
        V --> C[robot.send]
    end
    subgraph adapt["adaptation path — background, soft deadline"]
        B[(labelled ring buffer h,y)] --> T[AdapterTrainer.step — proposal]
        T --> G{AdmissionGate}
        G -->|accept / throttle| K[commit + publish AdapterVersion]
        G -->|skip| X[no-op, Adam state unchanged]
        K --> L[(AdapterBank)]
    end
    P[VLAPolicy.act<br/>policy rate] --> S
    O -.->|capture_features| B
    L -.->|atomic swap at chunk boundary| S
    K -.-> M[DriftMonitor] --> N[conformal update] --> G
```

| | control path | adaptation path |
|---|---|---|
| rate | 100 Hz servo, 5–10 Hz policy | as fast as the GPU allows |
| deadline | hard (`servo_hz`) | none |
| may block | never | yes |
| touches torch | only inside `policy.act` | yes |
| may fail | must fail closed (hold/stop) | must fail isolated (log, retry) |
| measured in | `latency.json`, `ticks.jsonl` | `decisions.jsonl` |

The two paths meet at exactly one object: `AdapterVersion` — an immutable snapshot of
the dense adapter deltas plus its certificate id. The control loop takes it from an
`AdapterBank` at a chunk boundary; nothing else is shared.

**Why this matters for the "gate latency" objection.** A synchronous gate at `d = 4096`
costs tens of milliseconds; a 100 Hz servo tick costs hundreds of microseconds. Gating
inside the tick is therefore infeasible at any interesting control rate. FABLE does not
gate inside the tick: it gates *adaptation*, which happens between or behind episodes.
`fable latency-bench` measures both architectures and reports deadline misses
(`docs/LATENCY.md`). The synchronous mode still exists (`runtime.sync_gate: true`)
because it is the honest way to measure what we are avoiding.

---

## 2. Module map

```
fable/
├── theory/                 T1 exact identity, T2 rank/angle bound, T3 accumulation
│   ├── linear_regression.py    exact_forgetting(), rank_bound(), sketches
│   ├── subspace.py             CovarianceSketch, StreamingMoments, principal angles
│   └── risk.py                 RiskLedger (research-core budget register)
│
├── certify/                THE DEPLOYMENT CERTIFICATE (drift + conformal + sketch gap)
│   ├── sketch.py               SpectralSketch, SpectrumFitter (streaming, O(d·r) memory)
│   ├── predictor.py            TaskStats, DeltaPredictor, per-step growth bounds
│   ├── drift.py                FeatureMonitor, CUSUM, registered vs live statistics
│   ├── conformal.py            SplitConformal (offline), AdaptiveConformal (ACI, online)
│   ├── certificate.py          Certificate: immutable, hashed, serialisable, decide()
│   └── audit.py                predicted vs measured, coverage, PASS/WARN/FAIL
│
├── deploy/
│   ├── api.py                  RobotBackend, VLAPolicy, ActionChunk, AdapterVersion, ...
│   ├── config.py               DeployConfig (typed YAML, dotted overrides)
│   ├── engine.py               DeploymentEngine: build → preflight → run stream → report
│   ├── policy/                 toy | sim (MiniVLA) | hf | openvla | lerobot backends
│   ├── adapt/
│   │   ├── moments.py          MomentAccumulator -> Σ sketch, G, ref loss
│   │   ├── buffer.py           labelled ring buffer (features + targets only, TTL)
│   │   ├── gate.py             AdmissionGate: project → rank ladder → scale → skip
│   │   ├── worker.py           background learning thread + conformal + drift wiring
│   │   └── mode.py             gate-necessity decision (does the gate pay for itself?)
│   ├── runtime/
│   │   ├── loop.py             ControlLoop: state machine, interpolation, watchdog
│   │   ├── swap.py             AdapterBank: atomic versioned swap, pinning, rollback
│   │   ├── clock.py            monotonic clock, drift-free PeriodicTimer, deadlines
│   │   ├── latency.py          percentile series, stage timers, reports
│   │   └── budget.py           LatencyGovernor: sync vs deferred, ladder degradation
│   └── ops/telemetry.py        bounded-queue JSONL, Prometheus text, artifacts
│
├── robot/
│   ├── kinematics.py           URDF-free FK / geometric Jacobian / DLS IK for a 7-DoF chain
│   ├── safety.py               SafetySupervisor: limits, workspace, freshness, e-stop latch
│   ├── mock.py                 digital twin of the tabletop cell (NumPy simulator)
│   ├── openarm.py              OpenArm over ROS 2 (joint states + trajectory/position ctrl)
│   └── ros2_types.py           structural stand-ins + FakeRos2 (tests without ROS)
│
└── bench/                  semantic-conflict benchmark + statistics
    ├── protocol.py             Wilson CI, bootstrap, power analysis, paired comparison
    ├── families.py             appearance | goal | sequence | distractor | heldout suites
    ├── runner.py               methods × suite × protocol → artifacts + REPORT.md
    └── external.py             contract + manifests for CLARE/DMPEL/SkillsCrafter/LeRobot
```

---

## 3. One adaptation cycle, end to end

```
1. collect      demonstrations arrive as (h, y): action-head input, flattened action chunk
                mock: scripted expert | hardware: teleoperation segment / corrections
2. accumulate   MomentAccumulator: Σ‖h‖², Σh, Σh yᵀ, E‖y‖²   → Σ_t sketch, G_t, L_t(W_ref)
3. register     at the end of the task's demonstrations:
                W_ref = current effective head weights;  ε_t = budget_frac · L_t(W_ref)
                Certificate.build(tasks=[...], conformal state) → immutable, hashed
4. propose      AdapterTrainer.step(): Adam on a *copy* of the deltas; live adapter untouched
5. decide       AdmissionGate: project onto old-subspace complement → walk rank ladder →
                walk step scales → accept the first admissible point, else skip
6. commit       AdapterTrainer.commit(deltas): only the gated deltas land
7. publish      AdapterVersion(version+1, dense deltas, certificate_id) into AdapterBank
8. measure      for every registered task: realised ΔL from buffered (h, y) pairs
                residual = measured − predicted  → AdaptiveConformal.update
                drift = live features vs registered statistics → WARN / ALARM
9. re-seal      Certificate.with_conformal(state).with_drift(report) — a new immutable id
```

Step 8 is the difference between the research core and the deployment: the research
certificate is exact *given the registered moments*; the deployment certificate
measures its own error against reality and widens with a finite-sample correction. If
the correction stops covering the error, or the features drift beyond the alarm
threshold, the certificate is **invalidated** and the gate refuses all further updates
until re-calibration. That is a deliberate fail-closed design.

---

## 4. Data flow and memory

At production geometry — `d = 4096` (3B VLA action head input), `m = 56`
(`chunk_size 8 × action_dim 7`), `k = 64` sketch rank, 8-bit/16-bit storage:

| object | shape | bytes | note |
|---|---|---|---|
| adapter delta `D` | `m × d` | 0.87 MiB (fp32) | the only trainable tensor |
| Adam moments | `2 × m × d` | 1.75 MiB | transient, adapter-sized |
| `W_ref` | `m × d` | 0.87 MiB (fp16) | per task |
| `G_t` | `m × d` | 0.87 MiB (fp16) | per task |
| `Σ_t` sketch | `k × d` + `k` + scalar | 0.50 MiB (fp16) + exact trace | per task |
| live drift monitor | `d × r`, `r = 128` | 2.0 MiB (fp32), transient | one, not per task |
| labelled buffer | `capacity × (d + m)` | configurable, TTL-bounded | features + targets only |

≈ **2.3 MiB per registered task**, versus `8d²` = 128 MiB for an exact float64
covariance — the number the deployment actually has to fit on an edge device. The
sketch's discarded mass is *not* dropped from the bound: the exact trace is stored, so
the bound remains valid and the gap is reported (`Certificate.storage_report()`).

---

## 5. Failure modes and what happens

| failure | detection | behaviour |
|---|---|---|
| policy inference slow / raises | deadline overruns, exception | hold last safe command, `SAFE_HOLD`; > `max_overruns` → `FAULT` |
| action chunk stale | watchdog (`watchdog_ms`) | decelerate to hold, then latched stop (`stop_ms`) |
| state older than `state_freshness_ms` | supervisor | command dropped, `DEGRADED` |
| command outside limits/workspace | supervisor | projected to the envelope, event logged, `clamped=True` |
| e-stop (physical or `estop_file`) | latched flag | hold + latched stop, requires explicit reset |
| certificate invalidated (drift/coverage) | worker | adaptation stops, robot keeps running the last adapter |
| gate rejects everything | utilisation | skip; no parameter move; logged as `skip_rate` |
| backend dies | `healthy == False` | loop stops commanding, `FAULT` |

The control path never retries a failing command: a dropped command is a hold, and a
hold is safe. This is the "fail closed" rule; see `docs/SAFETY.md`.

---

## 6. Where the numbers come from

| claim | measured by | in this repo |
|---|---|---|
| forgetting identity is exact | `fable validate-theory`, `tests/test_theory.py` | yes |
| certificate bound covers measured ΔL | `fable audit`, `certify.audit` | yes (per run) |
| gate latency vs control period | `fable latency-bench` | yes (this machine) |
| semantic-conflict behaviour | `python -m fable.bench.runner` | yes (simulator) |
| closed-loop success on the mock arm | `fable deploy --config configs/deploy/mock.yaml` | yes (proxy policy) |
| behaviour on a real 3B VLA / OpenArm | *nothing in this repo* | **no — must be run by you** |

The last row is the important one. Every document states which side of that line its
numbers are on, and the deployment prints the same distinction in its report.
