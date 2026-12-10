<div align="center">

# FABLE

**Certified continual adaptation for VLA action heads — on a real robot arm.**

Keep learning new manipulation skills on an OpenArm without losing the ones you already have,
with a *budget you can audit* rather than a regulariser you have to trust.

[![CI](https://github.com/your-org/fable-vla/actions/workflows/ci.yml/badge.svg)](.github/workflows/ci.yml)
[![Python](https://img.shields.io/badge/python-3.9%2B-blue)](pyproject.toml)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)
[![Tests](https://img.shields.io/badge/tests-492%20passing-brightgreen)](tests/)

[Architecture](docs/ARCHITECTURE.md) ·
[Certificate](docs/CERTIFICATE.md) ·
[OpenArm](docs/OPENARM.md) ·
[Safety](docs/SAFETY.md) ·
[Latency](docs/LATENCY.md) ·
[Evaluation](docs/EVALUATION.md) ·
[Limitations](docs/LIMITATIONS.md)

</div>

---

A robot that keeps learning after deployment has one failure mode that no benchmark
hides: the adapter that lets it pick up a new object also erases the skill it learned
last week. FABLE turns the *linear-regression forgetting identity* into an online
admission controller for that adapter, and then does the unglamorous engineering needed
to run it on a physical 7-DoF arm:

* **the identity** — for the action head's last linear layer, with frozen features `h`,
  `L_t(W) − L_t(W_ref) = tr(D Σ_t Dᵀ) + 2 tr(D G_tᵀ)` exactly, from two small matrices
  per task and *no stored data*;
* **the certificate** — an immutable, hashed object that bounds the loss increase of
  every previously learned task for the update about to land, with a rank-`k` sketch
  whose discarded mass is **exactly traceable** and an **adaptive conformal** correction
  that gives finite-sample coverage on the *deployed* distribution, not just the
  registered one;
* **the runtime** — a 100 Hz servo loop that never calls the gate, a background
  adaptation worker, immutable adapter hot-swap at chunk boundaries, and a safety
  supervisor that clamps and fails closed;
* **the evidence** — measured closed-loop success and forgetting on the robot's own
  tasks, per-run audits of predicted vs measured forgetting, latency and memory numbers
  you can reproduce with one command.

What this repository does **not** contain is a claim that it has been run on a 3B VLA on
hardware. It has not. Every number below is labelled with where it came from, and
[`docs/LIMITATIONS.md`](docs/LIMITATIONS.md) lists the gaps explicitly.

---

## Quickstart (no hardware, ~2 minutes)

```bash
git clone https://github.com/your-org/fable-vla && cd fable-vla
python -m pip install -e ".[dev]"
python -m pytest tests/ -q                       # 492 tests, ~20 s on CPU

python -m fable preflight --config configs/deploy/mock.yaml   # static checks, no motion
python -m fable deploy    --config configs/deploy/mock.yaml \
        --tasks 2 --episodes 1 --eval-episodes 1 --quiet       # closed loop on the digital twin
```

Every run writes a self-describing directory: config fingerprint, certificate,
`ticks.jsonl` (one line per servo tick), `decisions.jsonl` (every gate decision with its
per-task bounds), `events.jsonl`, `latency.json`, `success_matrix.csv` and a
`REPORT.md` that states what the numbers do and do not show.

## On real hardware (OpenArm 2.0)

```bash
ros2 launch openarm_bringup openarm.bimanual.launch.py \
    arm_type:=v2.0 use_fake_hardware:=false right_can_interface:=can0

python -m fable preflight   --config configs/deploy/openarm_v2.yaml
python -m fable robot-check --config configs/deploy/openarm_v2.yaml                    # read-only
python -m fable robot-check --config configs/deploy/openarm_v2.yaml --execute \
        --i-understand-the-robot-moves                                                  # ±0.02 rad per joint
python -m fable deploy      --config configs/deploy/openarm_v2.yaml \
        --tasks 1 --episodes 1 --i-understand-the-robot-moves \
        --set runtime.control_hz=2 safety.max_eef_speed=0.02
```

Read [`docs/SAFETY.md`](docs/SAFETY.md) before the first motion and
[`docs/OPENARM.md`](docs/OPENARM.md) for the wiring. The kinematics are transcribed
from `openarm_description` (v1.0 and v2.0), the ROS 2 interface targets
`ros2_control` at 100 Hz, and every command passes through an independent supervisor
that clamps joint limits, the workspace box, per-tick Cartesian/joint steps, speed and
state freshness — the certificate never touches those limits.

---

## What changed in v0.2, and why

The v0.1 prototype was a proxy experiment (a 0.5 M-parameter MiniVLA in a NumPy
tabletop scene, 12 closed-loop episodes, exact covariance per task, gate on the
training step). The five credible objections to it were taken as the design brief:

| objection | what this version does about it |
|---|---|
| **The proxy cannot speak for a real VLA.** The identity is exact only for frozen features and the *registered* distribution. | A drift-aware certificate: a feature monitor (mean shift, projected covariance shift, principal angles, CUSUM) plus an **adaptive conformal** layer (ACI) whose quantile is the measured prediction error on the deployment stream. Coverage is reported every update; a sustained shortfall invalidates the certificate. `fable audit` replays the predicted-vs-measured comparison. |
| **Plain sequential LoRA may already be stable on large VLAs.** | The question is measured, not assumed: `fable decide-gate` runs both modes on the deployment's own task order and returns a verdict with confidence intervals and the episode budget needed to resolve it (`fable/deploy/adapt/mode.py`). `adaptation.mode: auto` uses that evidence. |
| **Gate latency and memory are deployment blockers** (`8d²` exact Σ = 128 MiB/task at `d=4096`). | The gate is **off the control path** by construction; measured: 0/40 missed servo deadlines deferred vs **39/40 missed** synchronous at 25 ms gate cost, 20 Hz control. Memory: sketch + retained matrices = **4.0 MiB/task** vs 128 MiB dense, with the discarded spectral mass charged to the bound so the certificate stays valid. |
| **The task conflicts were "friendly".** | A semantic-conflict benchmark with `goal` family tasks that have **identical initial pixels and different goals** (only the instruction differs), plus sequence/distractor/heldout families and a rigorous protocol (Wilson + paired bootstrap, Holm correction, power analysis). Quick mode is a pipeline check and says so in its report. |
| **No comparison with real CLA RE/DMPEL/SkillsCrafter-style systems.** | `fable/bench/external.py` defines the comparison contract and manifests with honest `external-not-run` status; the in-repo harness runs FABLE, ungated, EWC, fixed-rank and sequential LoRA on one protocol, and the report prints *inconclusive* instead of ranking noise. |

## The certificate in one screen

```
per registered task t (action head, d=4096, m=56, k=64, fp16 sketch):
    W_ref_t (m×d)          skill reference      0.87 MiB
    G_t     (m×d)          residual correlation 0.87 MiB
    Σ_t → U,λ (k×d)        input sketch         0.50 MiB  + exact trace (8 B)
    ε_t = budget_frac · L_t(W_ref_t)                  the forgetting budget

for a candidate update W = W_base + D:
    pred_t  = tr(D_t Σ_t D_tᵀ) + 2 tr(D_t G_tᵀ)          exact on the registered moments
    upper_t = pred_t + ‖D_t‖₂²·(tr Σ_t − Σλ) + |cross|    valid even after the sketch
    q       ← q + γ·(1{residual > q} − α)                 ACI on measured − predicted
    bound_t = pred_t + q                                   deployment-valid, finite-sample
    admit  ⇔ max_t bound_t / ε_t ≤ 1                       project → rank ladder → scale → skip
```

Every accepted update is written to `decisions.jsonl` with the per-task numbers that
justified it. The certificate is content-hashed and immutable; `with_conformal`,
`with_drift` and `invalidate` return a *new* id, so an audit log can tell exactly what
evidence justified what. See [`docs/CERTIFICATE.md`](docs/CERTIFICATE.md).

---

## Evidence (measured in this repository)

Reproduce each row with the command in the last column.

| claim | number | command |
|---|---|---|
| Forgetting identity is exact on registered moments | mean abs error **0.0038**, max **0.0106** loss units; rank/sketch bounds valid as upper bounds | `fable validate-theory` |
| Certificate audit works per run | PASS/WARN verdicts on measured vs predicted forgetting, coverage recorded | `fable audit --run-dir <run>` |
| Gate latency at `d=4096`, 5 tasks, `k=64`, CPU | p50 **52.3 ms**, p95 56.0, p99 57.8 | `fable latency-bench --dim 4096 --n-tasks 5` |
| Gate off the control path | deferred: **0/40** misses, p99 tick 3.1 ms · synchronous: **39/40** misses, p99 38.0 ms | same |
| Certificate memory per task at `d=4096` | **4.0 MiB** vs 128 MiB dense covariance (**32×** smaller) | same |
| Control loop throughput (fake deps) | ~19,900 ticks/s compute; 502 ticks/s real-clock at 500 Hz servo, 0 misses | `pytest tests/test_runtime_loop.py -q` |
| OpenArm FK/IK | 100/100 FK→IK round trips from ±0.15 rad, mean 4.4 iters; analytic Jacobian vs finite differences **1.9e-10** | `pytest tests/test_robot_kinematics.py -q` |
| Closed-loop deployment on the digital twin | task 0 learned to **1.00**, still **0.50** after learning task 1 → measured forgetting **0.00**; gate accepted 50% of task-1 updates (certificate binding), task 1 audit WARN | `fable deploy --config configs/deploy/mock.yaml --tasks 2 ...` |
| Semantic-conflict harness + statistics | 35 s quick run, 2 stream + 3 heldout tasks, 6 episodes/task: sequential LoRA ACC **0.250 [0.083, 0.417]** vs FABLE **0.083 [0.000, 0.250]**, paired Δ −0.167 (95% CI [−0.417, 0.000], Holm p = 0.236) → verdict **`no_evidence_gate_pays`**; ~78 episodes/method would be needed to resolve it | `python -m fable.bench.runner --quick --methods fixed_lora_16,fable --episodes 6 ...` (see [`examples/bench_semantic_conflict/REPORT.md`](examples/bench_semantic_conflict/REPORT.md)) |
| Test suite | **492 passed** (~20 s, CPU, no network) | `pytest tests/ -q` |

Two rows deserve their full context rather than a number:

* **The deployment row is not dressed up.** The proxy learns task 0 (1.00); the
  certificate then blocks half of task 1's updates to protect task 0, which is still at
  0.50 after the stream — measured forgetting 0.00, task 1 not learned, task 1's audit
  WARN. That is the stability/plasticity trade-off with `budget_frac = 1.0` on a
  two-episode demo; `budget_frac` is the knob. Full artifacts:
  [`examples/deploy_mock_2task/`](examples/deploy_mock_2task/).
* **The semantic row is evidence against the gate, and it is printed as such.** With a
  tiny backbone and appearance-only conflicts, sequential LoRA already forgets nothing
  (F = 0.000), so the gate buys no stability and spends plasticity. The harness says
  `no_evidence_gate_pays` and reports the ~78 episodes/method needed to settle it. This
  is the "simple LoRA may be enough" objection, measured on our own benchmark instead
  of argued about. Artifacts:
  [`examples/bench_semantic_conflict/`](examples/bench_semantic_conflict/).

### What is **not** measured here

* No 3B VLA on a physical arm — no OpenVLA/SmolVLA/π0 checkpoint was run; the HF,
  OpenVLA and LeRobot adapters are tested against injected backbones and fake policies.
* No hardware numbers of any kind. `fable robot-check` is the acceptance test *you* run.
* No CUDA latency, no real-time kernel, no certified safety rating.

## Architecture

```mermaid
flowchart LR
    subgraph ctrl["control path · hard deadline"]
        R[robot.read] --> O[Observation] --> S[cached ActionChunk] --> I[interpolate]
        I --> A[action space → RobotCommand] --> V[SafetySupervisor] --> C[robot.send]
    end
    subgraph adapt["adaptation path · background"]
        B[(labelled buffer h,y)] --> T[AdapterTrainer proposal] --> G{AdmissionGate}
        G -->|accept / throttle| K[commit + publish AdapterVersion]
        G -->|skip| X[no-op]
        K --> L[(AdapterBank)]
        K --> D[drift monitor] --> Q[conformal ACI] --> G
    end
    P[VLA policy.act] --> S
    O -.->|capture_features| B
    L -.->|atomic swap at chunk boundary| S
```

Full module map, failure-mode table and memory model: [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md).

## Repository layout

```
fable/
├── theory/         the identity, rank/angle bounds, accumulation bound
├── certify/        sketch · predictor · drift · conformal · certificate · audit
├── deploy/         api · config · engine · policy/{toy,sim,hf,openvla,lerobot}
│   ├── adapt/      moments · buffer · gate · worker · mode (gate necessity)
│   ├── runtime/    loop · swap · clock · latency · budget
│   └── ops/        telemetry · artifacts · prometheus
├── robot/          kinematics · safety · mock twin · openarm · ros2_types
├── bench/          protocol · semantic families · runner · external contract
├── models/ data/ continual/ analysis/    research core (v0.1, still used by bench)
configs/            quickstart · edge_8gb · deploy/{mock,openarm_v2} · robots/openarm_v{1,2}
docs/               architecture · certificate · openarm · safety · latency · evaluation ·
                    theory · experiments · mode-selection · operations · limitations
benchmarks/         semantic_conflict.yaml · openarm_suite.yaml · README
scripts/            openarm_smoke.py · quickstart · benchmark
tests/              492 tests, CPU-only, no network
```

## Documentation

| document | contents |
|---|---|
| [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) | the two execution paths, module map, one adaptation cycle, memory model, failure modes |
| [`docs/CERTIFICATE.md`](docs/CERTIFICATE.md) | the three parts of the certificate, JSON shape, integrity, what it does and does not claim |
| [`docs/OPENARM.md`](docs/OPENARM.md) | hardware/software setup, config mapping, cameras, staged bring-up, troubleshooting |
| [`docs/SAFETY.md`](docs/SAFETY.md) | safety case, envelope, fail-closed state machine, e-stop, staged rollout, incident response |
| [`docs/LATENCY.md`](docs/LATENCY.md) | gate cost at production geometry, synchronous-vs-deferred experiment, memory per task |
| [`docs/EVALUATION.md`](docs/EVALUATION.md) | semantic-conflict families, statistical protocol, how to read a benchmark report |
| [`docs/MODE-SELECTION.md`](docs/MODE-SELECTION.md) | the gate-necessity test and the `auto` deployment mode |
| [`docs/OPERATIONS.md`](docs/OPERATIONS.md) | telemetry, runbook, rollback, run-directory reference |
| [`docs/THEORY.md`](docs/THEORY.md) | derivations, the certificate, the sketch gap, what is not proven |
| [`docs/EXPERIMENTS.md`](docs/EXPERIMENTS.md) | research-core protocol and all tables (v0.1 + v0.2) |
| [`docs/LIMITATIONS.md`](docs/LIMITATIONS.md) | every known gap, ordered by how much it should worry you |

## Limitations (short version)

* The deployment demo runs a **proxy** policy; absolute success on the twin is not a
  claim about a 3B VLA. The certificate, gate, runtime, safety and audit paths are the
  product, and they are exercised end to end.
* The conformal guarantee is **long-run coverage**, not per-update validity, and it
  assumes residuals stay (approximately) exchangeable; ACI degrades gracefully, it does
  not become a theorem under adversarial drift.
* Python is **soft** real-time. Watchdog + fail-closed clamps make it safe-ish, not
  certified. No safety rating is claimed.
* The gate at `d=4096` costs tens of ms on CPU; it is off the control path, and the
  latency governor degrades the ladder when it must.
* Adapting more than one layer is rejected, not approximated: the certificate is
  defined for the final action-head linear map.

## Roadmap

1. Run the certificate audit on a real 3B VLA head (SmolVLA / OpenVLA-OFT) and publish
   the drift-error law (`fable audit --policy hf …`).
2. Measure gate latency on the deployment GPU and add a batched kernel.
3. Add CALRE/DMPEL/SkillsCrafter runs through `fable/bench/external.py` on a common
   LIBERO/OpenArm benchmark.
4. Compiled servo path (C++/Rust) for hard real-time.
5. Long-horizon drift study on a single physical cell over multiple days.

## Citation

If you use this software, cite it as in [`CITATION.cff`](CITATION.cff). The theory is
the linear-regression forgetting identity of Evron et al. instantiated at the action
head; the deployment additions (drift-aware certificate, conformal correction,
off-control-path gating) are documented in this repository.

## License

MIT — see [LICENSE](LICENSE).
