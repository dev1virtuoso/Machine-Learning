# 02 · Architecture and data flow

## 1. Layers

```mermaid
flowchart TB
    CLI["cli.py<br/>pdl-openarm ..."] --> CFG["config.py<br/>frozen dataclasses + YAML"]
    CLI --> SIM
    CLI --> DATA
    CLI --> PDL
    CLI --> EVAL

    subgraph SIM["sim/ — MuJoCo"]
        S1["scene.py<br/>MjSpec composes official cell + Galbot gripper + silicone pads + block + cameras + distractors"]
        S2["kinematics.py<br/>FK / Jacobian / DLS-IK (scratch MjData)"]
        S3["controller.py<br/>min-jerk trajectory / slerp / admittance"]
        S4["env.py<br/>GraspEnv: phase machine, grip-force servo, sensing, recording"]
        S1 --> S4
        S2 --> S4
        S3 --> S4
    end

    subgraph DATA["data/"]
        D1["schema.py<br/>npz layout, Manifest, EpisodeStore"]
        D2["collect.py<br/>Tier-1 sweep"]
        D3["pairs.py<br/>pairing (exact / rank)"]
        D4["dataset.py<br/>PairDataset / ProbeDataset"]
        D2 --> D1
        D1 --> D3 --> D4
    end

    subgraph PDL["pdl/"]
        P1["directions.py<br/>DimensionalDecomposition"]
        P2["loss.py<br/>DEL / L_reg"]
        P3["train.py<br/>5 variants"]
        P4["synthetic.py<br/>identifiability unit tests"]
        P1 --> P3
        P2 --> P3
    end

    subgraph EVAL["eval/"]
        E1["probe.py<br/>ridge, grouped CV, permutation, bootstrap"]
        E2["benchmark.py<br/>Algorithm 2"]
        E3["extrapolate.py<br/>Algorithm 3"]
        E4["runner.py<br/>per-checkpoint evaluation"]
        E5["report.py<br/>markdown + figures"]
        E1 --> E2 --> E4
        E1 --> E3 --> E4
        E4 --> E5
    end

    subgraph DEMO["demo/ — live MuJoCo demo"]
        M1["estimator.py<br/>encoder + head + calibrated probe"]
        M2["session.py<br/>step-callback loop: cadence, pacing, live score"]
        M3["trainer.py<br/>background training, per-epoch snapshots"]
        M4["viewer.py<br/>composited HUD / GL window / recorder"]
        M5["runner.py<br/>mode resolution and wiring"]
        M1 --> M2
        M3 -->|"ModelState"| M1
        M2 --> M4
        M5 --> M2
        M5 --> M3
    end

    SIM -->|"npz"| DATA
    DATA --> PDL
    PDL -->|"checkpoint.pt"| EVAL
    EVAL -->|"results.json"| EVAL
    EVAL -->|"checkpoint.pt"| DEMO
    PDL -->|"on_epoch snapshots"| DEMO
    SIM -->|"live pixels + contact force"| DEMO
    CLI -->|"demo"| DEMO
```

## 1b. The live demo layer

`demo/` reuses every other layer without changing it; it adds no new science, only a
deployment-shaped path from *pixels* to a *force reading* plus a presentation layer.

```
demo/estimator.py   checkpoint -> ForceEstimator
                    z = encoder(2 x 128^2 frames)
                    p = u^T z                     (PDL variants)
                    ln F = probe(p)               (1-D ridge, fitted once)
                    F = exp(ln F),  contact = sigmoid(head(z))

demo/session.py     drives GraspEnv via its step_callback:
                    500 Hz control -> render 128^2 at display cadence, score every
                    estimate against env.normal_force(), pace to wall clock

demo/trainer.py     runs pdl.train.train_variant in a daemon thread; each epoch it
                    emits CPU clones of encoder/head/directions (ModelState) that
                    the loop swaps in between inferences

demo/viewer.py      one composited PIL frame (scene + HUD) -> OpenGL window (or Tk),
                    and the same frame -> gif recorder

demo/runner.py      --mode auto|train|trained -> which of the above to wire
```

Two boundaries are deliberate:

* **nothing crosses threads except plain data** — `ModelState` holds CPU tensors, a
  numpy direction and a fitted probe; training keeps its autograd graph on its own
  device.
* **inference never sees the label** — the estimator's only inputs are camera frames
  (plus a measured force for the `force_inject` baseline, which is its definition).
  The simulator's contact force is read *after* the prediction, purely to score it.

## 2. Data flow of one experiment

```mermaid
sequenceDiagram
    participant C as collect.py
    participant E as GraspEnv
    participant M as MuJoCo
    participant S as EpisodeStore
    participant T as train.py
    participant V as runner.py

    loop template t ∈ 0..23
        loop force_sp ∈ {4 … 45} N
            C->>E: reset(object_offset, variation, half_width)
            C->>E: run_episode(force_sp)
            E->>M: 500 Hz: IK → PD torque → mj_step
            M-->>E: pad contact force / spring force / qpos / images
            E-->>C: Episode (log + frames + valid)
        end
        C->>S: save_template(tNNN.npz)
    end
    T->>S: PairDataset(train templates)
    T->>T: z, z' → DEL + L_task → update θ, u
    T-->>V: checkpoint.pt (encoder + u + head)
    V->>S: ProbeDataset(test templates)
    V->>V: Algorithm 2 + 3 → results.json
```

## 3. Interface contracts (module boundaries)

| Interface | Signature | Guarantee |
|---|---|---|
| Scene | `build_model(SceneConfig) -> MjModel` | Stable node names (`pdl_object` / `pdl_silicone_*` / `galbot_tcp`) |
| Environment | `GraspEnv.run_episode(force_sp) -> Episode` | `log` contains `force_n` (grip force, N), `compression` (m), `phase` |
| Data | `EpisodeStore.template(i) -> dict[str, ndarray]` | Keys match `data/schema.py`; `valid` is already marked |
| Encoder | `encoder(images) -> z (B, D)` | Images `(B, 3·n_frames, H, W)`, normalized to [−1, 1] |
| Directions | `DimensionalDecomposition.project(z) -> (u·z, z_⊥)` | `u` is a unit vector (`u.norm()==1`) |
| Evaluation | `dimensional_probing_benchmark(z, s, groups, u) -> dict` | All splits are grouped by episode (to prevent leakage) |

## 4. Key design decisions

1. **Scratch MjData**: all FK/IK is computed on `ArmKinematics.scratch` and never
   written into the live state (an early version polluted the simulation state with
   NaNs and huge forces this way).
2. **Computed-torque PD**: the cell's stock position servo (kp=200) sags >10 cm under
   45 N of contact and cannot do force control. We instead drive the joints with
   `qfrc_applied = qfrc_bias + kp·e − kd·q̇` (within the joint torque limits).
   The Galbot gripper and the lifter keep their stock position servos.
3. **Nominal TCP**: IK tracks the grasp point site `galbot_tcp` (between the two
   pads), so the arm is a pure position loop while the *gripper* hinge runs the
   force loop on the silicone springs — the arm never has to move to regulate force.
4. **Phase-based recording**: fixed frame counts are taken from each of the
   `approach / close / hold` phases, and pairs are aligned by phase and phase progress,
   eliminating temporal-alignment error.
5. **Template split**: training/validation/test templates never overlap (18 / 3 / 3).
   The probe is fit only on in-range forces of the test templates, then extrapolated
   out of range.
6. **Everything lands on disk**: `results.json` → `docs/RESULTS.md`; every number in
   the report traces back to an `eval` run.
