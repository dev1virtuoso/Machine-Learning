# Architecture

This repository has two jobs, and they share one mathematical object.

1. **Adaptation.** Turn a handful of demonstrations `(H, A)` and a frozen linear
   action head `W0` into a rank-`r` LoRA update `Δ_r = B A` in closed form, with
   no iterative optimisation.
2. **Deployment.** Run the merged head `W0 + Δ_r` on a real 7-DOF OpenArm arm,
   including a MuJoCo model with verified rigid-body dynamics, a
   gravity-compensated PD controller, a safety-gated real-time runtime, and a
   ROS 2 backend for the actual hardware.

The second part is what makes the first part more than a notebook: the same
`Δ_r` that is proved correct against the closed form is what the robot executes,
and every step between `(H, A)` and a torque command is testable without
hardware.

The planar 2-link reference system from the original release is still present
and unchanged (`icl_lora.arm_sim`, `icl_lora.sandbox`, `icl_lora.benchmark`);
the OpenArm system is additive.

---

## 1. Layers

```
┌──────────────────────────────────────────────────────────────────────┐
│ experiments/            runnable studies, CSV/JSON/PNG artefacts     │
├──────────────────────────────────────────────────────────────────────┤
│ icl_lora.vla            phase-2 VLA surrogate + LoRA-init study      │
│ icl_lora.deploy         checkpoint, policy, runtime, calibrate, doctor│
│ icl_lora.hardware       mock | mujoco | ros2 backends + safety        │
│ icl_lora.openarm        spec, kinematics, dynamics, control, env, tasks│
│ icl_lora.translation    analytic ICL -> rank-r LoRA (the invariant)   │
└──────────────────────────────────────────────────────────────────────┘
```

Dependency rule: arrows point down only. `translation.py` knows nothing about
robots. `openarm/*` is NumPy-only. `hardware/*` and `deploy/*` are NumPy-only at
runtime (PyTorch appears only in the adaptation path and in the VLA study).
`icl_lora.cli` imports subsystems lazily so `icl-lora sim info` never loads
Torch.

| module | responsibility | heavy deps |
|---|---|---|
| `translation.py`, `lora.py` | ridge solve + RRR projection + LoRA factorisation | torch |
| `openarm/spec.py` | v1/v2, left/right arm parameter tables (from upstream MJCF) | numpy |
| `openarm/kinematics.py` | FK, geometric Jacobian, multi-start IK, min-jerk | numpy |
| `openarm/dynamics.py` | recursive Newton-Euler, gravity, mass matrix | numpy |
| `openarm/controller.py` | PD + gravity feed-forward, velocity→position integrator | numpy |
| `openarm/model.py` | self-contained MJCF generation, official-model loader | mujoco |
| `openarm/env.py` | torque / vendor-position scenes, closed-loop rollouts | mujoco |
| `openarm/tasks.py` | the linear task family (joint / Cartesian) | numpy |
| `openarm/demos.py` | demonstration collection + pooled ridge base prior | numpy |
| `openarm/adapt.py` | NumPy ↔ Torch bridge, RRR/GD adaptation, checkpoint bridge | torch |
| `openarm/evaluation.py` | paired oracle-path evaluation, gravity droop protocol | numpy |
| `hardware/types.py`, `base.py` | `RobotState`, `JointCommand`, `RobotBackend` | numpy |
| `hardware/safety.py` | limits, watchdog, jump guard, over-current trip, e-stop | numpy |
| `hardware/mock.py` | deterministic plant with fault injection (CI) | numpy |
| `hardware/mujoco_backend.py` | deployment dry runs on the real model | mujoco |
| `hardware/ros2_backend.py` | `JointState` in, `Float64MultiArray` out, injectable transport | rclpy (lazy) |
| `hardware/log.py` | `episode.npz` + `run.json` logging and replay metrics | numpy |
| `deploy/checkpoint.py` | digest-checked `.npz` adapter artefact, joint-order guard | numpy |
| `deploy/policy.py` | one frozen linear head, NumPy inference | numpy |
| `deploy/runtime.py` | fixed-rate loop, hold on fault, jitter/overrun statistics | numpy |
| `deploy/calibrate.py`, `doctor.py` | commissioning checks and preflight | numpy |
| `deploy/config.py` | strict YAML configuration | pyyaml |
| `vla/*` | 2D manipulation suite, MiniVLA (flow matching), LoRA-everywhere, closed-form init | torch |

---

## 2. The adaptation path

```
demonstrations (q, q_ref, qd_ref)                 frozen head W0
        │                                                │
        ▼                                                │
features  h = [1, e/s_e, qd_ref/s_v]                     │
actions   a = qd_cmd                                     │
        │                                                │
        └────────────► translator ◄──────────────────────┘
                          │
              S = HᵀH + λI,  G = RᵀH,  M = G S^{-1/2}
                          │
                   SVD_r(M) → Δ_r = M_r S^{-1/2}
                          │
                 A, B  with  B A = Δ_r
                          │
                 merge once: W_eff = W0 + Δ_r
                          │
                 one linear forward per control step
```

`Δ_r` is the exact minimiser of `min_{rank Δ ≤ r} ||A − H(W0+Δ)ᵀ||² + λ||Δ||²`.
The projection accounts for the demonstration covariance metric through
`S^{-1/2}`; truncating `Δ_full` directly (spectral) is a documented ablation and
is generally not optimal.

The deployment artefact is the pair `(W0, Δ)` plus a `FeatureConfig` and the
joint names. The robot concatenates them into `W_eff`; the adapter is never
merged destructively into a model file.

---

## 3. The OpenArm task family: why the regression is exact

A 7-DOF arm is not linear, so "the task is linear in the features" has to be
designed, not assumed. We define two families:

- **joint tasks** — features `[1, wrap(q_ref−q)/s_q, q̇_ref/s_q̇]`, oracle action
  `q̇_cmd = G x_p + F x_v + b` (a full 7×7 gain, not just a diagonal).
- **Cartesian tasks** — features `[1, (p_ref−p_ee)/s_p, ṗ_ref/s_ṗ]`, oracle
  action `v = G x_p + F x_v + b`, followed by a **frozen** damped resolved-rate
  layer `q̇_cmd = J⁺ v`. The head is still linear in R³; the non-planar
  kinematics live in the plant.

The reference-velocity block matters: with it, the oracle tracks the reference
almost exactly and a policy's tracking error reflects how well it matches the
gain law. Without it, every policy lags by `v/Ĝ` and the measurement is
dominated by the reference speed rather than by the adapted head.

Demonstrations are closed-loop oracle rollouts with two kinds of excitation:
a random initial offset (recovery transients identify the error-feedback gain)
and action noise (regularises the regression). Held-out tasks sit deliberately
outside the meta-training gain range — stronger coordination, anisotropy,
feed-forward mismatch, and constant offsets — so a pooled prior cannot
memorise them.

---

## 4. The control and deployment path

```
policy: q̇_cmd (7)
   │
   ▼
VelocityIntegrator  ── joint-limit margins, velocity cap, slew limit, anti-windup
   │
   ▼
q_des (7)
   │
   ├── TORQUE mode: JointPDController → τ = kp(q_des−q) + kd(q̇_des−q̇) + g(q)
   │                (g from the NumPy RNEA, validated against mj_rne)
   └── POSITION mode: q_des is written through ros2_control; the vendor closes
                      the same loop with the upstream position gains
   │
   ▼
SafetySupervisor ── limits, watchdog, jump guard, over-current trip, e-stop latch
   │
   ▼
RobotBackend ── mock (CI) | MuJoCo (dry run, vendor-position parity) | ROS 2 (arm)
   │
   ▼
EpisodeLogger ── episode.npz + run.json, replay metrics
```

Why the PD layer exists at all: the OpenArm MuJoCo effort scene is
torque-controlled, so a policy that outputs joint velocities must be tracked by
a client-side PD loop with gravity feed-forward. The same code computes the
position setpoint for ros2_control. Empirically, gravity compensation is the
difference between a policy evaluated against a drooping plant and one evaluated
against the behaviour the demonstration actually showed (see
`docs/results.md`).

### Sim-to-real parity

The MuJoCo *position* scene uses the vendor's own position-actuator gains
(`position_kp`/`position_kv`, 230/190/30 and 2.7/2.2/1.5, extracted from the
upstream MJCF), i.e. the same loop that `forward_position_controller` closes on
hardware. The runtime therefore exercises the exact command encoding and rate
that the robot will see; only the plant model changes.

### Safety is a layered property

Software cannot replace a physical emergency stop. The software layer's job is
to make the common failure modes boring: a stale state, a broken policy output,
a joint-limit excursion, or an over-current event produces a hold command and a
non-zero exit code, and nothing resumes driving without an explicit operator
acknowledgement. `docs/safety.md` lists the hazards, the mitigations, and what
the software layer does **not** cover.

---

## 5. Verification strategy

| claim | how it is verified | where |
|---|---|---|
| FK/IK/Jacobian are correct | FK vs MuJoCo body frames (1e-16 m), Jacobian vs finite differences, IK round trip | `tests/test_openarm_kinematics.py` |
| host dynamics == simulator dynamics | RNEA vs `mj_rne` (1e-13 N m), mass matrix vs `mj_fullM`, energy power identity | `tests/test_openarm_dynamics.py` |
| RRR is the constrained optimum | normal equations, rank recovery, analytic == Adam LoRA predictions | `tests/test_openarm_adapt.py`, `tests/test_translation.py` |
| closed loop tracks | oracle rollouts, gravity droop, determinism, position-mode parity | `tests/test_openarm_env.py` |
| safety layer behaves | limit clipping, watchdog, jump guard, over-current, e-stop latch | `tests/test_safety.py` |
| runtime works without hardware | mock end-to-end, log/replay, doctor, calibration | `tests/test_runtime.py`, `tests/test_calibrate.py` |
| ROS 2 path is correct | fake transport: command encoding, state decoding, joint order, staleness | `tests/test_ros2_backend.py` |
| deployment artefact is safe to move | digest, schema, joint-order compatibility | `tests/test_checkpoint.py` |
| phase-1 claims | `experiments/run_phase1_openarm.py` | `results/openarm/` |
| phase-2 claims | `experiments/run_phase2_vla.py` | `results/vla/` |

Anything that requires physical hardware is marked as such in
`docs/verification.md`; no document in this repository claims a hardware run
that did not happen.

---

## 6. Known limitations

- The generated MJCF uses primitive capsule/cylinder geometry as a visual and
  collision proxy. Inertial dynamics are exact (parameters from the upstream
  model); mesh-level collision and contact are not modelled. The official
  upstream scene can be loaded instead with `--official-model`.
- The gripper is welded shut: distal mass/inertia are preserved, but grasping is
  out of scope.
- The tracking experiments are contact-free. Contact-rich manipulation,
  payload variation, and perception in the loop are not evaluated.
- Deployment is verified on the mock and MuJoCo backends in CI; the ROS 2 path
  is unit-tested against a fake transport and documented for hardware. A real
  commissioning run remains an operator step (`deploy calibrate`).
- The VLA study is a CPU surrogate (≈0.5 M parameters), not OpenVLA/π0. It
  tests the *mechanism* (does a closed-form initialisation help?) under a
  reproducible budget, not a 7B-parameter deployment.
