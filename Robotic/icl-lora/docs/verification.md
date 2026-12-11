# Verification status

This repository makes claims. This page lists them, states how each one is
verified, and marks what has *not* been verified. If a claim is not on this
list, it is not a claim.

Legend: **CI** = executed by the test suite, **EXP** = executed by an experiment
script with artefacts, **SIM** = executed in MuJoCo, **HW** = requires physical
hardware (documented procedure, not executed here), **–** = not verified.

---

## 1. Mathematical claims

| # | claim | evidence | status |
|---|---|---|---|
| M1 | unnormalised linear attention equals one full-batch gradient step | `tests/test_linear_attention.py` (max error 1.8e-14) | CI |
| M2 | ridge readout equals the explicit linear solve | `tests/test_linear_attention.py`, `icl-lora verify` | CI |
| M3 | reduced-rank regression is the exact rank-`r` optimum for `λ=0` | `tests/test_lora.py`, `tests/test_openarm_adapt.py` (normal equations, rank recovery) | CI |
| M4 | analytic `Δ_r` and Adam LoRA reach the same predictions at the same rank | `tests/test_openarm_adapt.py` (prediction MSE gap < 1e-8), `results/openarm/equivalence.csv` | CI, EXP |
| M5 | balanced LoRA factorisation reconstructs the delta | `tests/test_lora.py` | CI |
| M6 | rank-1 is insufficient for a rank-2 task residual | `tests/test_translation.py`, `icl-lora verify` | CI |
| M7 | the 7-DOF task family is exactly linear in its features | `tests/test_openarm_tasks.py` (`head @ features == oracle`, 1e-12) | CI |

## 2. Robot-model claims

| # | claim | evidence | status |
|---|---|---|---|
| R1 | the parameter table matches the upstream OpenArm description | SHA-256 of every source file recorded in `openarm_params.json`; extraction tool `tools/extract_openarm_params.py` | CI (data integrity), provenance auditable |
| R2 | forward kinematics match the simulator | `tests/test_openarm_dynamics.py` (1e-16 m vs `mj` body frames) | CI, SIM |
| R3 | geometric Jacobian is correct | finite-difference test (1e-7) | CI |
| R4 | inverse kinematics reaches reachable poses | round-trip test (< 1e-4 m) | CI |
| R5 | host inverse dynamics equals the simulator | `mj_rne` comparison (1e-13 N m); mass matrix vs `mj_fullM` (1e-9) | CI, SIM |
| R6 | energy identities hold | gravity power equals `τ_g·q̇` (1e-6) | CI |
| R7 | joint limits, velocity limits, and torque limits match the vendor data | `tests/test_openarm_spec.py` | CI |
| R8 | the v1 and v2 arms are distinct and both load | `tests/test_openarm_spec.py` | CI |

## 3. Control and simulation claims

| # | claim | evidence | status |
|---|---|---|---|
| C1 | the PD + gravity controller tracks the oracle task law | `tests/test_openarm_env.py` (oracle ADE < 0.01 rad / 2 mm) | CI, SIM |
| C2 | gravity compensation removes static droop | `tests/test_openarm_env.py`, `results/openarm/gravity_droop.csv` | CI, SIM, EXP |
| C3 | closed-loop behaviour is deterministic | repeated rollouts agree to 1e-12 | CI |
| C4 | the vendor position-loop scene tracks the same way | `results/openarm/parity.csv`, `tests/test_openarm_env.py` | SIM, EXP |
| C5 | the runtime tracks a policy end to end | `results/deploy/mujoco/` run, `tests/test_runtime.py` | SIM, CI |
| C6 | analytic adaptation improves behaviour over the prior | `results/openarm/main.csv` | EXP |

## 4. Safety and deployment claims

| # | claim | evidence | status |
|---|---|---|---|
| S1 | commands are clamped to joint/velocity/torque limits | `tests/test_safety.py` | CI |
| S2 | a command jump cannot pass the supervisor | `tests/test_safety.py` | CI |
| S3 | a stale state triggers a watchdog hold and an abort | `tests/test_safety.py`, `tests/test_runtime.py` | CI |
| S4 | over-current latches an e-stop and stops the loop | `tests/test_safety.py`, mock fault injection | CI |
| S5 | an e-stop cannot be cleared without explicit acknowledgement | `tests/test_safety.py` | CI |
| S6 | SIGINT writes a hold command and finalizes the log | `tests/test_runtime.py` (simulated signal) | CI |
| S7 | logs round-trip and replay reproduces the live metrics | `tests/test_runtime.py`, `tests/test_checkpoint.py` | CI |
| S8 | a checkpoint for the wrong arm/action count is rejected | `tests/test_checkpoint.py`, `deploy doctor` | CI |
| S9 | a corrupted checkpoint is rejected by the digest | `tests/test_checkpoint.py` | CI |
| S10 | ROS 2 command encoding and state decoding are correct | `tests/test_ros2_backend.py` (fake transport) | CI |
| S11 | preflight catches misconfiguration | `tests/test_calibrate.py`, `deploy doctor --dry-run` | CI |
| S12 | calibration procedures run, score, and abort safely | `tests/test_calibrate.py`, `results/deploy/calibration/` | CI, SIM |
| S13 | the documented systemd/ros2 procedure works on the real arm | — | **HW** |

## 5. Phase-2 claims

| # | claim | evidence | status |
|---|---|---|---|
| V1 | the surrogate VLA pretrains and produces multimodal-ish continuous actions | `tests/test_vla_model.py`, `results/vla/pretrain.json` | CI, EXP |
| V2 | LoRA can be injected into every linear layer and merged exactly | `tests/test_vla_lora.py` | CI |
| V3 | the closed-form initialiser equals the RRR closed form | `tests/test_vla_analytic_init.py` | CI |
| V4 | analytic initialisation changes fine-tuning outcomes relative to zero/Gaussian | `results/vla/adapt.csv`, `docs/vla.md` | EXP |
| V5 | the same initialiser helps a real 7B VLA (OpenVLA/π0) | — | **not tested**; the code provides a generic injector and a documented procedure |

## 6. What was actually executed for this release

Commands run on the reference workstation (CPU, macOS, Python 3.13, NumPy
2.5, PyTorch 2.15, MuJoCo 4.1):

```bash
pytest -q                                        # full suite
icl-lora verify                                  # planar identities
icl-lora sim verify                              # OpenArm model/dynamics/control
python experiments/run_phase1_openarm.py         # results/openarm/
python experiments/run_phase2_vla.py             # results/vla/
icl-lora deploy doctor --config configs/runtime_mock.yaml
icl-lora deploy run    --config configs/runtime_mock.yaml
icl-lora deploy run    --config configs/runtime_mujoco.yaml
icl-lora deploy calibrate --config configs/runtime_mujoco.yaml
```

The exact numbers are in `docs/results.md`; the raw artefacts are under
`results/`.

## 7. Software verification notes

- **No hardware is in CI.** The ROS 2 path is covered by an injected fake
  transport, which exercises encoding/decoding, joint mapping, staleness, and
  the command rate, but not the vendor driver or the CAN bus.
- **No pixel-level perception in phase 1.** The OpenArm experiments use the task
  features directly (state mode). The planar reference system keeps a frozen CNN
  experiment, unchanged.
- **The VLA is a surrogate.** ≈0.6 M parameters, 2D scenes, CPU. It is a test of
  the mechanism under a reproducible budget, not a reproduction of a 7B VLA
  result.
- **Wall-clock numbers are single-machine measurements.** They are indicative,
  not a benchmark.
- **Simulation fidelity.** The generated MJCF has exact inertial parameters but
  primitive collision geometry; contact-rich behaviour is out of scope (see
  `docs/architecture.md` §6).
