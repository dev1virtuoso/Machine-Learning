# Roadmap and limitations

This page separates what is done, what is deliberately out of scope, and what
would be the next honest steps. The rule is the same as everywhere else in this
repository: no roadmap item is a claim, and no claim is made about something
that has not been measured.

## Done

- Analytic rank-`r` LoRA translation with reduced-rank regression, verified
  item by item (attention ≡ gradient step, ridge ≡ solve, RRR ≡ constrained
  optimum, factorisation ≡ delta).
- Planar 2-link reference system with a frozen CNN encoder (original release,
  unchanged).
- OpenArm v1/v2, left/right parameter tables extracted from the upstream MJCF
  with SHA-256 provenance.
- Self-contained MJCF generation, NumPy FK/Jacobian/IK and RNEA dynamics,
  all cross-checked against MuJoCo.
- PD + gravity-compensated tracking, vendor position-actuator parity scene,
  minimum-jerk reference trajectories, paired oracle-path evaluation.
- Phase-1 experiment suite: main comparison, demonstration scaling, rank sweep,
  equivalence audit, gravity ablation, parity, v1-vs-v2, edge profile.
- NumPy-only deployment layer: checkpoints with digest/joint-order guards, a
  safety supervisor, a fixed-rate runtime, mock/MuJoCo/ROS 2 backends,
  commissioning and preflight tools, logging and replay.
- Phase-2 VLA surrogate with LoRA on all linear layers and a closed-form
  initialiser compared against zero/Gaussian initialisation.
- CI (lint, tests, smoke, docs link check), Docker image, systemd example.

## Deliberately out of scope (with reasons)

| item | why not |
|---|---|
| grasping / contact-rich manipulation | the gripper is welded; contact dynamics and grasp planning are a different project |
| mesh-accurate collision | the generated MJCF uses primitive proxies; use the upstream scene for visual fidelity, but contact is not modelled |
| payload identification | `deploy calibrate` measures a gravity residual; a full inertial-parameter identification is future work |
| multi-arm coordination | the runtime drives one arm; the bimanual bringup exists but is not synchronised here |
| perception in the loop for the arm experiments | state-mode features isolate the adaptation primitive; the planar system keeps its frozen-CNN experiment |
| a real 7B VLA run | GPU memory (≈7 GB at 4-bit, ≈16.8 GB bf16 per OpenVLA) and reproducibility constraints; the surrogate tests the mechanism |
| safety certification | this is a supervision layer; certification needs a process this repository cannot provide |
| CAN-level driver | ros2_control owns the motors; a direct CAN backend would duplicate vendor firmware |

## Next steps, in order of value

1. **Commission on a physical arm.** Run `deploy doctor`, `deploy calibrate`,
   and a hold-pose `deploy run`; publish the calibration numbers and the
   gravity residual. This is the single biggest gap between "runs in
   simulation" and "runs on a robot", and it is an operator step, not a code
   change.
2. **Torque-mode identification on hardware.** Fit armature/damping/friction
   from a torque-step experiment and compare with the MJCF values; the model
   already exposes these terms separately.
3. **Perception-conditioned arm policies.** Replace the state features with a
   frozen encoder (the planar system already has one) and measure how much of
   the tracking error is perception-limited. This is where the phase-1
   methodology meets a real camera.
4. **Larger VLA initialisation study.** Re-run the phase-2 protocol on a GPU
   with the generic LoRA injector on a real model (OpenVLA or π0), multiple
   seeds, and a proper step budget. The code path is designed for it; the
   compute is not available here.
5. **Adapter composition.** Sequential task switching currently swaps adapters
   (one active at a time). Composing a small bank analytically (e.g. orthogonal
   projection of deltas) is an interesting, testable extension of the RRR
   primitive.
6. **Payload-aware gravity compensation.** Extend the calibration from a
   residual check to an online estimate using the measured effort at a few
   poses.

## How to contribute

See `CONTRIBUTING.md`. The fastest useful contributions are: hardware
commissioning reports (with logs), additional backends with an injected
transport test, and reproductions of the experiments on different hosts.
