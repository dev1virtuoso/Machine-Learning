# Changelog

## 0.2.0 — 2026-12-09

OpenArm release: from a planar proof of concept to a deployable 7-DOF system.

### Added

- **OpenArm model** (`icl_lora.openarm`): v1 and v2 arms, left and right,
  extracted from the upstream `enactic/openarm_mujoco` description; a
  self-contained generated MJCF with primitive geometry; NumPy forward
  kinematics, geometric Jacobian, multi-start IK, and a recursive Newton-Euler
  dynamics model validated against MuJoCo's `mj_rne` to machine precision.
- **Gravity compensation and joint control**: PD torque controller with exact
  gravity feed-forward, soft-start authority ramp, velocity-to-position
  integrator with limit/acceleration clamping and anti-windup.
- **Simulation and benchmark**: MuJoCo environment with torque and
  vendor-parity position actuator scenes, minimum-jerk reference trajectories,
  demonstration collection with excitation noise, paired closed-loop
  evaluation, and the phase-1 experiment suite (main comparison, demonstration
  scaling, rank sweep, equivalence audit, gravity ablation, sim-to-deployment
  parity, v1-vs-v2, edge profile).
- **Deployment layer** (`icl_lora.deploy`, `icl_lora.hardware`): NumPy-only
  adapter checkpoints with digest and joint-order validation, a safety
  supervisor (limits, watchdog, jump guard, over-current trip, latched
  e-stop), a fixed-rate control runtime with graceful shutdown, mock/MuJoCo/
  ROS 2 backends, commissioning (`calibrate`) and preflight (`doctor`)
  procedures, and episode logging with replay.
- **Phase 2 VLA study** (`icl_lora.vla`): a CPU-runnable vision-language-action
  surrogate with a flow-matching action expert, LoRA over all linear layers,
  and a closed-form reduced-rank-regression initialiser, compared against
  zero and Gaussian initialisation under a fixed fine-tuning budget.
- **CLI**: `sim` (info, model, verify, demo, adapt, bench), `deploy` (run,
  doctor, calibrate, replay, info), `vla` (pretrain, adapt, bench, demo, eval).
- **Docs**: architecture, theory, OpenArm setup, deployment, safety,
  calibration, experiments, results, VLA study, verification status, roadmap.
- **Packaging**: NumPy-only core with `train`, `sim`, `viz`, `all` extras;
  PyTorch and MuJoCo are optional.

### Changed

- The package root no longer imports PyTorch at import time; the deployment
  runtime and the OpenArm model are NumPy-only.
- The planar reference experiments are unchanged and still available through
  the original CLI commands.

### Fixed

- Numerically stable inverse kinematics via deterministic multi-start damped
  least squares.
- Fast 3-D cross-product helper removing the NumPy `np.cross` overhead from the
  control loop (about 30x faster per control step).

## 0.1.0 — 2026-12-06

Initial reference release.

- Linear-attention ICL backbone with a small meta-training loop.
- Analytic ICL -> LoRA translator with reduced-rank regression, spectral
  truncation, one-step, preconditioned, and full-rank modes.
- LoRA factorisation, merge/unmerge, and adapter bank.
- Frozen CNN coordinate encoder over rendered 2-link arm scenes.
- Planar arm simulator with damped resolved-rate control, oracle demos,
  batched rollouts, and path-ADE tracking.
- Baselines: zero-shot, gradient-descent LoRA, long-context ICL, full ridge.
- End-to-end benchmark with CSV/JSON/PNG artifacts and a generated results
  summary.
- CLI: `verify`, `pretrain`, `demo`, `benchmark`, `profile`.
- Tests for the gradient-step identity, ridge equivalence, RRR optimality,
  rank recovery, LoRA merging, arm kinematics, and the end-to-end chain.
