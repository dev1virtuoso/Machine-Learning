# Changelog

## 0.2.0 — 2026-12-09

**Real-embodiment backend, deployment path, and the `rho` diagnostic.**

- **OpenArm v2 MuJoCo digital twin** (`lowrank_vla.sim.openarm`): official
  `enactic/openarm_mujoco` MJCF (real joint limits, CAD inertias, convex-hull
  collisions, official position/torque actuators and force limits), OpenArm Cell
  environment and cameras. One arm driven, the other held at home.
- **Task-space Jacobian from MuJoCo** (`mj_jacSite` at the grasp point) replaces
  the idealised analytic Jacobian for the target arm; the analytic `S6` arm
  remains the source embodiment.
- **`rho` diagnostic**: `rho = ||M(I-Q)||^2/||M||^2` measured on the twin and on
  the analytic arm with the same frozen trunk (`lvla diagnose`,
  `results/theory_compare.json`), with a `rho`-driven grid recommendation.
- **Analytic projection baseline** re-run on the OpenArm Jacobian
  (`lvla baseline`), with joint-limit, collision and actuator-saturation
  diagnostics reported next to success.
- **Vision path**: `model.use_target_pose=false` fixed (the proprioceptive head
  no longer double-counts the target pose), OpenArm Cell `camera_ceiling`
  observations, photometric domain randomisation, full-trunk ablation
  (`--scope full`) to separate visual-domain failure from action-interface
  failure.
- **Diagnostic-selected frontier** (3-4 cells) with Pareto output instead of a
  blind 9-cell grid; seeds per cell are configurable.
- **Deployment stack** (`lowrank_vla.deploy`): TorchScript bundle + manifest
  (joint order/limits, gripper mapping, camera crop, versions, git commit),
  safety limiter (limits/delta/velocity/workspace/temperature/tracking), mock
  and real OpenArm CAN backends, `lvla export`, `lvla deploy-selftest`,
  `lvla deploy --dry-run`, `lvla deploy`.
- **Rendering**: native MuJoCo OpenGL renderer with a NumPy projector fallback
  for headless machines; every run records `render_backend`.
- **Docs**: new `docs/OPENARM.md`, `docs/DEPLOYMENT.md`; rewritten
  `LIMITATIONS.md` (digital-twin scope), `EXPERIMENTS.md`, `REPRODUCE.md`,
  `METHOD.md`; new CI workflow, Makefile targets and configs.
- **Tests**: OpenArm kinematics/physics/rendering tests, vision-path dimension
  tests, safety/robot/bundle tests and a deployment self-test.

## 0.1.0 — 2026-12-06

Initial release.

- Theory: rank-budget lower bound, bottleneck decomposition, irreducible LoRA
  floor, data-weighted version, Rademacher generalisation bound
  (`docs/THEORY.md`, `lowrank_vla.theory`).
- Simulator: two serial arms with spherical wrists, NumPy renderer, task-space
  expert, feasible-goal sampling, truncated demonstrations.
- Models: reference VLA, `LowRankProjection`, head/block LoRA.
- Pipeline: pre-training, adaptation, `(r_p, r_l)` sweep, theory instantiation,
  figures and generated report.
- Tests: 26 tests covering kinematics, LoRA ranks, every theorem's numerical
  content, the simulator and an end-to-end smoke run.
