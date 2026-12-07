# Changelog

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
