# Changelog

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
