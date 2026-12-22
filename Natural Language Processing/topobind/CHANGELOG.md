# Changelog

All notable changes to TopoBind are documented here.
The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and
the project adheres to [Semantic Versioning](https://semver.org/).

## [1.0.0] — 2026-12-11

### Added

- **Finite-group algebra** (`topobind.groups`): Cayley-table groups, `S_n`, `A_n`,
  `Z_n`, `D_n`, `Q8`, direct products, conjugacy classes, centralisers, subgroup
  construction, and a full associativity audit.
- **Character theory** (`topobind.groups.characters`): Burnside–Dixon character
  tables with orthogonality verification for all supported groups.
- **Quantum double** (`topobind.groups.quantum_double`): D(G) anyon spectrum,
  quantum dimensions, flux fusion and the set-theoretic braid action.
- **Braid-group actions** (`topobind.groups.braid`): exact `(a, b) -> (b, b^-1ab)`
  action, braid-relation checker, inverse words, permutation part.
- **Braided Gauge Register VM** (`topobind.vm`): JSON instruction set, exact
  interpreter, conservation ledger, tamper-evident certificates, reversibility
  proofs, reference compilers and definedness analysis.
- **Task families** (`topobind.tasks`): variable binding with aliasing,
  overwrites and distractors; braid-invariant `protected` tasks; token /
  statement / continuous-embedding noise channels.
- **Qwen semantic compiler** (`topobind.llm`): Ollama, Hugging Face and
  OpenAI-compatible backends, a deterministic offline rule backend, a JSON
  statement DSL, a repair loop and certificate-checked verification.
- **HTTP API** (`topobind.server`): `/health`, `/v1/groups`, `/v1/execute`,
  `/v1/verify`, `/v1/compile`, `/v1/reason`.
- **CLI** (`topobind`): `groups`, `braid`, `demo`, `compile`, `ask`, `verify`,
  `bench`, `serve`, `selfcheck`.
- **Neural baselines** (`topobind.models`): causal Transformer (learned/RoPE
  positions) and LSTM/GRU, masked teacher-forced training, greedy evaluation.
- **Benchmark harness** (`topobind.bench`): length-extrapolation and noise
  sweep, bootstrap confidence intervals, protection / readout-radius /
  verification-value experiments, plot generation.
- **Deployment**: Dockerfile (non-root, healthcheck), docker-compose with an
  optional Ollama profile, GitHub Actions CI (Linux + macOS, Python 3.10–3.13),
  wheel build verification.
- Documentation: README, `docs/ARCHITECTURE.md`, `docs/MATH.md`,
  `docs/BENCHMARKS.md`, `docs/API.md`, `docs/DEPLOYMENT.md`.
