# Changelog

All notable changes to this project are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

Nothing yet.

## [1.0.0] - 2026-12-11

First public release.

### Added

- **Meaning spaces as cellular sheaves.** `CellularSheaf` with block-sparse
  coboundary, weighted sheaf Laplacian, Hodge decomposition, energy
  attribution and a numpy-only spectral core (`compute_spectrum`,
  `spectral_bisection`); exact spectrum for `C^0 <= 512` and Lanczos beyond.
- **Fisher–Rao information geometry.** `SparseDistribution` with exact
  geodesic distance, Hellinger embedding, KL / Jensen–Shannon / total-variation
  divergences; Gaussians and categorical Fisher information matrices.
- **Four analysis layers** combined into one calibrated score:
  `linear_question`, `linear_answer`, `statistical`, and `claim`, with per-layer
  weights and inactive-layer renormalisation.
- **Executable axioms.** `check_axioms` verifies A1–A7 on the actual sheaf that
  produced a score; `sheafscope axioms` prints the report and exits non-zero on
  a hard failure.
- **Failure localisation.** Per-edge energy shares, per-node Hodge
  obstruction, failure clusters, spectral bipartition, and character spans for
  each localised failure.
- **Conformal and isotonic calibration** (`Calibration.conformal`,
  `Calibration.isotonic`) with JSON artefacts, model/corpus metadata,
  fingerprints, compatibility checking, and finite-sample-valid p-values.
- **Coherence-guided repair** (`CoherenceRepairer.repair` and
  `CoherenceRepairer.best_of`) with bounded `targeted` / `regenerate` /
  `best_of` strategies and strict accept-only-on-improvement semantics.
- **Backends.** Local Hugging Face causal LMs (`hf`) with hidden states, next
  token distributions, embeddings and tokenisation; OpenAI-compatible HTTP
  endpoints (`openai`) with generation, `logprobs` distributions and
  embeddings; a deterministic, model-free `synthetic` backend for CI and dry
  runs; capability-aware graceful degradation when hidden states are
  unavailable.
- **CLI** (`sheafscope`): `doctor`, `detect`, `calibrate`, `repair`, `serve`,
  `axioms`, `bench`, `version`, with JSON output on every command.
- **HTTP guard server** (FastAPI, optional `server` extra): `/healthz`,
  `/readyz`, `/metrics` (Prometheus text), `/v1/coherence`, `/v1/repair`,
  `/v1/models`, and an OpenAI-compatible `/v1/chat/completions` proxy with
  `off` / `monitor` / `repair` / `block` guard modes, optional upstream
  forwarding, concurrency and request-timeout limits.
- **Runtime configuration** from dataclass defaults, JSON files and
  `SHEAFSCOPE_*` environment variables, with eager validation.
- **Benchmark harness** with bundled seed evaluation set, calibration corpus
  and track reporting (`benchmarks/run_eval.py`, `benchmarks/build_seed_eval.py`).
- **Deployment assets**: CPU `deploy/Dockerfile` (non-root, healthcheck),
  `deploy/docker-compose.yml`, `deploy/sheafscope.env.example`.
- **Runnable examples** for quickstart, batch detection, calibration-then-detect
  and the guard proxy client.
- Python 3.10–3.13 support; core is numpy-only, optional extras for `hf`,
  `server`, `dev` and `all`.

### Changed

- First public release: the Python API, the report schema (`schema_version`
  `"1.0"`), the calibration artefact format (`schema_version` `"1.0"`) and the
  `RuntimeConfig` / `SHEAFSCOPE_*` keys are frozen for the 1.x line.
- Calibration is a separate, versioned artefact rather than a field baked into
  the detector, so the same analysis can be deployed with or without a
  finite-sample-valid decision.
- Analysis layers are combined with configurable weights and inactive layers are
  renormalised out, instead of being collapsed into a single sheaf energy.

### Fixed

- Greedy decoding on the HF backend is deterministic and replicated when
  `n > 1`, matching the backend contract.
- HF model loading tolerates the `dtype=` → `torch_dtype=` keyword rename across
  transformers versions and verifies that the requested dtype took effect.

### Security

- The HTTP server ships without authentication by design; its documented
  deployment is loopback-only or behind an authenticating gateway (see
  `SECURITY.md`).
- Model weights are treated as untrusted input: `trust_remote_code=False` and
  `local_files_only=False` are explicit constructor choices on the HF backend.
- The server never executes shell commands or evaluates model output as code;
  upstream URLs are configuration, not request data.
