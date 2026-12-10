# Changelog

## v0.2.0 — deployment stack

The research prototype becomes a system that can be wired to a real arm, with the five
known weaknesses of v0.1 addressed explicitly.

### Added

* **Certificates** (`fable/certify/`): bounded-gap spectral sketches (exact trace
  retained), drift monitor, adaptive conformal correction (ACI), immutable
  content-hashed `Certificate`, per-run audits. 72 tests.
* **Deployment runtime** (`fable/deploy/`): `DeployConfig`, `DeploymentEngine`, typed
  `RobotBackend`/`VLAPolicy` contracts, adapter bank with atomic versioned hot-swap,
  control loop with interpolation/watchdog/state machine, latency accounting and a
  latency governor. Policy adapters for the proxy MiniVLA, HuggingFace, OpenVLA and
  LeRobot (SmolVLA/pi0), with a dense-delta action-head adapter and a proposal/commit
  trainer.
* **Adaptation worker** (`fable/deploy/adapt/`): streaming moments, labelled ring
  buffer, projection → rank-ladder → step-scale gate, background worker, and a
  gate-necessity decision procedure (`mode.py`).
* **Robots** (`fable/robot/`): OpenArm v1.0/v2.0 kinematics (FK/geometric Jacobian/DLS
  IK), safety supervisor with fail-closed clamps and e-stop latch, NumPy digital twin,
  OpenArm backend over ROS 2 with an in-memory double for tests, `scripts/openarm_smoke.py`.
  113 tests.
* **Semantic-conflict benchmark** (`fable/bench/`): appearance/goal/sequence/distractor/
  heldout families, Wilson + paired-bootstrap + Holm statistics, power analysis, honest
  external-method contract, `benchmarks/` protocol files. 40 tests.
* **CLI**: `deploy`, `preflight`, `doctor`, `robot-check`, `latency-bench`, `audit`,
  `calibrate`, `decide-gate`.
* **Docs**: architecture, certificate, OpenArm guide, safety, latency, evaluation, mode
  selection, operations, limitations; CI workflow and issue/PR templates.

### Changed

* `README.md` rewritten around the deployment system and the evidence table.
* `Makefile` gains deployment targets; `pyproject.toml` gains optional `hf`/`lerobot`
  extras and ruff/coverage configuration.
* The v0.1 research core is unchanged in behaviour; it is the simulator backend for the
  digital twin and the benchmark harness.

### Fixed (v0.1 issues surfaced by the deployment work)

* Task currently being learned is no longer gated by its own fresh certificate.
* Conformal coverage violations only count once the quantile is calibrated; drift
  invalidation requires repeated alarms (a new task legitimately shifts features).
* Checkpoint serialisation, NaN-safe telemetry JSON, action-layout mapping between the
  demonstration source and the policy.

## v0.1.0 — research prototype

Five procedural manipulation tasks, MiniVLA proxy, exact forgetting identity, per-step
gated optimiser, baselines and ablations, theory validation, report generation.
