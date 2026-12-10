# Contributing

FABLE is a research artefact **and** a deployment stack. Contributions are judged on
both: a change that improves a number but weakens the audit trail will be rejected, and
so will a change that adds engineering without a test.

## The one rule

**Every claim must be reproducible by a command in the repository, and every document
must say what its numbers do not show.**

Practically:

* If you report a metric, paste the command (and the run directory, for deployments).
* If you add a doc claim, add the "what this does not show" sentence next to it.
* If a number is from a proxy (MiniVLA, simulated twin, fake ROS 2), say so in the same
  paragraph. This repo has a `docs/LIMITATIONS.md` for a reason.

## Setting up

```bash
python -m pip install -e ".[dev]"
python -m pytest tests/ -q          # 492 tests, ~20 s, CPU, no network
ruff check fable tests scripts
```

Optional extras: `.[hf]` for HuggingFace backbones, `.[lerobot]` for LeRobot policies.
ROS 2 is not a pip extra; see `docs/OPENARM.md`.

## Where things go

| you are adding | put it in | test it in |
|---|---|---|
| a VLA backend | `fable/deploy/policy/<name>.py` + register in `registry.py` | `tests/test_policy_<name>.py` with an injected backbone |
| a robot backend | `fable/robot/<name>.py` + register in `base.py` | `tests/test_robot_<name>.py` with a fake transport |
| a benchmark method | internal: `fable/baselines/registry.py`; external: manifest in `fable/bench/external.py` | `tests/test_bench_external.py` |
| a certificate component | `fable/certify/*.py` | adversarial tests: bounds must stay valid, integrity must detect tampering |
| a doc | `docs/*.md` + link it from `README.md` | n/a |

## Non-negotiables

1. **No dependency on the control path.** `fable/deploy/api.py` and
   `fable/deploy/config.py` stay numpy-only. Torch is imported lazily inside modules
   that need it. Nothing in the servo tick may block, allocate unboundedly, or log
   synchronously.
2. **Fail closed.** Any new failure mode in the robot path must default to hold/stop,
   not to "continue with the last decision". Document the failure in `docs/SAFETY.md`.
3. **Certificate arithmetic is float64.** Sketches may be stored in lower precision, but
   the bound must remain valid; if you quantise something, charge the error and report
   the gap.
4. **Determinism.** Seed everything (`np.random.default_rng(seed)`). Tests must not
   depend on wall-clock timing (inject `FakeClock`).
5. **No invented numbers.** External baselines are manifests with
   `status: external-not-run`; nothing in the repo may import a score it did not compute.
6. **Backwards compatibility of the certificate JSON.** Bump the certificate `version`
   and keep `from_dict` able to read the previous one, or write a migration.

## Pull requests

* One logical change per PR; explain which claim it affects.
* Include `pytest` output and, for deployment changes, the run directory name.
* If you touched the control path or safety, say what you tested adversarially.
* If you touched a published number, update the doc *and* the report that contains it.

## Reporting problems

Bugs: issue template. Safety problems: title the issue `SAFETY:` and attach the run
directory and config fingerprint (see `docs/SAFETY.md` §9). Security: see `SECURITY.md`.

## Code of conduct

Be precise, be kind, and assume the other person has read the limitations section.
