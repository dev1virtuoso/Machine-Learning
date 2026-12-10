# FABLE semantic-conflict benchmark (v0.2)

A semantic-conflict continual-VLA benchmark, a statistically rigorous evaluation
protocol, and a comparison harness that can host external methods — built on the
existing NumPy tabletop simulator.

The v0.1 prototype had two methodological problems:

1. its five tasks conflicted only in **appearance** (same look, different
   push/grasp), so a pixel-only policy could separate them; real continual-VLA
   failures are **semantic** (identical scene, different instructed goal);
2. its evaluation used **12 closed-loop episodes with no confidence intervals**,
   no power analysis, no baselines from the continual-VLA literature and no
   comparison against plain sequential LoRA.

This directory fixes both. It is a new subsystem: no existing file is modified.

---

## What is measured

| Quantity | Definition | CI |
| --- | --- | --- |
| **ACC** | mean closed-loop success on every stream task after the final task | episode bootstrap, stratified by task |
| **forgetting** | mean over tasks of `max_t acc(task, t) - acc(task, final)` | episode resampling, stages paired within task |
| **plasticity** | mean success on each task right after it was learned (diagonal of the accuracy matrix) | episode bootstrap |
| **composite** | `ACC × (1 - forgetting)` | inherits both |
| **heldout** | closed-loop success on compositional tasks never trained on (forward transfer) | episode bootstrap |
| **paired Δ** | method − reference, paired on the same tasks *and the same episode seeds* | paired bootstrap + Holm correction |
| **gate necessity** | does gated FABLE beat plain sequential LoRA by ≥ the pre-registered minimum effect, without losing on forgetting? | pre-registered criteria in `runner.gate_necessity_verdict` |

Every number in the report is printed with its episode count and its 95% CI. The
runner refuses to compare methods whose protocols differ (`protocol_signature`).

## The five conflict families

| family | conflict axis | tasks |
| --- | --- | --- |
| `appearance` | the v0.1 regime: colour/shape/size and grasp-vs-push co-vary; pixel-separable | 3 |
| `goal` | **pixel-identical scene and objects**; the instruction alone selects one of two visually identical receptacles | 2 |
| `sequence` | identical scene and final arrangement; the instruction alone fixes the order of two objects | 2 |
| `distractor` | salient task-irrelevant objects; the target and success criterion are unchanged | 3 |
| `heldout` | compositional combinations never trained on; evaluated after the stream only | 3 |

The `goal` family is verified by test: the two tasks render the *same initial
observation* (RMS difference 0) while their success predicates differ. The
renderer suppresses the stock target ring and draws both receptacles as fixed,
identical markers; `state.goal` still drives the physics and the success
predicate, so the ambiguity is exact rather than cosmetic. The `sequence` family
uses a thin two-object simulator subclass (`DualObjectTabletopSim`) that reuses
the stock single-object physics and expert for the active object; order is
enforced by construction and by the success predicate.

For the physical OpenArm cell, `openarm_suite.yaml` expresses the same axes as a
**protocol** (objects, receptacles, instructions, success in cm, 3 seeds, ≥50
episodes/task, safety notes). It is **not a claim of executed results**; nothing
in this repo has been run on the real arm.

## Quick start

```bash
# pipeline-validation run: tiny real config, well under 3 minutes on CPU
python3 -m fable.bench.runner --quick \
    --methods fixed_lora_16,fable \
    --episodes 6 \
    --out results/bench

# full protocol (documented; not run in CI): 24 episodes/task x 3 seeds
python3 -m fable.bench.runner --methods fixed_lora_16,fable \
    --episodes 24 --out results/bench

# tests (fast)
python3 -m pytest tests/test_bench_*.py -q
```

From Python:

```python
from fable.bench import BenchmarkRunner, EvalProtocol, build_suite

suite = build_suite()                                  # semantic_conflict
protocol = EvalProtocol.rigorous_preset(24)            # refuses <10 episodes/task
result = BenchmarkRunner().run(["fixed_lora_16", "fable"], suite, protocol)
print(result.gate_necessity["verdict"])
print(open(result.artifacts["report"]).read())
```

## Artifacts

For a run at `results/bench/<suite>/`:

```
suite.json            declarative suite summary (families, tasks, instructions)
protocol.json         the exact EvalProtocol card
comparisons.json      paired rows + gate-necessity verdict
summary.csv           one row per method, all CIs, n_episodes, heldout
benchmark.json        full BenchmarkResult.to_dict()
REPORT.md             the CI-first report (headline, families, per-task,
                      head-to-head, episode budget, calibration, not-run externals,
                      "what this does NOT show")
<method>/bench_summary.json   MethodSummary.to_dict()
<method>/episodes.json        per-task (stages x episodes) success matrix
<method>/seed<k>/...          the stock run_stream artifacts (results.json,
                              acc/mse matrices, adapter, config, trace)
<seed>/checkpoints/pretrained.pt   the shared frozen backbone
```

The backbone is pretrained **once per seed** and every method starts from the
identical checkpoint; methods are re-loaded from that checkpoint so the comparison
is not confounded by initialisation.

## Rules (enforced in code and in the report)

1. **No number without an episode count and a CI.** `MethodSummary` has no
   method that returns a bare success rate; `to_dict`/`to_markdown` always carry
   `n_episodes` and `*_ci`.
2. **No comparison across protocols.** `compare` raises `ValueError` when the
   `(episodes_per_task, seeds, horizon, success_tolerance)` signatures differ.
3. **No ranking of noise.** Differences whose Holm-corrected paired bootstrap
   p-value is not below `alpha`, or whose CI contains zero, are emitted with
   `significant=False` and `status="inconclusive"`.
4. **No invented external numbers.** External methods are shipped as manifests
   with `status: "external-not-run"` and a `protocol_note`; the runner reports
   them as `not_run` with the reason via `NotRunError`, never as a score.
5. **No forking the simulator.** The semantic mechanics are a thin layer over
   `TaskSpec`/`TabletopSim`/`render.py`; a documented, exception-safe context
   manager swaps the sim factory and renderer for the duration of a run and
   restores them (`semantic_benchmark_mode`). `tests/test_bench_families.py`
   verifies the restoration.

## Episode budget and power

`EvalProtocol.describe()` reports the half-width the protocol can actually claim
(`min_detectable_effect`); `runner` prints, for the observed effect, the
`required_episodes(p0, p1)` needed at 80% power. The two-proportion formula is a
normal approximation (no continuity correction, independent episodes, equal group
sizes) — a planning aid, not a guarantee. At the v0.1 budget (12 episodes,
p≈0.5) the smallest resolvable difference is ≈0.40 success-rate points, which is
why the old ranking was noise.

## External methods

`fable/bench/external.py` defines the `ExternalMethod` protocol
(`prepare`/`train_task`/`act`/`state_dict`/`load_state_dict`), the
`ExternalManifest` schema and the shipped manifests for **CLARE**, **DMPEL**,
**SkillsCrafter**, **sequential LoRA** and **LeRobot SmolVLA** (all
`external-not-run`). URLs are only filled in where they are known; an unverified
link is left empty on purpose. `load_manifests(dir)` + `as_method(manifest)`
return a stub that raises `NotRunError` on every call, so the harness can express
a comparison it cannot run without fabricating it.

## What is NOT claimed

- **No real-robot result.** `openarm_suite.yaml` is a protocol only.
- **No literature-comparable absolute success rate.** The backbone is a small
  MiniVLA proxy, the simulator is a 2-D contact toy, and the episode budget
  differs from any published result; only protocol-matched comparisons inside one
  report are meaningful.
- **Quick mode is pipeline validation, not science.** It runs a tiny real
  configuration (small backbone, few episodes, 1–2 epochs) so the whole pipeline
  executes in well under three minutes. Its CIs are wide and its report says so.
- **The semantic ambiguity is a proxy.** It is exact in rendering and in the
  success predicate (verified by tests), but a 64–96 px procedural image is not a
  real camera.
- **Distractors are rendered-only, stationary scene content.** The family
  measures salience robustness, not multi-object manipulation.
- **Non-significance is not equivalence.** `inconclusive` means this budget could
  not separate the methods.

## Reproducing a report and adding a method

1. Add the method to `fable/baselines/registry.py` (same runner, different
   config) — that is the only way to add a *runnable* method, because every
   method must be the same code path with a different configuration.
2. For an external method, add an `ExternalManifest` in
   `fable/bench/external.py` with `status: "external-not-run"` and a
   `protocol_note` that says exactly what would have to be run on this benchmark
   (task set, episode budget, seeds, observations, action space). Do not add a
   number until it was actually run under this protocol.
3. `python3 -m pytest tests/test_bench_*.py -q` must stay green; the tests are
   part of the benchmark's contract (pixel-identity of the goal family, CI
   coverage, Holm correction, protocol refusal, not-run honesty).
