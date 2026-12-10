# Benchmark report: `semantic_conflict`

Mode: **quick (pipeline validation)**, methods: `fixed_lora_16`, `fable`, seeds: 0, wall time 34.7s.

## Protocol

```
protocol 'quick': 6 episodes/task x 1 seed(s) x 16 steps, success tol 0.08, alpha 0.05, 500 bootstrap resamples
per-task 95% half-width at p=0.5: +/-0.566
overall (pooled 2 tasks) 95% half-width at p=0.5: +/-0.400
smallest ACC difference called real: 0.050 (Holm-corrected paired bootstrap, CI excluding 0)
WARNING: non-rigorous / underpowered -- this protocol validates the pipeline, it does not support a claim about method quality.
```

**Rules this report follows:** every number carries its episode count and a 95% CI; methods are only compared when their protocols match; a difference the protocol cannot resolve is printed as *inconclusive*, never ranked.

## Headline (stream tasks, final stage)

| method | ACC [95% CI] | forgetting [95% CI] | plasticity | composite | budget | time |
| --- | --- | --- | --- | --- | --- | --- |
| fixed_lora_16 | 0.250 [0.083, 0.417] | 0.000 [0.000, 0.000] | 0.250 [0.083, 0.417] | 0.250 | 2 tasks / 12 eps | 5.0s |
| fable | 0.083 [0.000, 0.250] | 0.000 [0.000, 0.000] | 0.083 [0.000, 0.250] | 0.083 | 2 tasks / 12 eps | 5.2s |

ACC = mean closed-loop success on every stream task after the final task; forgetting = mean over tasks of `max_t acc(t) - acc(final)`; plasticity = mean success on each task right after learning it; composite = ACC x (1 - forgetting). CIs: episode bootstrap for accuracy/plasticity, episode-resampled stage statistic for forgetting (seed-paired within method).

## Per-family success (95% CI)

| method | appearance | heldout |
| --- | --- | --- |
| `fixed_lora_16` | 0.250 [0.083, 0.417] | 0.000 [0.000, 0.000] |
| `fable` | 0.083 [0.000, 0.250] | 0.000 [0.000, 0.000] |

`heldout` is evaluated only after the final stream task on compositional tasks that were never trained on (forward transfer, not retained knowledge).

## Does the gate pay for itself? (sequential LoRA vs gated FABLE)

**Verdict: `no_evidence_gate_pays`** — the paired accuracy difference -0.167 (95% CI [-0.417, +0.000]) is not resolved at this protocol; there is no evidence that the gate pays for itself.

Pre-registered criteria: `accuracy_significant=False`, `effect_at_least_min=False`, `forgetting_not_worse=True`, `alpha=0.05`, `gate_min_effect=0.05`.

| comparison | metric | delta | 95% CI | Holm p | verdict | pairs |
| --- | --- | --- | --- | --- | --- | --- |
| fable vs fixed_lora_16 | accuracy | -0.167 | [-0.417, +0.000] | 0.2360 | inconclusive | 12 pairs |
| fable vs fixed_lora_16 | forgetting | +0.000 | [+0.000, +0.000] | 1.0000 | inconclusive | 2 pairs |

## Episode budget for the observed effect

- observed ACC difference: `-0.167`
- episodes per method needed to resolve it at 80% power (two-proportion normal approximation): `78`
- episodes per method actually run: `12`
- smallest detectable difference at the current budget (p=0.5): `0.4001`
- adequate: `False`

The two-proportion approximation ignores continuity correction and assumes independent episodes; it is a planning aid. Exact statements always come from the bootstrap CIs above.

## Per-task results

| method | task | family | success [95% CI] | forgetting | episodes |
| --- | --- | --- | --- | --- | --- |
| `fixed_lora_16` | `appearance_grasp_red_cube` | appearance | 0.000 [0.000, 0.390] | +0.000 | 6 |
| `fixed_lora_16` | `appearance_push_green_cylinder` | appearance | 0.500 [0.188, 0.812] | +0.000 | 6 |
| `fable` | `appearance_grasp_red_cube` | appearance | 0.000 [0.000, 0.390] | +0.000 | 6 |
| `fable` | `appearance_push_green_cylinder` | appearance | 0.167 [0.030, 0.564] | +0.000 | 6 |

## Judge sanity: scripted expert success

| task | family | expert success |
| --- | --- | --- |
| `calibration_grasp_red_cube` | calibration | 1.000 |
| `calibration_push_green_cylinder` | calibration | 1.000 |
| `appearance_grasp_red_cube` | appearance | 1.000 |
| `appearance_push_green_cylinder` | appearance | 1.000 |
| `heldout_push_blue_ball` | heldout | 1.000 |
| `heldout_grasp_purple_cylinder` | heldout | 1.000 |
| `heldout_goal_orange_sphere` | heldout | 1.000 |

A task below 0.8 means the *family is mis-specified* (the expert cannot solve it), not that a method is bad; such a task invalidates its family for this run.

## External methods (comparison expressed, not fabricated)

_No external method was requested in this invocation. The manifests for CLARE / DMPEL / SkillsCrafter / sequential LoRA / LeRobot SmolVLA are shipped in `fable/bench/external.py`; they are all `external-not-run`._

## What this does NOT show

- **It is not a claim about method quality beyond the stated protocol.** If this is a quick run (episodes/task below 10, tiny backbone, 1-2 epochs), the protocol validates the pipeline only; it cannot resolve method differences.
- **It is not a real-robot result.** Everything here runs on the NumPy tabletop proxy: a 2-D contact toy with a scripted expert. `benchmarks/openarm_suite.yaml` describes the same conflict axes for the physical OpenArm cell but was *not run*; no real-robot numbers are claimed.
- **Absolute success rates are not comparable to the literature.** The backbone is a small MiniVLA proxy, the simulator is a proxy, and the episode budget differs from any published result. Only protocol-matched comparisons *within this report* are meaningful.
- **The goal/sequence ambiguity is a proxy.** It is exact in rendering and in the success predicate (verified by tests), but the observation model is a 64-96 px procedural image, not a real camera; a real sink vs table is harder in ways this cannot capture.
- **The distractor objects are rendered-only.** They are stationary scene content; the family measures salience robustness, not multi-object manipulation.
- **Non-significance is not equivalence.** An `inconclusive` row means this budget could not separate the methods, not that they are the same.

## Reproduce

```bash
python3 -m fable.bench.runner --quick --suite semantic_conflict --methods fixed_lora_16,fable --out results/bench/semantic_conflict
# tests: python3 -m pytest tests/test_bench_*.py -q
```

