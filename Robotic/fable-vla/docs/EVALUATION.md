# Evaluation

Two evaluation surfaces, with different jobs:

* **the research core** (`fable run`, `fable sweep`, `fable validate-theory`) — fast,
  reproducible, five procedural tasks, used to study the scheduler;
* **the semantic-conflict benchmark** (`python -m fable.bench.runner`) — the deployment
  question: does a continual learner preserve *semantically* different skills, and does
  the gate pay for itself?

Both follow one rule: **a number is only reported with its episode count and a
confidence interval, and a difference the protocol cannot resolve is printed as
`inconclusive`, never ranked.**

## 1. The semantic-conflict suite

The v0.1 tasks conflict in appearance. Real failures are semantic. The suite
(`fable/bench/families.py`, `benchmarks/semantic_conflict.yaml`) organises tasks into
families by *what conflicts*:

| family | conflict axis | why it is hard |
|---|---|---|
| `appearance` | same skill, different colour/shape/size | the classic visual shift |
| `goal` | **identical initial scene and objects, different target receptacle** | pixels cannot disambiguate; only the instruction can. Success differs only by where the object ends up. |
| `sequence` | same final goal, different order of two objects | the policy must bind the instruction to an order, not an object |
| `distractor` | extra visually salient but irrelevant objects | attention must stay on the instructed object |
| `heldout` | compositional combinations never trained on | forward transfer, not retention |

The `goal` family is verified in tests: the two goal-conflict tasks render **identical
initial observations** (pixel RMS difference ≈ 0) while their success predicates differ.
If that property breaks, the suite is no longer measuring semantic conflict and the test
fails.

`benchmarks/openarm_suite.yaml` expresses the same axes for the physical cell (objects,
receptacles, success radius in cm, 50 episodes minimum, safety notes). It is a protocol,
not a claim of executed results.

## 2. Statistics

`fable/bench/protocol.py`:

* **Wilson** intervals for a proportion (success), never the normal approximation;
* **bootstrap** CI for statistics that are not proportions (forgetting, composite),
  with per-episode resampling and seed pairing;
* **paired bootstrap** for method comparisons (`fable` vs `fixed_lora`), because the
  episodes are shared;
* **Holm** correction across the comparisons in a report;
* **required_episodes(p0, p1, α, power)** two-proportion planning aid, and
  **min_detectable_effect(n)** for the "is this protocol worth anything?" question.

`EvalProtocol` refuses to call itself rigorous below a minimum episode count; the quick
preset prints its half-width up front (`±0.80 at p=0.5` for 3 episodes), so nobody can
mistake a 3-episode run for evidence.

## 3. Metrics

* **ACC** — mean success over all stream tasks, measured *with the final adapter*.
* **forgetting** — mean over tasks of `max_t acc(t) − acc(final)` (never negative per
  task, so sign conventions cannot flatter a method).
* **plasticity** — mean success on each task immediately after learning it.
* **composite** — `ACC · (1 − forgetting)`.
* **budget utilisation** — the certificate's own quantity: `max_t bound_t / ε_t`, and
  the fraction of gate decisions that were skipped or throttled.

The research core reports the same accuracy matrix as a CSV (`acc_matrix.csv`), and the
deployment reports a `success_matrix.csv` plus the per-task audit.

## 4. The gate-necessity comparison

The report answers, with a pre-registered criterion, whether the gate is worth its
complexity on this task stream:

```bash
python -m fable.bench.runner --suite semantic_conflict --quick \
    --methods fable,fable_no_gate,ewc,fixed_lora_8 --episodes 3 --seeds 0
```

The criterion is: a gate is warranted if the paired accuracy difference is
Holm-significant, at least `gate_min_effect`, and forgetting is not worse. Otherwise the
verdict is `inconclusive` and says how many episodes would resolve it. In the shipped
quick run the verdict is *"no evidence the gate pays for itself at this protocol"* —
which is the correct answer for 3 episodes, not a bug. The deployment-grade version of
this question runs on the robot's own task order (`fable decide-gate`,
[`MODE-SELECTION.md`](MODE-SELECTION.md)).

## 5. Reading a report

`results/bench_<mode>/semantic_conflict/REPORT.md` contains, in order: the protocol
(episodes × seeds × horizon, half-widths, "non-rigorous" warning when applicable), the
headline table with CIs, per-family success, the gate-necessity verdict and comparison
table, the episode budget analysis, per-task rows, and a closing section on what the
report does not show. `benchmark.json` / `comparisons.json` carry the same content for
tooling.

## 6. Reproducing the research-core tables

```bash
python -m fable pretrain --config configs/quickstart.yaml
python -m fable sweep    --config configs/quickstart.yaml --methods fable,ewc,fixed_lora_16
python -m fable report   --runs results/quickstart__* --out docs/figures
```

Artifacts are self-describing (`config.json`, `results.json`, `acc_matrix.csv`,
`trace.jsonl`, `ledger.json`); rerunning with the same config reproduces the numbers up to
CPU nondeterminism, and `fable.utils.set_seed` pins the rest.
