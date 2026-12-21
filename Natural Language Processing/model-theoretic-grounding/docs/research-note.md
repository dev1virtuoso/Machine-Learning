# Research note: what was built, and what the evidence actually says

This note maps the original research question onto the implementation, states the
success criteria *before* the results, and gives the verdict. It is deliberately
separate from the README so that the engineering and the empirical claim can be
read independently.

## The question

Can model theory — specifically a type-theoretic, categorial-logic layer — give a
language model's intermediate representations a *computable semantic grounding*,
so that truth conditions and inferential validity become internal, checkable
objects rather than something inferred from output behaviour?

## Operationalisation

The question is not directly testable, so it was split into four operational
claims, each realised by a component:

| # | claim | implementation | measured by |
| --- | --- | --- | --- |
| O1 | A sentence can be mapped to a typed semantic term that determines truth conditions | chart parser + typed lambda terms (`parser.py`, `terms.py`) | grammar round-trip: every generated claim's surface string parses back to its intended logical form |
| O2 | Truth in an explicit structure is decidable and exact | finite-model evaluator with `true/false/undefined` (`model.py`) | unit tests on quantifiers, presupposition, undefined symbols; precision of the checker on generated claims |
| O3 | A sub-million-parameter probe can predict semantic type and denotation constraints from frozen hidden states | type and denotation heads (`probes/`) | accuracy vs majority, top-1 vs chance, MRR |
| O4 | The predicted constraints, checked for satisfiability, yield a failure signal correlated with factual error | consistency monitor + verdict policy (`grounding.py`) | AUROC of the neural and fused detectors against "claim is not true"; coverage/precision trade-off |

## Success criteria (stated before the run)

From the original proposal:

* **C1** — the type probe predicts semantic-type constraints at *significantly
  above random* accuracy;
* **C2** — the grounding-failure signal correlates with factual error, i.e. it
  separates false claims from true ones better than chance;
* **C3** — the whole layer fits consumer hardware: frozen base model, probe
  parameters < 1M, single device.

## Results

Reference run: Qwen2.5-0.5B-Instruct, final layer pooled, 522,557 probe
parameters, 957 generated claims over 60 worlds, 143 held-out claims.

| criterion | result | verdict |
| --- | --- | --- |
| C1 type probe | accuracy 0.4715 vs majority 0.4455, random 0.1667; macro-F1 0.1918 | **partially met** — above both baselines, but the margin over majority is small and per-class F1 shows mostly predicate recognition |
| C2 failure signal | denotation top-1 0.5171 vs chance 0.2182 (MRR 0.6987); verity true-vs-false AUROC 0.5758; fused detector AUROC 1.0 **by construction** | **split**: denotation linking is clearly above chance; the verity signal is near chance; the fused detector is exact only because the checker generated the labels |
| C3 budget | 522,557 parameters, frozen 0.5B model, runs on one Apple M2 (MPS) or CPU | **met** |
| O2 exactness | 100 % precision on the 62 % of claims that are decidable; abstains on the rest | **met** (consistency check, not discovery) |

## What this means

**The framework is viable as a harness.** A categorial proof term plus a finite
model gives a decidable, explainable verdict, and the whole stack — parser,
checker, probes, service — runs on a laptop with a 0.5B model. That part of the
proposal holds up.

**The strong representational hypothesis is not supported at this scale.** The
claim that a 0.5B model's hidden states encode *world-relative truth* fails the
only test that is not circular: after removing its trivial detection of
out-of-vocabulary entities, the verity probe's true-vs-false AUROC is 0.576. The
information that is clearly present is *deictic*: which model symbol a
constituent refers to (top-1 51.7 % against 21.8 % chance). So the probe grounds
**reference**, much less so **truth**.

**The exact checker is not the contribution; it is the instrument.** It supplies
labels for free and makes every verdict auditable. Its own agreement with those
labels is a consistency check. Presenting it as evidence for the hypothesis would
be circular, and the evaluation report says so.

## What would falsify or strengthen this

1. **Scale.** Repeat the same probe budget on 1.5B/3B/7B. If true-vs-false AUROC
   stays near 0.5 while denotation linking improves, the representational claim
   is about scale; if it stays flat, the read-out or the task is the problem.
2. **Natural claims.** Replace template claims with human-written or
   model-written claims over the same worlds. If the denotation signal survives,
   it is not a template artifact.
3. **Causality.** Ablate the probe's identified direction and measure whether the
   model's *generations* change. Availability is not use.
4. **Harder negatives.** Mine claims that are false but lexically plausible
   (swap a relation, not an entity), so that undefined-item detection cannot
   inflate the aggregate.

## Why the negative result is worth publishing

The system is a fully specified, reproducible counter-example to the implicit
assumption that a fluent model "must" represent truth conditions if its hidden
states support reference. It also produces a reusable instrument: exact labels,
a typed grammar, a probe interface with a hard parameter budget, and a decision
policy that separates "the theory says false" from "the theory cannot decide"
from "the model's state disagrees". Negative results with an instrument attached
are more useful than positive results with a demo attached.
