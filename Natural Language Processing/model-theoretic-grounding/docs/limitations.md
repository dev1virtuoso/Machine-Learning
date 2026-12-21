# Limitations

A system like this is only useful if its boundary is stated as precisely as its
claims. This document lists what the system does **not** do, why, and what a
serious extension would require.

## 1. The model is given, not learned from arbitrary prose

This is the central limitation. The checker needs a finite structure
$(\mathcal{M})$, and the system obtains one of three ways:

* it generates it (datasets and `/v1/worlds`),
* the caller supplies it as JSON,
* it induces it from **atomic** facts (`/v1/verify`, `mtg world from-facts`).

World induction handles `P(a)`, `P(a,b)` and their negations. It skips
quantified facts, definite descriptions, conjunctions and anything requiring
inference, and it reports every skip. Turning an arbitrary document into a
model needs an open information-extraction stage plus a consistency-repair
loop; that is a different research problem and is out of scope here.

Consequence: the system is a **verification layer over an explicit world**, not
an autonomous fact-checker. "Supported" means *entailed by the supplied world*,
never *true in reality*.

## 2. The fragment is small, and its coverage is measured on its own distribution

The grammar covers the constructions in `docs/grammar.md` and nothing else.
On generated claims the round-trip coverage is 99%+ — but those claims are
generated from the same templates and lexicon, so this number measures
consistency, not robustness. On unrestricted English the parse rate would be
much lower. There is no published estimate here because none has been measured
on a natural corpus; that measurement is the first thing a follow-up should do.

Out-of-fragment input is never approximated: it returns `unverifiable` with
reason `no_parse`. That is safe but unhelpful, and a deployment would want a
coverage statistic per domain.

## 3. Probes are correlational

The probes read frozen hidden states. They do not show that the model *uses*
those features, only that the information is linearly or near-linearly
available. Ablating the feature direction and observing behaviour would be
needed for a causal claim; that experiment is not implemented.

On a 0.5B model the measured effect is real but modest (see
`docs/evaluation.md`): denotation ranking is clearly above chance, the verity
probe is weak at separating true from false claims, and type classification is
only a few points above a majority baseline. Larger base models are the obvious
first experiment.

## 4. The label generator is the checker

Probe labels come from the same evaluator used to verify claims. This makes the
labels exact but also means the "symbolic-only" rows of the evaluation are
circular by construction, which is reported transparently. The empirical
content of the evaluation lives in the probe rows and in the generation audit,
not in the agreement of the checker with itself.

## 5. Synthetic data has limited diversity

Claims are generated from 22 templates and a 66-word lexicon. The type probe can
partly succeed by recognising words, and the verity probe sees a narrow set of
surface patterns. Template-generated text is not natural text. A serious
evaluation would add human- or model-written claims over the same worlds and
measure the same metrics.

## 6. Closed world, classical logic, no uncertainty

Absence of a fact means falsity. There is no probability, no defeasible
inference, no inconsistency tolerance: if the supplied facts contradict each
other, later facts overwrite earlier ones silently at induction time (the
ledger counts them, the model does not record the conflict). A probabilistic or
paraconsistent layer would be a different system.

## 7. Scope ambiguity is not represented

Each derivation fixes one surface-order scope. Inverse scope (*a man likes every
woman* meaning *for every woman there is a man*) is not derivable. Quantifier
ambiguity is therefore invisible to the checker, and the type probe cannot
disambiguate what the grammar never produces.

## 8. Agreement and other features are not modelled

The fragment has no feature unification: *every man like Ben* is accepted. The
generator never emits such strings, but a user can. Adding a feature layer to
categories is straightforward engineering, deliberately not done here.

## 9. Presupposition is binary

The definite article requires exactly one referent; otherwise the evaluation is
undefined. There is no projection of presuppositions out of questions,
conditionals or negation, and no anaphora resolution.

## 10. The probe budget constrains representation

The parameter cap (< 1M) is what makes the layer cheap, but it also means the
probes can only extract what a small read-out can find. A larger adapter might
fit the verity task better at the cost of the deployment story. The choice is
exposed as configuration (`probe.hidden`, `probe.layers`), and the evaluation
reports the parameter count next to the metrics so the trade-off stays visible.

## 11. English-only, hand-written resources

The lexicon is hand-written English. Nothing in the theory is
English-specific — categories, types and models are language-agnostic — but a
new language needs a new lexicon and morphology module.

## 12. Serving properties

The API is stateless apart from an in-process world registry and an encoder
cache; it is not horizontally coordinated, has no authentication, no rate
limiting and no persistence of user worlds. Those are deployment concerns, not
semantic ones, and the code is deliberately minimal there: put it behind a
gateway, or add the pieces you need.

## What would change the verdict

In rough order of expected impact:

1. Measure parse coverage on a real corpus, then extend the grammar where it
   fails most.
2. Replace template-generated claims with human- or model-written claims over
   generated worlds; re-measure the probes.
3. Add a causal test (feature ablation) for the type and verity probes.
4. Replace world induction's atomic-only extractor with an LLM-based extractor
   plus a consistency check — the checker then audits the extractor, which is a
   realistic deployment loop.
5. Scale the base model and re-run the same probe budget, to separate
   "the model does not represent it" from "a 0.5B model does not".
