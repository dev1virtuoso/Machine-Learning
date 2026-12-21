# Frequently Asked Questions

## Is this a chat model?

No. MTG is a verification layer, not a generative assistant. It parses a
sentence, builds a typed logical form, and evaluates that form against a finite
world. A frozen Qwen model is used only as a feature extractor (hidden states
for the probes) and optionally for generation through `mtg generate`. The
grounding verdict is produced by the exact model checker, not by sampling text.

## Does it need a GPU?

No. It runs on CPU. If PyTorch detects MPS or CUDA the default `auto` device
uses it, otherwise it runs on CPU. With `MTG_BACKEND=hash` no language model is
loaded at all, so the offline demo and the default test suite need neither a GPU
nor a network connection. Torch is still a core dependency because probe
training uses it.

## What does "undefined" mean?

`undefined` is a symbolic result with a specific cause: a constant has no
extension in the model, or a definite description has no unique referent
(a presupposition failure). It is distinct from `false`: the sentence is not
being judged untrue, it cannot be evaluated. At the grounding layer this maps
to `unverifiable` with a reason beginning with `undefined:`. The other
non-decision results are `unsupported` (quantification over a function space,
which the finite evaluator does not enumerate) and `ill_typed`.

## Is the parser a full CCG?

No. It is a chart parser for the applicative fragment of the Lambek calculus:
exactly two binary rules (forward and backward application) plus one unary rule
(object type shift). There is no composition, permutation, type raising, or
generalised composition. By Curry-Howard, each derivation is a proof of a
sequent and yields a typed lambda term, so parsing doubles as proof search.
That is sufficient for the controlled English fragment and keeps the grammar
inspectable; it is not a general-purpose CCG parser.

## Why a finite model?

Because it makes evaluation exact and labels reproducible. A finite
first-order structure has a fully enumerated domain, so truth, falsity, and
presupposition failure are decided, not estimated, and every verdict can be
traced to a specific interpretation. The model is small and inspectable on
purpose: it is a context in which a claim is checked, not a claim that
language is finite. The cost is expressiveness: higher-order quantification is
reported as `unsupported` rather than approximated.

## Can it be used as a hallucination filter?

It can serve as a conservative verifier when the facts are authoritative. You
supply a world (or a list of atomic facts through `mtg verify` /
`POST /v1/verify`), and claims in the lexicon fragment are returned as
`supported`, `contradicted`, or `unverifiable`. It is not an open-world truth
oracle: anything outside the grammar, or any claim whose subexpressions have no
denotation, is abstained on. In the reference evaluation it decides roughly 62%
of claims and is exact on the ones it decides; treat abstention as "no
information", not as "true".

## What are the probe parameter counts?

Three heads are trained on frozen hidden states: type, denotation, and verity.
In the reference Qwen2.5-0.5B-Instruct configuration (896-dimensional features,
hidden width 256, embedding 64) they total **522,557** parameters. The
hash-backend demo configuration totals about 80,000. A test asserts the total
stays below 1,000,000; the base model is never fine-tuned.

## Which models are supported?

- `qwen`: any Hugging Face causal LM that loads through `AutoModelForCausalLM`
  and `AutoTokenizer` with the configured model id. The default and tested
  model is `Qwen/Qwen2.5-0.5B-Instruct` (`MTG_MODEL_ID` overrides it). Layer
  indices in the config are relative to the model depth, and changing the model
  requires retraining the probes because the feature dimension changes.
- `hash`: a deterministic feature-hashing encoder with no downloaded weights.
- `auto`: tries the Qwen backend and falls back to `hash` when the model cannot
  be loaded, which keeps CI and offline environments working.

## How do I add words?

Add the predicate constant to `symbols` and the word, category, and typed term
to `entries` in `configs/lexicon/core.yaml`, then run `mtg lexicon-check`. The
command type-checks every entry against its category and fails if a term
mentions an undeclared symbol. Irregular verb forms are handled in
`src/mtg/morph.py`. The full procedure is in
[CONTRIBUTING.md](../CONTRIBUTING.md).

## How is this different from Lean/Coq output checking?

Lean and Coq check proofs in rich dependent type theories with a trusted kernel,
and the user supplies the proof script. Here the "proofs" are derivations in a
tiny implicational fragment of the Lambek calculus, obtained automatically from
proof search, and the semantics is evaluated in a finite first-order model
rather than being proved in type theory. The goal is also different: checking
what a sentence means in a given world, not verifying mathematical theorems.
The Curry-Howard correspondence is used only to make parsing produce typed
lambda terms; there is no tactic language or general proof kernel.

## What are the limits?

- English only, and only the controlled fragment in the core lexicon. New
  constructions need lexicon entries and sometimes parser or template changes.
- No composition, permutation, or type raising in the grammar, so some
  perfectly ordinary English sentences get `no_parse`.
- Quantification over function spaces is `unsupported`; the checker does not
  enumerate higher-order domains.
- A world or facts must be supplied (or induced from atomic facts); the system
  does not have world knowledge.
- Probes are weak predictors. In the reference evaluation the type probe
  reaches about 0.47 accuracy against a 0.45 majority baseline, and the verity
  probe about 0.69. They annotate and cross-check; they do not replace the exact
  checker.
- Generated text is not verified for truth in general, only claims that parse
  and evaluate.

See [limitations.md](limitations.md) and [evaluation.md](evaluation.md) for the
measured numbers.

## Where do labels come from?

From exact evaluation, not from human annotation or another model. `mtg data
build` generates a world and a claim template, constructs the intended logical
form, evaluates it in the world's finite model, and records `true`, `false`, or
`undefined`. `ill_typed` labels come from a fixed list of deliberately
ungrammatical strings in `src/mtg/data.py`. Every claim is kept only if the
chart parser reproduces the intended logical form (up to beta equivalence);
dataset splits are made by world, so no test claim shares a world with
training. The manifest reports coverage, which is the fraction of requested
claims that survived that round-trip check.
