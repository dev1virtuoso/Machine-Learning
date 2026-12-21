# Model-Theoretic Grounding

**A runnable semantic-grounding layer for language models: categorial grammar
into typed lambda terms, exact truth conditions in finite models, and
sub-million-parameter probes over frozen hidden states.**

A language model can produce a fluent sentence that is false in the world the
user just described, and nothing inside the model distinguishes "probable
continuation" from "true in that world". This repository implements the missing
layer: it parses a claim into a logical form, evaluates that form in an explicit
finite structure, and compares the result with what a small probe reads out of
the frozen model's hidden states. The output is a verdict —
`supported`, `contradicted`, or `unverifiable` — with the logical form, the
constituent types, and the disagreement flags attached.

It is not a chat model and not a prompt wrapper. The semantic machinery is a
small proof-theoretic engine; the neural part is a set of probes under one
million parameters trained on labels the engine generates.

```
$ mtg ground "Every teacher runs." --world-id w0007

verdict     : contradicted (symbolic_probe_disagreement)
logical form: forall x:e. teacher(x) -> run(x)
model check : false
probe       : true p(true)=0.61
```

---

## What is inside

| layer | what it does | where |
| --- | --- | --- |
| **Types** | simply typed lambda calculus over `e`, `s`, `t`, viewed as a bicartesian closed category | `src/mtg/types.py`, `src/mtg/terms.py` |
| **Grammar** | Lambek-style categorial grammar, applicative fragment, proof terms via Curry–Howard–Lambek | `src/mtg/cats.py`, `src/mtg/parser.py` |
| **Lexicon** | 84 typed entries, every one type-checked against its category at load time | `configs/lexicon/core.yaml`, `src/mtg/lexicon.py` |
| **Model theory** | finite structures, relational extensions, exact evaluation with truth, falsity and two kinds of undefinedness | `src/mtg/model.py` |
| **Worlds and data** | world generation, fact rendering, world induction, 22 claim templates with exact labels | `src/mtg/worlds.py`, `src/mtg/data.py` |
| **Backends** | frozen Qwen2.5 hidden states, plus a dependency-free hashing encoder for offline runs | `src/mtg/backends/` |
| **Probes** | type, denotation and verity heads (522,557 parameters on Qwen2.5-0.5B) | `src/mtg/probes/` |
| **Grounding** | parse selection, model check, consistency monitor, verdict policy | `src/mtg/grounding.py` |
| **Interfaces** | CLI, FastAPI service, Python API | `src/mtg/cli.py`, `src/mtg/api/` |

## Quickstart

```bash
# replace `your-org` with the GitHub account or organisation you publish under
git clone https://github.com/your-org/model-theoretic-grounding
cd model-theoretic-grounding

python3 -m venv --system-site-packages .venv
.venv/bin/pip install -e ".[all]"      # or: pip install -e . --no-deps if torch is present

# 1. fully offline: no model download, ~60 seconds
.venv/bin/mtg demo

# 2. the real thing: Qwen2.5-0.5B frozen, probes trained on generated worlds
.venv/bin/mtg pipeline --config configs/qwen-0.5b.yaml --n-worlds 60 --items-per-world 15

# 3. serve it
.venv/bin/mtg serve --port 8000
curl -s localhost:8000/v1/ground -H 'content-type: application/json' \
  -d '{"text": "Every teacher runs."}' | jq .status
```

`mtg selftest` checks grammar and semantics invariants without loading a model.

## Results

Reference run: **Qwen2.5-0.5B-Instruct** (frozen), **522,557** probe parameters,
957 generated claims over 60 worlds, 143 held-out test claims from 9 unseen
worlds.

| task | metric | result | baseline |
| --- | --- | --- | --- |
| type probe | accuracy | 0.4715 | majority 0.4455 |
| type probe | macro-F1 | 0.1918 | random 0.1667 |
| denotation probe | top-1 | **0.5171** | chance 0.2182 |
| denotation probe | MRR | **0.6987** | – |
| verity probe | AUROC (true vs false) | 0.5758 | 0.5 |
| verity probe | undefined detection | 1.0000 | lexical-cue artifact |
| grounding | coverage / precision on decided | 0.6224 / 1.0000 | – |
| strict policy | coverage / precision | 0.3427 / 1.0000 | – |

**Reading it honestly.** The exact layer is consistent by construction. The
denotation probe gives a real grounding signal (2.4× chance). The verity probe
does **not** support the strong hypothesis at 0.5B: after removing its trivial
`undefined` detection, true-vs-false AUROC is 0.576, close to chance. That
negative result is stated in the report rather than averaged away. Full protocol,
per-class breakdown and caveats: [`docs/evaluation.md`](docs/evaluation.md).


The evaluation separates three claims, and the report states which is which:

* the symbolic checker is **consistent** (it generates the labels, so agreement
  with itself is an implementation check, not evidence),
* the denotation probe **is grounded** above chance,
* the verity probe **is weak** on a 0.5B model, and the report says so.

The full protocol, metrics and ablations are in [`docs/evaluation.md`](docs/evaluation.md).

## How it works

```mermaid
flowchart LR
    L[lexicon<br/>type-checked] --> P[chart parser<br/>proof terms]
    P --> M[finite model<br/>exact evaluation]
    M --> V{supported /<br/>contradicted /<br/>unverifiable}
    P --> S[constituent spans]
    S --> E[frozen encoder]
    E --> R[probes]
    R --> C[consistency monitor]
    M --> C
    C --> V
```

1. **Parse.** The lexicon is a set of typed axioms; the chart parser searches for
   a derivation of `s`, and the derivation *is* a lambda term. Ambiguous
   sentences yield several terms.
2. **Check.** Each constant is interpreted in a finite structure. Quantifiers are
   finite loops, predicates are relations, definite descriptions are partial.
   The result is `true`, `false`, or one of two kinds of `undefined`.
3. **Probe.** One encoder pass over `world description + claim` gives hidden
   states. Three small heads predict constituent types, rank model symbols for a
   constituent, and estimate the claim's status.
4. **Decide.** The type probe ranks derivations; the checker decides; the verity
   probe either agrees (high confidence) or is reported as a disagreement
   (lower confidence, or abstention under the strict policy).

The theory — types as a CCC, proof terms, finite-model semantics, the grounding
judgment, and what the probes can and cannot claim — is in
[`docs/theory.md`](docs/theory.md).

## Repository layout

```
src/mtg/            the package (theory, parser, models, probes, service)
configs/            lexicon (YAML) and run configurations
tests/              unit, integration, API and end-to-end tests
docs/               theory, architecture, grammar, API, evaluation, deployment
reports/            generated evaluation report
scripts/            helper scripts
```

## Documentation

| document | contents |
| --- | --- |
| [theory.md](docs/theory.md) | the formal system: types, categorial proofs, finite models, grounding judgment |
| [architecture.md](docs/architecture.md) | module map, data flow, design decisions, performance |
| [grammar.md](docs/grammar.md) | the fragment, the full lexicon, worked derivations, coverage table |
| [api.md](docs/api.md) | HTTP endpoints, request/response shapes, CLI reference |
| [evaluation.md](docs/evaluation.md) | protocol, metrics, results, ablations, how to reproduce |
| [deployment.md](docs/deployment.md) | install, Docker, GPU/MPS/CPU, environment, scaling |
| [research-note.md](docs/research-note.md) | the research question, success criteria stated in advance, and the verdict |
| [limitations.md](docs/limitations.md) | what this does not do, and what would change the verdict |
| [faq.md](docs/faq.md) | short answers to the obvious questions |

## Requirements

* Python 3.10+
* `numpy`, `PyYAML`, `typer`, `rich`, `torch`
* `transformers` for the Qwen backend; `fastapi` + `uvicorn` for the service
* No GPU required: the reference run works on Apple MPS or CPU. The 0.5B model
  in float32 needs about 2 GB of RAM.

## Honest scope

The world is **supplied**, not extracted from arbitrary prose: the checker
verifies claims against an explicit finite structure (generated, uploaded, or
induced from atomic facts). "Supported" means *entailed by that structure*,
never *true in reality*. The grammar is a controlled fragment. The probes are
correlational. These are not footnotes; they are the boundary of the claim, and
[`docs/limitations.md`](docs/limitations.md) treats them one by one.

## Citation

```bibtex
@software{mtg2026,
  title  = {Model-Theoretic Grounding: exact semantics and lightweight probes for language models},
  author = {MTG contributors},
  year   = {2026},
  url    = {https://github.com/your-org/model-theoretic-grounding},
  note   = {Version 0.1.0}
}
```

## License

MIT. See [LICENSE](LICENSE).
