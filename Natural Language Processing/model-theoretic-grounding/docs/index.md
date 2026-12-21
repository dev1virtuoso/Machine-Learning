# Documentation

| document | read it if you want to know |
| --- | --- |
| [theory.md](theory.md) | what the formal system is: types as a bicartesian closed category, categorial proofs, finite models, the grounding judgment, the consistency monitor |
| [architecture.md](architecture.md) | how the code is organised, the data flow, and why each design decision was taken |
| [grammar.md](grammar.md) | exactly which English constructions are covered, the full lexicon, and worked derivations |
| [api.md](api.md) | how to call the HTTP API and the CLI |
| [evaluation.md](evaluation.md) | the measurement protocol, the metrics, and how to read the numbers without over-claiming |
| [deployment.md](deployment.md) | installing, containerising, GPU/MPS/CPU, environment variables, scaling |
| [research-note.md](research-note.md) | the original research question, the success criteria stated in advance, and the honest verdict |
| [limitations.md](limitations.md) | what the system does **not** do, and what would change the verdict |
| [faq.md](faq.md) | short answers to the obvious questions |

Start with the [README](../README.md) if you have not run anything yet.

## Reading order for a new contributor

1. [architecture.md](architecture.md) — the map.
2. [theory.md](theory.md) sections 2–5 — the contract every module implements.
3. `src/mtg/types.py`, `src/mtg/terms.py`, `src/mtg/model.py` — small files, read in that order.
4. [grammar.md](grammar.md) and `configs/lexicon/core.yaml` — where language enters.
5. `src/mtg/grounding.py` — where everything meets.
