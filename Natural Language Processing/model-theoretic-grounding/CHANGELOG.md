# Changelog

All notable changes to this project are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.1.0] - 2026-12-11

Initial public release.

### Added

- Categorial chart parser for the applicative fragment of the Lambek calculus.
  Derivations are typed lambda terms (Curry-Howard), and ambiguous sentences
  return every distinct logical form up to beta equivalence.
- Typed lambda terms with type inference, capture-avoiding substitution, beta
  normalisation, and alpha equivalence.
- Finite-model checker that decides satisfaction by enumeration and reports
  `true`, `false`, `undefined`, `unsupported`, or `ill_typed`.
- Documentation of the semantic theory and computation model, including the
  simply typed lambda calculus (STT) semantics and the Curry-Howard
  correspondence (CCC) between derivations and terms.
- Frozen Qwen2.5-0.5B-Instruct backend for hidden-state features plus a
  deterministic hash backend so the full pipeline runs offline with no model
  download. The default backend tries Qwen and falls back to the hash backend.
- Three probe heads (type, denotation, verity) trained on cached hidden states,
  522,557 parameters in the reference configuration and under 1M in all
  supported configurations.
- FastAPI service exposing parsing, grounding, verification, world management,
  generation, and a health endpoint, with a 503 response when the model cannot
  be loaded.
- `mtg` command line interface: `version`, `info`, `lexicon-check`, `parse`,
  `ground`, `verify`, `generate`, `serve`, `demo`, `selftest`, `pipeline`,
  `evaluate`, `extract`, `train`, and the `world` and `data` subgroups.
- Offline end-to-end demo (`mtg demo`) that builds a dataset, extracts features,
  trains probes, and grounds example claims with the hash backend.
- Evaluation harness reporting probe metrics and a
  supported/contradicted/unverifiable decision table, with markdown and JSON
  reports written to `reports/`.

### Changed

- Grounding verdicts are conservative: an unparseable claim, a failed
  presupposition, or symbolic/neural disagreement yields `unverifiable` rather
  than a forced label.

### Security

- Model- and user-supplied text is treated strictly as data; generated text is
  never executed. Prompt injection is therefore out of the threat model (see
  `SECURITY.md`).
- The HTTP service has no authentication and must be deployed behind a trusted
  network boundary or an authenticating reverse proxy.
