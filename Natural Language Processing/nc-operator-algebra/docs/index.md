# Documentation

- [Theory](theory.md) — the formal system, the four algebras, the exact
  commutative ceiling, representation theory, and falsifiable predictions.
- [Architecture](architecture.md) — module map, data flow, design decisions,
  extension points.
- [Experiments](experiments.md) — headline results, sample-efficiency curves,
  exact ceilings, ablations, and negative results.
- [Qwen integration](qwen.md) — operator classifier and prefix generator on
  Qwen2/Qwen2.5, training and timings.
- [Deployment](deployment.md) — install, CLI, HTTP service, Docker, hardware.
- [API reference](api.md) — Python, CLI, HTTP, checkpoint format.

Start with the [README](../README.md) for a 5-minute tour.

## The one-paragraph version

A phrase is a sequence of tokens; composition is a binary operation. If that
operation is commutative, order must be supplied by something external. NCALG
makes composition the multiplication of a finite-dimensional non-commutative
associative algebra: each word is an algebra element, a phrase is their ordered
product, and meaning is read out through a faithful representation and a state
(GNS matrix coefficient). The repository implements four algebras exactly,
proves-by-test the algebraic identities, measures against the exact ceiling of
any commutative predictor, and shows that ordered products generalize to
unseen phrase lengths while matched commutative models cannot.
