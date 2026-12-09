# FAQ

## Is this just ridge regression?

At the last linear layer, yes: the analytic update is a ridge solve followed by
a reduced-rank projection. That is the point. The contribution is not a new
estimator; it is the *translation* from the ICL least-squares identity to a
LoRA control primitive, the correct rank projection, and a runnable edge
system with per-item verification. The experiments are designed to show that
the translation is faithful and cheap, not that ridge regression is novel.

## Why use LoRA at all if the head is linear?

Because the deliverable is a portable update primitive. A LoRA factor is

- low-rank, so it is small enough to store per instruction;
- mergeable, so per-query inference is exactly the base model;
- composable with a frozen backbone;
- the same object a real VLA would use on its action head.

The linear head is the smallest system in which the translation can be checked
exactly. The `LoRABank` and the merge path are the parts that carry over.

## Why reduced-rank regression instead of truncating the full solution?

Truncating `Delta*` is optimal for parameter-space Frobenius error. The
adaptation objective is a prediction loss weighted by the demonstration
covariance; RRR accounts for that metric by whitening before the SVD. At
`lambda = 0` it is the exact rank-constrained least-squares solution. At `r = 2`
on a rank-2 problem, both RRR and spectral recover the task. At `r = 1` both
are far from full rank and the empirical winner is problem-dependent once
ridge and noise are present; RRR remains the principled projection because it
uses the demonstration covariance metric.

## The analytic method and GD LoRA give identical MSE. Is that a bug?

No. The problem is convex in the weight delta and the GD baseline is given
enough steps to converge. Identical held-out MSE is the desired equivalence
signal. The difference is cost: one solve (sub-millisecond to a few
milliseconds) versus hundreds of Adam steps (hundreds of milliseconds on CPU).
On a deep nonlinear policy the two would not be identical; that is future work.

## What about non-i.i.d. demonstrations?

Trajectory demos are temporally correlated, so the effective number of
independent samples is smaller than the number of pairs. The arm experiment
uses trajectories and still recovers the task because the 2x2 gain has only a
few parameters. For a high-dimensional head, use i.i.d. or diverse demos,
increase the ridge, or weight the context. The translator itself only sees
`(H, A)`; the data collection policy is a separate concern.

## What about nonlinear action heads?

The primitive applies to a linear readout. For a multi-layer head, the same
solve can be applied to each linear layer (with features from the layer below),
or to the last layer only. The repository does not claim end-to-end equivalence
for a deep nonlinear head. The last-layer case is the one that matters for
many VLA action heads and for LoRA on the output projection.

## Is the "language instruction" real?

In this reference implementation, the instruction is a task key that routes to
a demo buffer and an adapter slot. That is a deliberate abstraction: the
translation layer is language-agnostic. A real VLA tokenizer/retriever replaces
the router; the rest of the pipeline is unchanged. The benchmark's task names
are the instruction strings, and the CLI accepts them directly.

## Does this scale to OpenVLA / pi0 / a real robot?

The interface is designed for it: freeze the backbone, take the features before
the action head, apply the translator to the last linear layer, merge, and run.
The missing pieces are (a) a real demo buffer and instruction router, (b) a
real action head and control stack, and (c) a safety layer. The code is
CPU-first and dependency-light so it can be dropped next to an existing
inference stack. The benchmark is a toy, not a robot claim.

## Why is the arm's binary success sometimes saturated?

Any stable positive-definite gain eventually reaches a stationary target, so
"did it reach?" does not distinguish task styles. The arm experiment therefore
also measures path ADE against the oracle and defines tracking success as reach
*and* ADE below 0.10. The state-mode experiment isolates the adaptation
primitive; the pixels-mode experiment is perception-limited and is reported as
action MSE.

## Why no scipy / transformers / peft?

The linear algebra is small enough for NumPy and Torch. Avoiding heavy
dependencies makes the repo runnable in a bare Python environment and keeps the
CI fast. The real-VLA extension can add `transformers`/`peft` without changing
the translator.

## How do I reproduce the numbers?

```bash
python -m icl_lora.cli benchmark --out results
```

The first run trains and caches the vision encoder under `artifacts/`
(about a minute on CPU). Subsequent runs load the cache. The generated
`results/README.md` contains the environment and headline numbers. Do not edit
those tables by hand; regenerate them.
