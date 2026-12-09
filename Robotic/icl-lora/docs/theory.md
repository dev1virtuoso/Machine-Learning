# Theory: from in-context linear regression to a LoRA control primitive

This document is the mathematical contract of the repository. Every identity
below has a corresponding executable check in `tests/` and a diagnostic in the
benchmark. If an equation and the code disagree, the code is wrong.

## 1. Notation

| symbol | shape | meaning |
|---|---|---|
| `H` | `N x d` | demonstration features (the "keys") |
| `A` | `N x p` | demonstration actions (the "values") |
| `W0` | `p x d` | frozen action head (the prior) |
| `R` | `N x p` | residual `A - H W0^T` |
| `S` | `d x d` | `H^T H + lambda I` (query-key second moment) |
| `G` | `p x d` | `R^T H` (negative demonstration gradient at `W0`) |
| `r` | scalar | LoRA rank |

The reference action head is bias-free. A constant feature `1` is part of `H`,
so an affine policy is still a single matrix. This is what makes the algebra
exact rather than "exact up to a bias term".

## 2. Linear attention is one gradient step

For a context of pairs `(x_i, y_i)` and a query `q`, unnormalised linear
attention with keys `X`, values `Y` computes

```
o(q) = sum_i (q . x_i) y_i = q^T (X^T Y).
```

Consider the squared loss `L(W) = 1/2 ||Y - X W^T||_F^2`. Its gradient at
`W = 0` is `-Y^T X`. One full-batch gradient step with learning rate `eta` is

```
W_1 = eta Y^T X,
y_hat(q) = q^T W_1 = eta q^T (X^T Y).
```

So the attention readout and one gradient step are the *same computation* at
`eta = 1`. This is the identity tested by
`test_unnormalized_linear_attention_is_one_gradient_step`.

A **preconditioned** readout inserts a matrix `P`:

```
y_hat(q) = q^T P (X^T Y).
```

If `P = (X^T X + lambda I)^-1`, this is the closed-form ridge solution. In a
transformer, `X^T Y` and `X^T X` are the sufficient statistics of two linear
attention heads; the preconditioner is the composition/readout that turns the
two statistics into a solve. This repository makes that readout explicit and
differentiable-free.

## 3. Adapting a frozen head

The demos ask for a weight delta `Delta` on top of the frozen `W0`:

```
min_Delta  ||R - H Delta^T||_F^2 + lambda ||Delta||_F^2,
R = A - H W0^T.
```

The unconstrained solution is

```
Delta* = G S^-1,   G = R^T H,   S = H^T H + lambda I.
```

`G` is exactly the negative gradient of the demonstration loss at `W0`; `S` is
the second moment of the demonstration keys. No backpropagation is involved:
both are accumulated with matrix products.

### 3.1 Why not simply truncate `Delta*`?

A rank-`r` LoRA factor satisfies `Delta = B A` with `rank(Delta) <= r`. The
naive "spectral" projection computes the SVD of `Delta*` and keeps the top `r`
singular values. That is optimal for `||Delta - Delta*||_F`, but the adaptation
objective is a *prediction* loss weighted by the demonstration covariance. The
correct projection is reduced-rank regression (RRR).

### 3.2 The RRR projection

Let `S = H^T H` (for the moment `lambda = 0`) and let `S^{-1/2}` be its
symmetric inverse square root. Define the whitened features and the whitened
target map

```
H~ = H S^{-1/2},       M = G S^{-1/2}.
```

`H~` has orthonormal columns: `H~^T H~ = I`. Write `Z = Delta^T` and
`M = S^{1/2} Z`; then

```
||R - H Delta^T||_F^2 = ||R - H~ M||_F^2.
```

By the Eckart–Young theorem, the best rank-`r` `M` is the truncated SVD of
`H~^T R = M^T`:

```
M_r = U_r Sigma_r V_r^T,      Delta_r = M_r S^{-1/2}.
```

This is the exact least-squares optimum among all rank-`r` weight deltas when
`lambda = 0`. The implementation uses a small `lambda > 0` for numerical
stability; with `lambda > 0` the same formula is the *ridge-regularised* RRR,
not the exact constrained optimum of the ridge objective. The benchmark uses
`lambda = 1e-6`, far below the signal eigenvalues, and the residual is checked
in the diagnostics. The claim "RRR is the exact rank-constrained solution" is
therefore made for `lambda = 0`; the code's `lambda` is a numerical knob.

### 3.3 Factorising into LoRA

Given `Delta_r = U_r Sigma_r V_r^T`, choose the balanced factors

```
A = Sigma_r^{1/2} V_r^T        (r x d)
B = U_r Sigma_r^{1/2}          (p x r)
B A = Delta_r.
```

The head is then merged once:

```
W_eff = W0 + B A,
a(h) = W_eff h.
```

Per query this is a single `p x d` matvec, independent of the number of
demonstrations.

### 3.4 One-step gradient variant

The primitive that directly mirrors the ICL construction is `Delta = eta G`
(optionally preconditioned by `S^-1`). It is implemented as `one_step` and
`preconditioned`. A scalar step size has no scale-free default; the benchmark
tunes `eta` on the demonstration loss. In the rank experiment the one-step
variant is substantially worse than RRR, which is exactly why the closed-form
preconditioner matters.

## 4. Complexity and edge argument

Adaptation, once per task:

```
statistics   O(N d p + N d^2)
solve        O(d^3 + d^2 p)
SVD          O(p d min(p, d))
factorise    O(r d + r p)
```

Per query after merging:

```
ours          O(d p)            memory O(r(d + p))
long-context  O(N(d + p))       memory O(N(d + p))
```

The crossover is favourable for any workload with many queries per task, which
is the normal robot control regime (a policy is adapted once and then queried
at control rate). At `N = 512`, `d = 32`, `p = 8`, `r = 2`, the adapter is 320
bytes while the raw context is 80 KiB; the measured per-query latency gap is
reported in `results/`.

## 5. What the arm experiment adds

The linear analysis assumes i.i.d. demo pairs and a linear action head. The
planar arm relaxes both:

- demonstrations are closed-loop trajectories, hence temporally correlated;
- the action is a Cartesian velocity mapped through a nonlinear damped
  resolved-rate controller;
- the policy is evaluated by rolling out the adapted head, not by one-step
  regression.

The state-mode arm experiment keeps perception perfect, so it isolates the
adaptation primitive. The pixels-mode experiment exercises the frozen CNN
encoder and reports action MSE; its closed-loop success is perception-limited
and is not used to claim that adaptation solves perception.

## 6. Assumptions and failure modes

1. **Linearity of the adapted layer.** The primitive applies to a linear
   readout (the last layer of a VLA action head, or a linearised head). For a
   deep nonlinear head, the same solve can be applied layerwise, but the
   end-to-end equivalence is not claimed here.
2. **Low-rank task residual.** If the task difference is not low-rank, a small
   `r` loses accuracy. The rank sweep measures this directly.
3. **Demo coverage.** `S` must be well conditioned on the directions the policy
   will visit. Trajectory demos cover a narrow manifold; the code supports
   i.i.d. pairs and trajectory pairs and reports the difference.
4. **Distribution shift.** The prior `W0` is fitted on meta-training tasks. A
   held-out task with a very different gain can make the prior actively
   harmful; the adaptation corrects it only where the demos have support.
5. **No magic language understanding.** The reference system uses the
   instruction as a task key that selects demonstrations and an adapter slot.
   A real VLA tokenizer/retriever can replace this router without changing the
   translation math.

## 7. Relation to prior work

The ICL-as-gradient-descent / least-squares line is established by von Oswald
et al. (2023), Akyürek et al. (2023), Bai et al. (2023), and Zhang et al.
(2023), among others. Linear attention as fast-weight programming goes back to
Schlag et al. (2021). LoRA is Hu et al. (2022). Reduced-rank regression is
classical (Anderson, 1951; Izenman, 1975).

What is missing in that literature is a *runnable system* that carries the
identity through to a robot control head, verifies the projection item by item,
and measures the edge cost of the resulting primitive. That is the contribution
of this repository: an executable translation layer, not a new generalisation
bound.

## References

- J. von Oswald, E. Niklasson, E. Randazzo, J. Sacramento, A. Mordvintsev,
  A. Zhmoginov, M. Vladymyrov. *Transformers Learn In-Context by Gradient
  Descent.* ICML 2023.
- E. Akyürek, D. Schuurmans, J. Andreas, T. Ma, D. Zhou. *What learning
  algorithm is in-context learning? Investigations with linear models.* ICLR
  2023.
- Y. Bai, F. Chen, H. Wang, C. Xiong, S. Mei. *Transformers as Statisticians:
  Provable In-Context Learning with In-Context Algorithm Selection.* NeurIPS
  2023.
- Yufeng Zhang, Fengzhuo Zhang, Zhuoran Yang, Zhaoran Wang. (2023). What and How does In-Context Learning Learn? Bayesian Model Averaging, Parameterization, and Generalization. arXiv: 2305.19420.
- I. Schlag, K. Irie, J. Schmidhuber. *Linear Transformers Are Secretly Fast
  Weight Programmers.* ICML 2021.
- E. J. Hu, Y. Shen, P. Wallis, Z. Allen-Zhu, Y. Li, S. Wang, L. Wang, W. Chen.
  *LoRA: Low-Rank Adaptation of Large Language Models.* ICLR 2022.
- T. W. Anderson. *Estimating Linear Restrictions on Regression Coefficients
  for Multivariate Normal Distributions.* Annals of Mathematical Statistics,
  1951.
- A. J. Izenman. *Reduced-Rank Regression for the Multivariate Linear Model.*
  Journal of Multivariate Analysis, 1975.
