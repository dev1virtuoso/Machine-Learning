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

## 8. The 7-DOF OpenArm instantiation

### 8.1 Why the task family stays linear

The translation layer is exact only if the task is affine in the features:

```
a = W* h,     h = [1, x_p, x_v].
```

On a 7-DOF arm we construct the task family so this holds *by definition* rather
than by approximation. Two cases:

**Joint-space servo.** With `x_p = wrap(q_ref − q)/s_q` and
`x_v = q̇_ref/s_q̇`, the oracle is

```
q̇_cmd = G x_p + F x_v + b,        G ∈ R^{7×7}, F ∈ R^{7×7}.
```

`G` is a full gain matrix: it includes per-joint gains, cross-coupling, and
anisotropy. `F` is the reference-velocity feed-forward. The exact head is the
concatenation `W* = [b | G | F]`, which is what `ControlTask.oracle_head()`
returns and what `tests/test_openarm_tasks.py` verifies against
`oracle_action()` to 1e-12.

**Cartesian servo.** With `x_p = (p_ref − p_ee)/s_p` and `x_v = ṗ_ref/s_ṗ`, the
oracle is a Cartesian velocity `v = G x_p + F x_v + b`, and a frozen
damped-resolved-rate layer maps it to joint velocity:

```
q̇_cmd = J_p(q)^T (J_p J_p^T + μ² I)^{-1} v.
```

The head is linear in `R³`; the nonlinearity is in the frozen plant mapping.
The adaptation problem is still the same ridge problem, because the translator
sees only `(H, A, W0)`.

### 8.2 What the 7-DOF experiment can and cannot prove

The regression-level claim — RRR is the exact rank-`r` optimum — is
*independent of the robot*, so a 7-DOF arm adds no new mathematical difficulty.
What the experiment adds is:

1. a **higher-dimensional** head (`d = 15`, `p = 7`) where the covariance
   metric `S^{-1/2}` matters more than in 2-D;
2. **non-planar kinematics** that enter through the resolved-rate layer and
   through the coupling in `G`;
3. a **PD + gravity-compensated plant** whose tracking error is not zero, so
   equivalence at the regression level does not automatically imply equivalence
   of closed-loop behaviour;
4. a **redundant** arm, where the joint-space path is not unique for a
   Cartesian task and the metric must be chosen with care
   (`path_ade_ee` for Cartesian tasks, `path_ade_joint` for joint tasks).

The measured answer (see `docs/results.md`): the analytic `Δ_r` and Adam LoRA at
the same rank reach the same *predictions* (gap `< 1e-8` in MSE on a synthetic
problem, and identical closed-loop path ADE within seed noise), while the
analytic solve requires no iteration and returns the exact constrained optimum.

### 8.3 Gravity compensation

The plant is

```
M(q) q̈ + C(q, q̇) q̇ + g(q) + d q̇ + f sgn(q̇) = τ.
```

With the policy outputting a velocity command, the client-side PD loop is

```
τ = k_p (q_des − q) + k_d (q̇_des − q̇) + g(q),
```

and `q_des` comes from integrating the policy's joint-velocity command. The
gravity term uses a recursive Newton-Euler implementation (`openarm/dynamics.py`)
whose output is checked against MuJoCo's `mj_rne` to `1e-13 N m` for random
`(q, q̇, q̈)`. Off the simulator the same function is the only source of the
feed-forward torque, so the cross-check is the reason it is defensible to use it
on hardware.

Steady-state droop without compensation is `g(q)/k_p`; with stiff gains
(`k_p = 8 τ_max`) it is millimetres, with compliant gains (`k_p = 2 τ_max`) it is
centimetres or more. The ablation in `results/openarm/gravity_droop.csv` reports
both, which is why the deployment runtime enables it by default in torque mode.

### 8.4 Why a PD layer and not "an end-to-end torque policy"

Because the hardware interface requires it:

- the OpenArm MuJoCo effort scene is torque-controlled by design;
- ros2_control on the real arm exposes a **position** interface (the vendor
  closes a 750 Hz position loop), so a velocity command must be integrated into
  a position setpoint;
- the linear action head's action is a velocity command, by construction of the
  task family.

The PD layer is therefore a *plant interface*, not an extra learned component.
Using the vendor position gains in the MuJoCo position scene keeps the interface
identical between simulation and hardware.

## 9. Phase 2: from "replacing gradients" to "better initialisation"

The phase-1 claim is narrow and strong: for a **linear** readout, the closed-form
RRR solution is the exact rank-`r` optimum, so it reproduces what gradient LoRA
would converge to, with no iteration.

That claim does **not** transfer automatically to a real VLA, for three reasons:

1. **Where to put the adapter.** State-of-the-art practice applies LoRA to all
   linear layers of the action expert (attention, MLP, adaRMS, action
   projections). OpenVLA-style experiments report that fine-tuning only the last
   layer is far weaker than full-rank LoRA over all layers. A closed form for a
   single final projection therefore cannot reproduce the effect of a
   multi-layer adapter.
2. **The identity is not proved for a deep nonlinear model.** "Linear attention
   ≡ one gradient step" and "ridge ≡ sufficient-statistics readout" are theorems
   about linear models. In a VLA the features are nonlinear, the visual domain
   shift is large, and the action distribution is multimodal (flow matching /
   diffusion). The least-squares-optimal `Δ_r` is optimal *for the linear
   surrogate*, not necessarily on the VLA's pretrained manifold.
3. **Compute reality.** OpenVLA-7B needs ≈7 GB of VRAM at 4-bit inference and
   ≈16.8 GB in bf16 (reported by the OpenVLA project), so the "edge-runnable"
   claim has to be dropped for a real VLA. The pure-CPU OpenArm + linear-head
   path is the deployable baseline.

So phase 2 asks a different, testable question:

> Does a closed-form reduced-rank-regression initialisation make LoRA
> fine-tuning of a VLA more sample-efficient, faster to converge, or better at
> the end, compared with standard zero/Gaussian LoRA initialisation?

### 9.1 The initialiser

For a target linear layer `ℓ` with input activations `H_ℓ` (captured by a hook on
a forward pass over a batch of demonstrations) and a target output change
`R_ℓ`, solve the same ridge problem as phase 1:

```
S_ℓ = H_ℓ^T H_ℓ + λ I,   G_ℓ = R_ℓ^T H_ℓ,   M_ℓ = G_ℓ S_ℓ^{-1/2},
Δ_ℓ = SVD_r(M_ℓ) S_ℓ^{-1/2},   B_ℓ A_ℓ = Δ_ℓ.
```

Two modes are implemented:

- **forward-only** — only the layers whose output target is directly the action
  residual are initialised; no backward pass is used. This is the honest
  "no-backprop" limit.
- **per-layer local linear target** — one backward pass over the demo batch gives
  `∂L/∂Y_ℓ`, and `R_ℓ = −η ∂L/∂Y_ℓ` is a descent-direction target in the layer's
  output space. This *does* use one backward pass, and the study says so: it is
  an initialisation procedure, not a gradient-free adaptation claim.

The step scale `η` and the Gaussian initialiser's scale are both selected on the
*demonstration* loss with the same grid, so neither strategy gets an unfair
tuning advantage.

### 9.2 What would count as a positive result

- lower loss immediately after initialisation (step 0);
- fewer fine-tuning steps to a fixed loss threshold;
- equal or better final loss / held-out action error under the same step budget;
- the effect growing as the demonstration count shrinks.

A negative or inconclusive result is reported as such; the study is a
falsifiable test of the reframing, not a demonstration that the reframing works.

## 10. Additional references

- OpenVLA: Kim, Pertsch, Karamcheti et al. *OpenVLA: An Open-Source
  Vision-Language-Action Model.* CoRL 2024. (Memory figures quoted from the
  project's model card.)
- π0: Black, Brown, Driess et al. *π0: A Vision-Language-Action Flow Model for
  General Robot Control.* 2024.
- Flow matching: Lipman, Chen, Ben-Hamu, Nickel, Le. *Flow Matching for
  Generative Modeling.* ICLR 2023.
- MuJoCo: Todorov, Erez, Tassa. *MuJoCo: A physics engine for model-based
  control.* IROS 2012; `mj_rne` inverse dynamics.
