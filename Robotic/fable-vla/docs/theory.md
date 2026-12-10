# The theory behind FABLE

This document derives, in full, the four statements the scheduler relies on. All of them
are algebraic; nothing here depends on the data distribution beyond the moments that the
trainer accumulates.

Notation. A task `t` gives a distribution `D_t` over frozen features `h ∈ R^d` and
action-chunk targets `y ∈ R^m`. A linear decoder has weights `W ∈ R^{m×d}` and loss

```
L_t(W) = E_{h~D_t} || W h - y ||^2 .
```

`Sigma_t = E[h h^T] ∈ R^{d×d}` and `mu_t = E[h]` are the second and first moments.
A task `t` is *registered* when the trainer freezes:

| symbol        | shape    | computed from              | cost            |
|---------------|----------|----------------------------|-----------------|
| `W_ref^(t)`   | `m × d`  | the adapter at end of task | `O(md)`         |
| `Sigma_t`     | `d × d`  | streaming `E[h h^T]`       | `O(d²)`         |
| `G_t`         | `m × d`  | see Theorem 1               | `O(md)`         |

No sample of task `t` is retained: the summary is `O(d² + md)` regardless of how many
steps were trained.

---

## 1. Theorem 1 — the forgetting identity is exact

> **Theorem 1.** For any two weight matrices `W, W_ref`,
> ```
> L_t(W) - L_t(W_ref) = tr(D Sigma_t D^T) + 2 tr(D G_t^T),      D := W - W_ref,
> G_t := Sigma_t W_ref^T - E[h y^T].
> ```

*Proof.* Write `y = W_ref h + r` with `r := W_ref h - y`. Then

```
L_t(W) - L_t(W_ref)
  = E[ ||(W_ref + D) h - y||^2 - ||W_ref h - y||^2 ]
  = E[ 2 <r, D h> + ||D h||^2 ]
  = 2 E[ h^T D^T r ] + E[ h^T D^T D h ]
  = 2 tr( D E[h r^T] ) + tr( D Sigma_t D^T ).
```

And `E[h r^T] = E[h (W_ref h - y)^T] = Sigma_t W_ref^T - E[h y^T] = G_t`. ∎

Two consequences matter operationally.

* **The cross term is not optional.** `G_t` is the normal-equation residual of the
  registered skill. If `W_ref` had been fitted to stationarity, `G_t = 0` and the
  classical quadratic bound would be exact; a LoRA adapter that stopped early has
  `G_t ≠ 0`, and dropping it makes the estimate an *under*-estimate of forgetting.
  The ledger therefore stores `G_t` and keeps the term.
* **`G_t` is not the gradient of anything in `W`.** It enters the identity linearly, so
  it is a *constant* shift of the forgetting surface. That is why anchoring (§5) can use
  `2(D Sigma_t + G_t)` as the exact gradient of `F_t`.

### Corollary 1 (the familiar quadratic form)

If `W_ref` solves the normal equations of task `t`, then `G_t = 0` and

```
L_t(W) - L_t(W_ref) = || D Sigma_t^{1/2} ||_F^2 .
```

This is the quantity the continual-learning literature calls *catastrophic forgetting*;
Theorem 1 says it can be evaluated for any future `W` without a replay buffer.

### What a truncated sketch costs

If only the top-`k` eigenpairs of `Sigma_t` are kept, i.e. `Sigma_k = U_k Λ_k U_k^T`,
then

```
|| D Sigma^{1/2} ||_F^2
   = || D Sigma_k^{1/2} ||_F^2 + tr(D (Sigma - Sigma_k) D^T)
   <= || D Sigma_k^{1/2} ||_F^2 + m_k ||D||_2^2,        m_k := tr(Sigma) - tr(Sigma_k).
```

`CovarianceSketch` reports `residual_mass = m_k`, so the bound stays valid at any `k`.
With `k = d` (the default for a small action head) the sketch is exact.

---

## 2. Theorem 2 — forgetting grows with rank, and saturates

Write `Sigma_t = U Λ U^T` with eigenvalues `λ_1 ≥ λ_2 ≥ … ≥ 0`.

> **Theorem 2.** Let the update `D` have rank `r`. Then
> ```
> || D Sigma^{1/2} ||_F^2
>    <= sigma_max(D)^2 * sum_{i=1}^{min(k,r)} λ_i  +  m_k sigma_max(D)^2
> ```
> for every `k`, where `m_k = tr(Sigma) - sum_{i<=k} λ_i`.

*Proof.* `||D Sigma^{1/2}||_F^2 = sum_{i} λ_i ||D u_i||^2` with `u_i` the eigenvectors of
`Sigma`. Since `D` has rank `r`, its row space `V` has dimension `r`, so
`||D u_i||^2 = ||D P_V u_i||^2 <= sigma_max(D)^2 cos^2 θ_i`, where `θ_i` is the
principal angle between `V` and `u_i`. Summing the retained part and bounding the tail
with `||D u_i||^2 <= sigma_max(D)^2` gives the claim, using
`sum_{i<=k} cos^2θ_i <= min(k, r)` (rows of `U_k^T P_V` are of norm ≤ 1 and have rank
≤ `min(k,r)`). ∎

The bound's rank factor is the function implemented as `lo_rank_factor`:

```
phi(r) = ( sum_{i<=min(k,r)} λ_i ) / tr(Sigma) ,
```

which is **monotone non-decreasing in `r` and constant for `r ≥ k`**. This is the precise
sense in which "forgetting grows with rank": allowing a rank-`r` update buys at most
`phi(r)` of the old task's spectral mass, and once `r` reaches the old task's effective
rank there is nothing left to buy.

Two things the rank alone does *not* capture, and FABLE therefore tracks explicitly:

* **Alignment.** `cos^2 θ_i` is the term that decides whether a rank-1 update is harmless
  (update direction orthogonal to the old task) or catastrophic (aligned with `u_1`).
  `update_geometry()` reports the energy fraction on the old subspace and the principal
  angles; `docs/experiments.md` shows the measured correlation with forgetting.
* **Step norm.** A rank-1 step with a large `sigma_max` can destroy more than a rank-8
  step with a small one, because the bound is quadratic in `sigma_max`. This is exactly
  why the gate is a *budget* and not a rank rule.

---

## 3. Theorem 3 — the finite-time (`T²`) accumulation

A stream applies increments `D = Δ_1 + … + Δ_T`. Then

```
|| D Sigma^{1/2} ||_F  <=  sum_j || Δ_j Sigma^{1/2} ||_F
                       <=  sqrt( T * sum_j || Δ_j Sigma^{1/2} ||_F^2 ),
```

so `F_t <= T * sum_j ||Δ_j Sigma^{1/2}||_F^2`. The second inequality is
Cauchy–Schwarz; when the per-step terms are comparable it produces the `T²` profile of
the finite-time linear-regression analysis, i.e. forgetting accumulates quadratically in
the number of updates rather than linearly.

FABLE uses the two sides of this inequality for two different purposes:

* **the left-hand side** is evaluated *exactly* by the ledger (Theorem 1), and is what the
  certificate bounds;
* **the right-hand side** explains why per-step admission control is the right lever:
  shrinking a step, or skipping it, removes a whole quadratic term.

The motivating result in the literature — a finite-time forgetting bound of the shape
`T² · min{1/k, d/k}` for sequential linear regression (Evron et al.) — has the same two
ingredients: a quadratic-in-`T` accumulation and a rank/dimension factor. We do not
re-derive that bound, and we do not claim its constants; Theorem 2 is the layer-wise
statement that replaces it, and every quantity in it is computable online from the
registered moments.

---

## 4. From an identity to a certificate

At the end of task `t` the ledger opens a budget

```
eps_t = budget_frac * max(L_t(W_ref^(t)), budget_floor).
```

Every candidate update is evaluated with Theorem 1 for **all** registered tasks; the
optimiser may commit only if

```
F_t(W + dW) <= eps_t     for every registered t.
```

Since the ledger's value is the exact change in the task loss (Theorem 1), the following
holds by induction over the steps of the stream, up to floating point:

> **Certificate.** At any point of the stream, for every registered task `t` that the
> gate admitted updates for,
> ```
> L_t(W_now) <= L_t(W_ref^(t)) + eps_t = (1 + budget_frac) * L_t(W_ref^(t)).
> ```

`budget_frac` is therefore a *declared* stability/plasticity knob, not a hidden
hyper-parameter: `budget_frac = 0` freezes the decoder, `budget_frac = ∞` recovers naive
fine-tuning. The benchmark sweeps it and reports the whole frontier.

Two honest qualifications:

1. `L_t` is the loss of the adapted linear layer on the *task-`t` feature distribution*.
   It is not closed-loop task success. The certificate constrains the regression loss;
   success rates are measured separately and can move non-monotonically with it.
2. The moments are empirical. With `n` samples and `d` features, `Sigma_t` is estimated
   with error `O(sqrt(d/n))` in operator norm, and the identity holds on the *empirical*
   distribution. With `n = 512` and `d = 129` (the default) the gap to held-out data is
   small but visible; `fable validate-theory` measures it and `docs/experiments.md`
   reports it.

---

## 5. Anchoring is the gradient of the bound

The scheduler also needs a *repair* action for when the budget is being consumed too
fast. Differentiating the bounded quantity per task and layer,

```
d/dW  F_t = d/dW [ tr(D Sigma_t D^T) + 2 tr(D G_t^T) ]
           = 2 (D Sigma_t + G_t).
```

So a single matmul pair gives the exact descent direction of the thing the gate
protects. FABLE adds it to the task gradient with a *relative* weight
`lam * ||g_task|| / ||g_anchor||`, so the anchor strength does not depend on the scale of
the loss or of the adapter.

Cost: two `m×d` matmuls per (task, layer) per anchored step. Compare with EWC, which
stores a Fisher matrix of the same size as the adapter and needs a full extra backward
pass per task, or with replay, which stores data.

The anchor and the bound are complementary: the gate *rejects* drift that would violate
the budget, the anchor *redirects* drift into directions the bound charges least.

---

## 6. Rank throttling

The optimiser proposes a step `dW` (Adam in weight space). For a ladder of ranks
`r_1 > r_2 > … > r_k` it forms the Eckart–Young truncations

```
dW_r = argmin_{rank(M) <= r} ||M - dW||_F ,
```

evaluates Theorem 1 for `W + dW_r`, and commits the first one that fits every budget. If
none fits, it retries with a scaled step `{0.5, 0.25, 0.1} × dW_{r_k}` before skipping.
The truncation error obeys

```
|| dW - dW_r ||_F^2 = sum_{j>r} sigma_j(dW)^2 ,
```

which is exactly the spectral tail that the rank bound (Theorem 2) charges; throttling is
therefore "spending the budget on the directions that matter for the new task".

The accumulated adapter is projected back onto the current rank cap after every committed
step, so the cap — which the rank controller may lower at any time — is a hard constraint
on `rank(D)`, not a soft preference.

---

## 7. What is not proven

* **Closed-loop success.** The certificate is about the decoder's regression loss on each
  task's feature distribution. Task success in the simulator is measured, not bounded.
* **Nonlinear decoders.** If more than the final layer is adapted (`lora_scope: head`),
  the adapted layer's input distribution drifts and the exactness of Theorem 1 degrades;
  the ledger still runs (on moments frozen at task end) but it becomes a heuristic.
  The default configuration is `lora_scope: last`, where the identity is exact.
* **Population vs empirical moments.** See qualification 2 in §4.
* **The optimizer is not the theory.** Adam's moments, weight decay and the projected
  rank cap all live outside the algebra; the certificate constrains the *applied* weight
  change, which is why the optimiser is written to materialise the step before
  committing it.

---

## References

* Evron, I., Moroshko, E., Ward, R., Srebro, N., & Soudry, D. (2022). How catastrophic can catastrophic forgetting be in linear regression? Proceedings of the 35th Conference on Learning Theory (COLT), PMLR 178: 4028–4079. arXiv: 2205.09588
* Hu et al. *LoRA: Low-rank adaptation of large language models.* (the low-rank update
  parameterisation).
* Zhu et al. / Wang et al. on the rank–forgetting relationship and the subspace geometry
  of forgetting (motivates Theorem 2 and the principal-angle diagnostics).
* Kirkpatrick et al. *Elastic weight consolidation* (the regularised baseline).
* Brohan et al. *RT-2*, Kim et al. *OpenVLA*, and the Lifelong-VLA / CORAL / PhaseLoRA
  line (the application setting).

---

# v0.2: from the exact identity to a deployment certificate

The derivations above are the *research* statement: exact, given the registered moments.
A deployed robot does not have the registered moments — it has samples that drift. The
deployment certificate is the same identity plus two additions, and it is worth being
precise about what changes.

## Sketch gap: the identity becomes an interval, not a heuristic

Storing `Σ_t` exactly costs `8d²` bytes (128 MiB at `d = 4096`). Instead we store the
top-`k` eigenpairs `U, λ` **and the exact trace** `tr Σ_t`. Then

```
pred_t   = tr(D U Λ Uᵀ Dᵀ) + 2 tr(D G_tᵀ)                  exact on the retained subspace
residual = ‖D‖₂² · (tr Σ_t − Σ_i λ_i)                        valid: Σ − UΛUᵀ is PSD, trace bounded
upper_t  = pred_t + residual + |2 tr(D G_tᵀ)|                valid even with the sign dropped
gap_t    = upper_t − pred_t                                  reported per task, per decision
```

The residual term is *exact in the trace*, so the discarded mass cannot hide; `gap_t` is
an explicit width. A sketch buys memory at the cost of a reported interval, not at the
cost of soundness. At `d = 4096, k = 64` the certificate is 4.0 MiB/task measured
(0.5 MiB sketch + two `m×d` matrices), against 128 MiB for the dense covariance.

## Distribution shift: the identity is exact for the *registered* distribution

`G_t` and `Σ_t` come from the demonstrations at registration. In deployment the head's
inputs drift, so the analytic prediction has an error

```
residual_r = measured ΔL_t − predicted ΔL_t
```

measured on labelled deployment samples (the same `(h, y)` buffer the adapter trains
from). The **adaptive conformal** update (Gibbs & Candès 2021) maintains a quantile of
that error:

```
q ← q + γ · (1{residual_r > q} − α),        bound_t = pred_t + q
```

* the guarantee is **long-run coverage** `≥ 1 − α` over the deployment stream, under
  approximately exchangeable residuals — not per-update validity, and not a theorem
  under adversarial drift;
* before `min_residuals` measurements exist, the gate uses `upper_t` (mode `bound`)
  rather than pretending `q = 0` is calibrated;
* coverage is recorded every update and a sustained shortfall invalidates the
  certificate, which stops adaptation (the robot keeps running the last adapter).

## What is still not proven

* The identity is a statement about **one linear layer** with frozen features. The
  deployment adapts exactly that layer and rejects multi-layer adaptation rather than
  approximating it.
* It bounds **regression loss**, not task success. Success is measured separately.
* The drift monitor (`Σ`, mean, principal angles, CUSUM) is a detector, not a bound;
  label drift is unobservable without fresh labels and is only absorbed by the
  conformal quantile.
* ACI's coverage claim needs exchangeability; abrupt covariate shift makes the quantile
  chase the error with a lag. The invalidation rule is the safety net, not a proof.
