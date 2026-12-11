# Theory: low-rank action linearization and LoRA rank budgets

This document states and proves the four results that the experiments test. The
setting is deliberately minimal: a **frozen** feature extractor, a **frozen**
canonical action head, one **low-rank linear projection** into the target
embodiment, and one **low-rank additive LoRA residual**.

The central object is the *ideal target map*

$$
M \;=\; \arg\min_{H\in\mathbb R^{n\times d}} \; \mathbb E_{s}\big\|a^\star(s) - H\,\phi(s)\big\|^2 ,
$$

where $\phi(s)\in\mathbb R^d$ is the frozen feature of state $s$ and
$a^\star(s)\in\mathbb R^n$ is the action the target embodiment should execute.
$M$ is estimated from target demonstrations by ridge regression; every constant
in the theorems below is measurable, which is what makes the theory falsifiable
rather than illustrative.

**Notation.** $\sigma_1\ge\sigma_2\ge\dots$ are singular values, $\|\cdot\|_F$
is the Frobenius norm, $\operatorname{rank}(\cdot)$ the matrix rank,
$W_c\in\mathbb R^{m\times d}$ the frozen canonical head ($m=6$ is the dimension
of the end-effector twist), and $n$ is the number of target joints
($n=6$ or $7$).

---

## 0. The hypothesis class

The adapters are

$$
P = UV^\top \in \mathbb R^{n\times m},\qquad \operatorname{rank}(P)\le r_p,
\qquad
BA\in\mathbb R^{n\times d},\qquad \operatorname{rank}(BA)\le r_l,
$$

and the adapted policy is

$$
\boxed{\;\hat a(s) \;=\; P\,W_c\,\phi(s) \;+\; B A\,\phi(s)\;}
\qquad\Longleftrightarrow\qquad
\hat h \;=\; P W_c + BA .
$$

$P$ is initialised from the truncated SVD of $J^\dagger(q_{\text{home}})$, the
target arm's inverse Jacobian at its home configuration; $B$ is initialised to
zero, so the adapted policy starts exactly at the analytic projection.

The class is

$$
\mathcal H(r_p,r_l)=\Big\{\,PW_c+BA \;:\; \operatorname{rank}(P)\le r_p,\;
\operatorname{rank}(BA)\le r_l\,\Big\}.
$$

---

## 1. Rank subadditivity and the rank-budget lower bound

**Lemma 1.** *Every $h\in\mathcal H(r_p,r_l)$ satisfies
$\operatorname{rank}(h)\le r_p+r_l$.*

*Proof.* $\operatorname{rank}(X+Y)\le \operatorname{rank}(X)+\operatorname{rank}(Y)$
and $\operatorname{rank}(PW_c)\le \operatorname{rank}(P)\le r_p$. $\square$

**Theorem 1 (rank-budget lower bound).** *For every $M\in\mathbb R^{n\times d}$,*

$$
\min_{h\in\mathcal H(r_p,r_l)} \|M-h\|_F^2
\;\ge\; \sum_{i>r_p+r_l}\sigma_i(M)^2 .
$$

*Proof.* By Lemma 1, $\mathcal H\subseteq\{h:\operatorname{rank}(h)\le r_p+r_l\}$.
The Eckart–Young–Mirsky theorem gives the minimum over that superset, and
minimising over a superset can only decrease the value. $\square$

**Consequence.** The *sum* $r_p+r_l$ is a hard budget: no split of a budget $k$
can beat the tail $\sum_{i>k}\sigma_i(M)^2$. This is the "no free lunch" side of
the story and it is directly testable (Figure `fig_rank_budget.png`).

---

## 2. When the budget is the whole story

**Theorem 2 (exact collapse).** *If $d=m$ and $W_c=I_d$, then*

$$
\min_{h\in\mathcal H(r_p,r_l)} \|M-h\|_F^2
\;=\; \sum_{i>r_p+r_l}\sigma_i(M)^2 ,
$$

*and the minimum is attained by splitting the SVD of $M$: the top $r_p$
components go into $P$, the next $r_l$ into $BA$.*

*Proof.* Let $M=\sum_i \sigma_i u_i v_i^\top$. Take
$P=\sum_{i\le r_p}\sigma_i u_i v_i^\top$ and
$BA=\sum_{r_p<i\le r_p+r_l}\sigma_i u_i v_i^\top$. Then $h=P+BA$ is the
rank-$(r_p+r_l)$ truncation, whose error is the stated tail. Combined with
Theorem 1, the bound is tight. $\square$

So in the *unbottlenecked* case the frontier is invariant along the diagonal
$r_p+r_l=\text{const}$: any split of the budget is equally good. Our model has
$m=6\ll d=65$, so Theorem 2 is the idealisation; the next theorem quantifies the
gap and predicts the empirically observed *floor*.

---

## 3. The canonical bottleneck and the irreducible LoRA floor

Assume now only that $W_c$ has full row rank $m\le d$. Let

$$
Q \;=\; W_c^\top (W_cW_c^\top)^{-1} W_c
$$

be the orthogonal projector onto $\operatorname{row}(W_c)$, and define the
*canonical-coordinate embodiment operator*

$$
N \;=\; M\,W_c^\top (W_cW_c^\top)^{-1}\;\in\;\mathbb R^{n\times m}.
$$

$N$ is the least-squares map from the canonical action $z$ to the target action;
it is exactly the state-averaged embodiment operator expressed in the canonical
basis.

**Lemma 2 (orthogonal decomposition).** *For every $P$,*

$$
M-PW_c \;=\; \underbrace{M(I-Q)}_{\text{rows}\perp\,\operatorname{row}(W_c)}
\;+\;\underbrace{(N-P)W_c}_{\text{rows}\subseteq\,\operatorname{row}(W_c)},
$$

*and the two terms are orthogonal in the Frobenius inner product. Hence*

$$
\|M-PW_c\|_F^2 \;=\; \|M(I-Q)\|_F^2 \;+\; \|(N-P)W_c\|_F^2 .
$$

*Proof.* $M Q = N W_c$ by definition of $N$, so
$M-PW_c=M(I-Q)+(N-P)W_c$. The row space of $M(I-Q)$ lies in
$\operatorname{row}(W_c)^\perp$ while that of $(N-P)W_c$ lies in
$\operatorname{row}(W_c)$; orthogonal subspaces give a zero Frobenius inner
product. $\square$

**Theorem 3 (projection bound).** *Let $L$ be any factor with
$W_cW_c^\top=LL^\top$ (e.g. the Cholesky factor). Then*

$$
\sigma_{\min}(L)^2\sum_{i>r_p}\sigma_i(N)^2
\;\le\;
\min_{\operatorname{rank}P\le r_p}\|M-PW_c\|_F^2 \;-\;\|M(I-Q)\|_F^2
\;\le\;
\sigma_{\max}(L)^2\sum_{i>r_p}\sigma_i(N)^2 .
$$

*Proof.* By Lemma 2 the problem reduces to
$\min_P\|(N-P)L\|_F^2$. Since $\sigma_{\min}(L)\|N-P\|_F\le\|(N-P)L\|_F\le
\sigma_{\max}(L)\|N-P\|_F$ and Eckart–Young gives
$\min_{\operatorname{rank}P\le r_p}\|N-P\|_F^2=\sum_{i>r_p}\sigma_i(N)^2$,
the claim follows. $\square$

The term $\|M(I-Q)\|_F^2$ is **invisible to the projection**: no $P$, of any
rank, can represent it, because $PW_c$ always has its rows inside
$\operatorname{row}(W_c)$.

**Theorem 4 (irreducible LoRA floor).** *For every $r_p$ and every $r_l$,*

$$
\min_{h\in\mathcal H(r_p,r_l)}\|M-h\|_F^2
\;\ge\;
\sum_{i>r_l}\sigma_i\big(M(I-Q)\big)^2 ,
$$

*and the bound is attained in the limit $r_p\to\infty$:*

$$
\lim_{r_p\to\infty}\min_{h\in\mathcal H(r_p,r_l)}\|M-h\|_F^2
\;=\;
\sum_{i>r_l}\sigma_i\big(M(I-Q)\big)^2 .
$$

*Proof.* For fixed $P$, the optimal rank-$r_l$ residual is the truncated SVD of
$M-PW_c$, giving $\sum_{i>r_l}\sigma_i(M-PW_c)^2$. This is non-increasing in
$r_p$ (a larger admissible set), so it is bounded below by its limit. As
$r_p\to\infty$, $P$ can match $N$ exactly on $\operatorname{row}(W_c)$
(take $r_p\ge m$), leaving $M(I-Q)$; the limit value follows. $\square$

**Consequence (the paper's main qualitative prediction).** The frontier in
$(r_p,r_l)$ is *not* a pure diagonal. Beyond the rank of the canonical
bottleneck ($r_p\ge m=6$), extra projection rank buys **nothing**, and a
strictly positive LoRA rank is needed whenever
$\operatorname{rank}(M(I-Q))>r_l$. In our experiments
$\|M(I-Q)\|_F^2/\|M\|_F^2$ is reported explicitly: it is the fraction of the
embodiment gap that lives *outside* the 6-dimensional canonical action and
therefore must be paid for in LoRA rank.

**Interpretation.** $z=W_c\phi$ is a 6-number summary of the state. The target
action depends on the state through the full Jacobian $J^\dagger(q)$, which is
*not* a function of $z$ alone. Whatever part of $J^\dagger(q)$ is not a function
of the canonical command is information-theoretically unreachable by any
projection of $z$; LoRA, which sees the full feature $\phi$, is the only route.

---

## 4. Data-weighted norms (why the experiment matches the theorem)

The theorems use the parameter-space Frobenius norm. The experiment measures a
per-dimension RMSE on held-out states. Let
$\Sigma=\mathbb E[\phi\phi^\top]$ and $\Sigma=LL^\top$. Then

$$
\mathbb E\big\|(M-h)\phi\big\|^2
=\operatorname{tr}\big((M-h)\Sigma(M-h)^\top\big)
=\big\|(M-h)L\big\|_F^2 .
$$

Because the class is closed under right multiplication by $L$
($(PW_c+BA)L=P(W_cL)+(BA)L$, and both rank constraints are preserved), **every
theorem above holds verbatim after the substitution**

$$
M\;\leftarrow\;ML,\qquad W_c\;\leftarrow\;W_cL .
$$

This is implemented by `theory.bounds.whiten` and is the reason the reported
"predicted RMSE" and the measured RMSE are on the same scale
($\sqrt{\text{error}/n}$). Without it the comparison would be off by the
spectrum of the feature covariance, which in a trained transformer is far from
isotropic.

---

## 5. Generalisation: why the ranks cannot simply be made large

**Theorem 5 (Rademacher bound).** *Assume $\|\phi(s)\|\le B$ and the squared
loss is bounded by $L$. Let $\mathcal H_B=\{h\in\mathcal H(r_p,r_l):
\|h\|_F\le B_h\}$. For $n$ i.i.d. samples, with probability at least
$1-\delta$,*

$$
R(h)\;\le\;\widehat R(h)\;+\;4L\,\mathfrak R_n(\mathcal H_B)
\;+\;L\sqrt{\frac{\log(1/\delta)}{2n}},
\qquad
\mathfrak R_n(\mathcal H_B)\;\le\;\frac{B\,B_h}{\sqrt n}.
$$

*Proof sketch.* The standard Rademacher bound gives the first two terms. For the
second, write
$\mathfrak R_n=\mathbb E\sup_{\|h\|_F\le B_h}\langle h,\frac1n\sum_i\epsilon_i\phi_i\rangle_F
\le B_h\,\mathbb E\|\frac1n\sum_i\epsilon_i\phi_i\|_F
\le B_h\sqrt{\mathbb E\|\cdot\|_F^2}
\le B_h B/\sqrt n$,
using Cauchy–Schwarz, Jensen and $\mathbb E\epsilon_i\epsilon_j=\delta_{ij}$.
Finally $\|PW_c+BA\|_F\le\|P\|_F\|W_c\|_2+\|BA\|_F$. $\square$

**Corollary 5.1.** With $\|P\|_F^2\lesssim r_p$ and $\|BA\|_F^2\lesssim r_l$
(the norms of an adapter that uses all of its rank),

$$
R(r_p,r_l)\;\lesssim\;
\underbrace{\sum_{i>r_l}\sigma_i\big(M(I-Q)\big)^2}_{\text{approximation floor}}
+\underbrace{\sum_{r_l<i\le r_p+r_l}\sigma_i(M)^2}_{\text{rank-budget tail}}
+\;C\,\sqrt{\frac{r_p(m+n)+r_l(d+n)}{n}} .
$$

The last term is the *estimation* cost: every extra unit of rank must be paid
for with samples. This is why the optimal allocation is interior and why
adaptation is data-limited at fixed rank.

**Corollary 5.2 (rank is cheaper in action space).** The parameter cost of one
unit of projection rank is $m+n$; one unit of head-LoRA rank costs $d+n$. With
$m=6$, $d=65$, $n=7$ the ratio is $71/13\approx 5.5$. Since both ranks reduce
the approximation error through tails of comparable magnitude, the bound is
minimised by **spending rank on $P$ first**, then using LoRA only for the
residual that the canonical bottleneck cannot see. This is the quantitative
version of the paper's thesis.

---

## 6. Testable predictions

| # | Prediction | Where it is tested |
|---|---|---|
| P1 | Action error is non-increasing in $r_p$ and $r_l$, and never below $\sum_{i>r_p+r_l}\sigma_i(M)^2$ | `tests/test_theory.py`, `fig_theory_scatter.png` |
| P2 | Without the canonical bottleneck the frontier collapses onto $r_p+r_l=\text{const}$; with it, the collapse is only approximate | `fig_rank_budget.png` |
| P3 | A strictly positive LoRA rank is required even at $r_p=r_p^{\max}$ (positive floor) | `fig_min_lora.png`, `theory.json: floor` |
| P4 | The minimal $r_l$ decreases with $r_p$ and saturates at $r_p=m$ | `fig_min_lora.png` |
| P5 | At fixed rank, more target demonstrations reduce the error as $n^{-1/2}$ | not run by default; `--set data.n_target=...` reproduces it |
| P6 | The measured `rho` on the real OpenArm description is in the same regime as on the analytic source arm | `results/theory_compare.json`, `fig_compare.png` |
| P7 | Replacing the analytic Jacobian with the OpenArm MuJoCo Jacobian does not break the closed-loop analytic projection | `results/baseline.json` |

**What would falsify the thesis.** If success were already maximal at
$(r_p=6,r_l=0)$ — i.e. if the analytic projection alone solved the transfer —
then $M(I-Q)\approx 0$ and the state-dependence story would be empty. If instead
the frontier were flat in $r_p$ for all $r_l$, the projection would be doing no
work at all. The experiments report both, and the report is generated from the
raw numbers, not hand-written.

---

## 7. Assumptions and honest caveats

1. **Linear realizability.** $M$ is the best *linear* map; any nonlinear
   component of the ideal policy is a bias term not covered by Theorems 1–4.
   We report the ridge fit's residual so the reader can judge how much of the
   action variance is linear in $\phi$.
2. **Head-only LoRA.** The exact rank-budget statements concern the additive
   head residual. Block-level LoRA changes $\phi$ itself and is therefore
   outside the linear class; it is evaluated separately as a practical
   extension, not as a test of the theorem.
3. **i.i.d. samples.** Consecutive steps of one episode are correlated, so the
   effective sample size is smaller than the number of rows and the bound in
   Theorem 5 is optimistic. All comparisons are therefore *relative* (between
   cells with the same data), not absolute guarantees.
4. **Action error ≠ success.** The theory bounds action error; success is a
   threshold function of the closed-loop trajectory. The connection is measured
   empirically (`fig_theory_scatter.png`), not assumed.
5. **Frozen trunk.** The theory is about adaptation *given* a frozen feature
   map. It says nothing about how much a different pretraining would help.

---

## 8. The bottleneck diagnostic `rho` on a real embodiment

Theorems 3 and 4 are stated in terms of a single scalar that is measurable
before any adaptation:

$$
\boxed{\;\rho \;=\; \frac{\|M(I-Q)\|_F^2}{\|M\|_F^2}\;\in[0,1]\;}
$$

$\rho$ is the fraction of the ideal target map that lives **outside**
$\operatorname{row}(W_c)$ and is therefore invisible to *every* projection
$P$, of any rank. It is the quantity that decides which experiment is worth
running:

* $\rho\approx 0$: the projection can absorb the embodiment gap; the frontier
  is about parameter efficiency and small $r_l$ is expected to suffice;
* $\rho$ large: the canonical action is the bottleneck; the frontier is dominated
  by the irreducible LoRA floor, so large-$r_l$ cells are the informative ones;
* the predicted RMSE floor at $r_p\to\infty$ is
  $\sqrt{\sum_{i>r_l}\sigma_i(M(I-Q))^2 / n}$, which can be compared directly
  with measured action RMSE.

The OpenArm experiment instantiates $M$ from the frozen trunk's features on the
**OpenArm v2 MuJoCo digital twin** (real joint limits, inertias, collision
geometry, actuator force limits, official Cell camera) and compares $\rho$ with
the one measured on the analytic source arm. This is the test of whether the
original "the 6-D canonical action cannot carry the map" finding is a property
of the embodiment or an artifact of idealised kinematics. The values are written
to `results/theory.json` (`rho`, `spectrum`, `floor`) and
`results/theory_compare.json`; the decision rule that maps $\rho$ to a grid is
implemented in `lowrank_vla.analyze.recommend_cells` and reported in
`results/REPORT.md`.
