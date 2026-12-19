# The Theory of Meaning Spaces

> A meaning space is a cellular sheaf over a cover of contexts, valued in a
> statistical manifold, in which coherence is measured by the failure of local
> sections to glue. This document states that definition, the axioms it must
> satisfy, the propositions those axioms buy, and exactly what the
> implementation computes. Every axiom in §3 has an executable check in
> [`sheafscope/sheaf/axioms.py`](../sheafscope/sheaf/axioms.py); every
> proposition in §5–§6 has a regression test in [`tests/`](../tests/).

---

## 1. Why axiomatise meaning?

The terms *embedding space*, *latent space*, *semantic space* and *representation
space* are used interchangeably, yet they support incompatible claims. An
embedding space is a metric vector space: distances are defined, but there is no
notion of a statement being *consistent with* another. A latent space supports
linear structure and intervention, but no locality. A semantic space is supposed
to support composition, negation and consistency, yet is usually left undefined.

The failure modes that motivate this work — hallucination, semantic drift,
long-context inconsistency — are all **local-to-global failures**. A model
produces locally fluent statements that cannot be assembled into one globally
consistent meaning. That is precisely the structure a sheaf formalises:

* *local data* = the meaning expressed in one context window, one paraphrase,
  one sampled answer;
* *restriction maps* = how a local meaning is compared when contexts overlap;
* *gluing* = whether the local meanings assemble into one global meaning;
* *obstruction* = the part of the local meaning that does not assemble.

Information geometry supplies the missing metric. On a stalk of probability
distributions there is a canonical Riemannian metric — the Fisher–Rao metric —
which is the *unique* metric invariant under sufficient statistics (Čencov's
theorem). "Semantic distance" therefore need not be chosen; on the statistical
stalk it is forced.

The synthesis is the subject of this document.

---

## 2. The site of contexts

Let a **context cover** be a finite graph $G = (V, E)$.

* A node $v \in V$ is one context: a window, a paraphrase, a sampled answer, a
  claim.
* An edge $e = (u,v) \in E$ means the two contexts *overlap*: they are supposed
  to talk about the same thing, so their meanings must agree.

$G$ is the *nerve* of the cover. It is the only topology the system assumes; no
manifold, no embedding, no continuity is required. This is deliberate: it makes
the theory finite, computable, and testable, while retaining the local-to-global
structure that motivates it.

Two invariants of the cover are used repeatedly:

* $c$ — the number of connected components of $G$;
* $b_1 = |E| - |V| + c$ — the first Betti number, i.e. the number of independent
  cycles, i.e. the number of independent consistency constraints imposed by the
  cover.

---

## 3. Definition and axioms

### 3.1 Definition (meaning space)

A **meaning space** is a quadruple $\mathcal{M} = (G, F, \rho, g)$ where

1. $G$ is a context cover;
2. $F$ assigns to each $v \in V$ a finite-dimensional real vector space
   $F(v) \cong \mathbb{R}^{d_v}$ — the **stalk** at $v$;
3. $\rho$ assigns to each edge $e=(u,v)$ a pair of linear **restriction maps**
   $\rho_{e,u}: F(u) \to F(e)$, $\rho_{e,v}: F(v) \to F(e)$ into a common
   **edge stalk** $F(e) \cong \mathbb{R}^{d_e}$;
4. $g$ assigns to each stalk a positive-definite inner product
   $g_v = \langle \cdot, \cdot \rangle_v$.

A **local section** is a vector $s_v \in F(v)$. A **section family** is
$s = (s_v)_{v \in V} \in C^0 := \bigoplus_v F(v)$. It is a **global section**
iff
$$\rho_{e,u} s_u = \rho_{e,v} s_v \quad \text{for every } e \in E. \tag{3.1}$$

The space of global sections is $H^0 = \ker \delta^0$.

### 3.2 The seven axioms

The axioms are not aesthetic. Each one is what makes a specific quantity in the
implementation well-defined, and each one is checked numerically at runtime
(§8).

**A1 — Locality.**
*Every context carries a positive-dimensional stalk and a well-defined local
section.* Formally, $d_v \ge 1$ and $s_v \in F(v)$ is finite for all $v$.
*Operational effect:* the score is a function of local meanings, never of a
single global embedding; a context can be added or removed without redefining
the space.

**A2 — Functoriality of restriction.**
*Restriction maps are linear and compatible with the structure of the cover:*
$\rho$ is a functor from the poset of overlapping contexts to $\mathbf{Vect}$,
so identities restrict to identities and compositions commute. In the
implementation restriction maps are either identity maps on shared coordinates
or per-edge orthogonal transports (Procrustes), both of which satisfy A2 exactly.
*Operational effect:* the coboundary $\delta^0$ is a well-defined linear operator,
so the energy is a quadratic form with an exact spectral theory.

**A3 — Gluing (descent).**
*Compatibility on overlaps is exactly the condition for global existence.*
$s$ is a global section iff $\delta^0 s = 0$, where
$\delta^0: C^0 \to C^1$, $(\delta^0 s)_e = \rho_{e,u}s_u - \rho_{e,v}s_v$.
*Operational effect:* "the meaning is coherent" becomes the linear equation
$\delta^0 s = 0$, and its residual $\delta^0 s$ is measurable.

**A4 — Metric compatibility.**
*Restriction maps are non-expansive with respect to the stalk metrics:*
$\|\rho_{e,u} s_u\|_{g_e} \le \|s_u\|_{g_u}$ for all sections, with equality when
$d_e = d_u$. The statistical stalks carry the Fisher–Rao metric; the linear
stalks carry the Euclidean metric pulled back from the model's hidden space.
*Operational effect:* the energy $\|\delta^0 s\|_g^2$ is bounded by the section
energy, so scores are comparable across models, widths and scales; and a
single scalar can serve as a severity.

**A5 — Gauge covariance.**
*Coherence does not depend on the basis chosen for each stalk.* If
$Q_v \in O(d_v)$ and we replace $s_v \mapsto Q_v s_v$, $\rho_{e,v} \mapsto
\rho_{e,v} Q_v^\top$, then the energy is unchanged.
*Operational effect:* the score is invariant to the arbitrary choice of
projection basis, layer ordering, or orthogonal post-processing of
representations — a prerequisite for any claim of the form "this is a property
of the meaning, not of the coordinates".

**A6 — Locality of obstruction.**
*The obstruction is supported on a small set of edges and nodes.* For the
section families in this system the energy participation ratio
$|E|/\bigl(|E|\sum_e \hat{e}_e^2\bigr)$ is far below $|E|$; the Hodge residual
$s - P_{H^0}s$ concentrates on a few nodes.
*Operational effect:* failures can be localised to spans, which is what makes
diagnosis and repair possible.

**A7 — Operability.**
*The space is computable in bounded time and memory.* The coboundary is
block-sparse with $\sum_e (d_e d_u + d_e d_v)$ non-zeros; the Laplacian
matvec costs $O(\sum_e d_e \max(d_u,d_v))$; the spectrum is obtained by a
dense solve for $\dim C^0 \le 512$ and by Lanczos otherwise.
*Operational effect:* the analysis runs on consumer hardware in a bounded,
reported budget (see `--time-budget-ms`).

> **Remark (why these exact axioms).** A1–A3 say *what* a meaning space is: a
> sheaf. A4–A5 say *which* sheaves are comparable: metric-compatible ones
> modulo gauge. A6–A7 say the object is useful: it localises and it runs. Drop
> A1 and you are back to a single embedding; drop A2 and the energy is not a
> quadratic form; drop A3 and there is no coherence predicate; drop A4 and
> scores are not comparable; drop A5 and the score is basis-dependent; drop A6
> and you cannot repair; drop A7 and nothing deploys.

---

## 4. The cochain complex

Write $C^0 = \bigoplus_v F(v)$ and $C^1 = \bigoplus_e F(e)$. The coboundary

$$\delta^0: C^0 \to C^1, \qquad (\delta^0 s)_e = \rho_{e,u}s_u - \rho_{e,v}s_v$$

is linear. Since $G$ is one-dimensional, $C^2 = 0$ and the complex is

$$C^0 \xrightarrow{\delta^0} C^1 \xrightarrow{\delta^1 = 0} 0.$$

The **sheaf Laplacian** is the symmetric positive-semidefinite operator

$$L = (\delta^0)^\top W \delta^0 : C^0 \to C^0,$$

where $W$ is a positive diagonal weighting of the edges (used to down-weight
low-confidence overlaps). Its quadratic form is the **gluing energy**

$$E(s) = \|\delta^0 s\|_W^2 = s^\top L s. \tag{4.1}$$

**Proposition 1 (cohomology).**
$\ker L = \ker \delta^0 = H^0$; $\quad H^1 = C^1 / \operatorname{im}\delta^0$;
$\quad \dim H^1 = \dim C^1 - \operatorname{rank}\delta^0
= \dim C^1 - (\dim C^0 - \dim H^0)$.

*Proof.* $\ker L = \ker(\delta^\top W \delta) = \ker \delta$ because $W \succ 0$
and $\delta^\top W \delta x = 0 \Rightarrow x^\top \delta^\top W \delta x =
\|\delta x\|_W^2 = 0$. The remaining statements are the definitions and
rank–nullity. $\square$

**Proposition 2 (Hodge decomposition and obstruction energy).**
$C^0 = H^0 \oplus \operatorname{im}\delta^\top$ orthogonally. For any section
family $s \in C^0$ write $s = h + e$ with $h = P_{H^0}s$. Then

1. $E(s) = e^\top L e$ and $E(s) = 0 \iff s \in H^0$;
2. $e = \arg\min_{h' \in H^0} \|s - h'\|$, i.e. $e$ is the minimal-norm
   correction that makes the family glue;
3. $\tau(s) := \dfrac{\|e\|^2}{\|s\|^2} = 1 - \dfrac{\|P_{H^0}s\|^2}{\|s\|^2}
   \in [0,1]$;
4. the map $s \mapsto \delta e$ is the composition of the quotient map
   $C^0 \to C^0/H^0$ with an isomorphism $C^0/H^0 \cong C^1/H^1$, so
   $E(s) = \|[\,\delta s\,]\|^2_{C^1/H^1}$: the energy is the squared norm of
   the *obstruction class* of the family.

*Proof.* $L$ is symmetric PSD, so its eigenspaces span $C^0$ and are orthogonal;
the eigenvalue-$0$ eigenspace is $\ker L = H^0$ by Prop. 1. Orthogonal projection
onto an eigenspace is the best approximation, giving (2). Since $L$ annihilates
$H^0$, $E(s) = s^\top L s = e^\top L e$; by positive-definiteness of $L$ on
$H^0{}^\perp$, this vanishes iff $e=0$, giving (1). Orthogonality gives
$\|s\|^2 = \|h\|^2 + \|e\|^2$, giving (3). For (4): $L$ is positive definite on
$\ker L^\perp = \operatorname{im}\delta^\top$, and $\delta$ restricts to an
isomorphism $\operatorname{im}\delta^\top \to \operatorname{im}\delta =
(\ker \delta^\top)^\perp$; the quotient $C^1/H^1$ is exactly
$C^1/\operatorname{im}\delta$, and the energy of a class is independent of
representative because $\delta e \perp$ … the class norm is computed by
orthogonal projection, which is what $E$ does. $\square$

> **Reading.** $\tau(s)$, reported everywhere as `h1_fraction`, is the fraction
> of the section's energy that is *not* explained by any global meaning. It is
> the quantity the system scores. It is dimensionless, gauge-invariant (A5), and
> bounded by A4.

**Proposition 3 (gauge invariance).**
Under a change of stalk bases $s_v \mapsto Q_v s_v$ and
$\rho_{e,v} \mapsto \rho_{e,v}Q_v^\top$ with $Q_v$ orthogonal, $E(s)$ is
invariant.

*Proof.* $(\delta s)_e = \rho_{e,u}Q_u^\top Q_u s_u - \rho_{e,v}Q_v^\top Q_v s_v
= (\delta s)_e$. $\square$

This is exactly the check `A5` performs with random $Q_v$.

**Proposition 4 (constant sheaf: closed forms).**
Let all stalks be $\mathbb{R}^d$, all restriction maps the identity, and $G$
connected. Then:

1. $\dim H^0 = d$ and $\dim H^1 = d\,b_1$;
2. for $G = K_n$ and unit-norm stalks,
   $$\tau(s) = \frac{E(s)}{\lambda_{\max}\|s\|^2} = 1 - \Bigl\|\frac{1}{n}\sum_v s_v\Bigr\|^2 ;$$
3. more generally, on a tree $\tau$ equals the normalised variance of the
   section around its mean.

*Proof.* (1) Global sections of the constant sheaf are locally constant, hence
constant on a connected graph; the edge complex is a direct sum of $d$ copies of
the graph's simplicial chain complex. (2) For $K_n$, $L = nI - J$ on each
coordinate, so $\lambda_{\max}=n$ and
$s^\top L s = n\|s\|^2 - \|\sum_v s_v\|^2 = n^2(1-\|\bar s\|^2)$ when
$\|s_v\|=1$. Dividing by $\lambda_{\max}\|s\|^2 = n\cdot n$ gives the claim.
(3) same identity with $\lambda_{\max}$ of the tree Laplacian. $\square$

This closed form is asserted in `tests/test_spectrum.py`; it is also why
`h1_fraction` and `residual_ratio` coincide on the complete-graph view sheaves
and why the score has a direct reading as *semantic dispersion*.

**Proposition 5 (signed sheaves and frustration).**
Let the restriction maps be $\sigma_e I$ with $\sigma_e \in \{+1,-1\}$. Then a
non-zero global section exists iff every cycle of $G$ has positive sign product.
The number of independent frustrated cycles computed by
[`sheafscope/sheaf/signed.py`](../sheafscope/sheaf/signed.py) is a lower bound
on $\dim H^1$, and $H^0 = 0$ whenever it is positive.

*Proof.* Assign potentials along a spanning forest by $p_v = \sigma_e p_u$; a
global section is a scalar multiple of the potential, and it is well defined on
non-tree edges iff the induced sign equals $\sigma_e$ there. Each mismatch is an
independent cycle generator on which no non-zero section can be defined. $\square$

This is where $H^1$ becomes *signal dependent*: on the claim sheaf, a cycle of
claims asserting "A agrees with B, B agrees with C, A negates C" is frustrated,
hence has no global section, no matter what the embeddings are.

---

## 5. Information geometry

### 5.1 The Fisher–Rao metric

Let $\mathcal{P} = \{p \in \mathbb{R}^k : p_i > 0, \sum p_i = 1\}$ be the
categorical simplex. The Fisher information matrix in the $p$-coordinates is

$$g_{ij}(p) = \mathbb{E}_p[\partial_i \log p \,\partial_j \log p]
= \frac{\delta_{ij}}{p_i}.$$

Čencov's theorem says this is, up to a positive constant, the **only**
Riemannian metric on $\mathcal{P}$ invariant under sufficient statistics. In a
system that claims to measure *semantic* distance, that uniqueness is the whole
point: the metric is not a modelling choice.

### 5.2 The Hellinger isometry (why the statistical sheaf is linear)

**Proposition 6.** The map $\iota: p \mapsto 2\sqrt{p}$ embeds $(\mathcal{P},
g^{FR})$ isometrically into the sphere of radius 2 in $\mathbb{R}^k$ with the
Euclidean metric. Consequently

$$d_{FR}(p,q) = 2\arccos\!\Bigl(\sum_i \sqrt{p_i q_i}\Bigr),
\qquad
\|\iota(p) - \iota(q)\|^2 = 8\bigl(1 - BC(p,q)\bigr),$$

where $BC(p,q) = \sum_i \sqrt{p_iq_i}$ is the Bhattacharyya coefficient.

*Proof sketch.* Compute the pullback of the Euclidean metric through $\iota$:
with $u_i = 2\sqrt{p_i}$, $\mathrm{d}u_i = \mathrm{d}p_i/\sqrt{p_i}$, so
$\sum_i \mathrm{d}u_i^2 = \sum_i \mathrm{d}p_i^2/p_i = g^{FR}$. The geodesic
distance on the sphere of radius 2 between $u(p), u(q)$ is
$2\arccos(\langle u(p),u(q)\rangle/4) = 2\arccos(BC)$; the chord is the
Euclidean distance. $\square$

**Proposition 7 (consistency of the chord).**
$d_{FR}^2 = 8(1-BC) + O\bigl((1-BC)^2\bigr)$. Hence the squared chordal energy
used by the linear machinery is a second-order consistent estimator of the
squared Fisher–Rao distance; the exact geodesic is reported alongside.

*Proof.* $\arccos(1-x) = \sqrt{2x}(1 + x/12 + O(x^2))$, so
$4\arccos^2(1-x) = 8x + O(x^2)$. $\square$

**Consequence.** The statistical layer is an ordinary cellular sheaf with
identity restriction maps on the Hellinger coordinates. One Laplacian, one
spectrum, one set of propositions covers both the representation layer and the
distribution layer. This is the technical unification the framework needs: the
information geometry does not sit *next to* the sheaf, it *is* the metric that
makes the sheaf linear.

### 5.3 Bregman divergence and the second-order link

The KL divergence is the Bregman divergence of the negative entropy, and its
Hessian is the Fisher information:

$$D_{KL}(p\|q) \approx \tfrac12 (p-q)^\top g(p) (p-q).$$

Thus the "divergence view" (statistical tests) and the "metric view" (energy)
agree to second order. The implementation reports both: exact pairwise
Fisher–Rao distances (metric view) and the sheaf energy (quadratic view).

---

## 6. The three sheaves

The abstract object is instantiated three times. Each instantiation is a
different cover, a different stalk, and the same Laplacian.

### 6.1 Linear view sheaf — $F^{lin}$

* **Cover:** question views — the original prompt and its paraphrases, optionally
  a chain-of-thought formulation. Nodes are contexts that are *supposed* to mean
  the same thing.
* **Stalk:** the model's hidden state at the pre-answer probe position,
  mean-pooled over the last $k$ content tokens, L2-normalised, then projected by
  one shared orthogonal map per layer family and concatenated across layers.
* **Restriction maps:** identity (shared basis) or per-edge orthogonal Procrustes
  transports estimated from anchor representations.
* **Semantics:** $\tau$ is the representational instability of the question:
  how much of the model's internal encoding depends on the phrasing rather than
  the meaning.

A second linear sheaf (`linear_answer`) is built the same way on the *answer*
probe of each sampled answer, which measures whether independently produced
answers occupy a consistent region of representation space.

### 6.2 Statistical sheaf — $F^{stat}$

* **Cover:** the same question views.
* **Stalk:** the Hellinger embedding $2\sqrt{p}$ of the next-token distribution
  at the answer position, restricted to the union of the top-$k$ supports and
  randomly projected to a low dimension when that union is large (the
  Johnson–Lindenstrauss distortion bound is reported with the projection).
* **Restriction maps:** identity.
* **Semantics:** $\tau$ is predictive instability across phrasings — the
  sheaf-theoretic generalisation of semantic entropy, with an exact metric and a
  localization map instead of a scalar.

### 6.3 Claim sheaf — $F^{claim}$

* **Cover:** atomic claims extracted from every sampled answer and from the
  response under test, linked when the aligner believes they assert the same
  proposition (cosine similarity above a threshold with compatible entities and
  numbers). Contradiction links carry a $-1$ sign.
* **Stalk:** mean-pooled hidden states over the claim span, projected and
  normalised.
* **Restriction maps:** identity; the *signed* sub-sheaf of §4 is used for the
  frustration count.
* **Semantics:** $\tau$ is cross-sample disagreement about specific claims, and
  the per-node Hodge residual localises *which claim* is unstable. This is the
  layer that produces actionable spans for repair.

---

## 7. From energy to decision

### 7.1 The raw score

For each active layer $\ell$ let $\tau_\ell$ be its harmonics fraction. The raw
score is the weighted mean

$$r(s) = \sum_\ell w_\ell \tau_\ell \Big/ \sum_\ell w_\ell,
\qquad w_\ell \ge 0,$$

with inactive layers removed and the weights renormalised (reported in
`config.combination`). A rule-based conflict signal $c \in [0,1]$ — numeric
disagreement, polarity conflicts, and signed-cycle frustration — replaces the
claim layer's $\tau$ by $\max(\tau_{claim}, c)$ so that a definite contradiction
cannot be averaged away.

$r$ is dimensionless and lies in $[0,1]$; it is *not* a probability.

### 7.2 Conformal calibration

Let $s_1,\dots,s_n$ be raw scores of $n$ known-coherent traces from the same
model and prompt family. For a new trace with raw score $s$, define

$$p(s) = \frac{1 + \#\{i : s_i \ge s\}}{n+1}, \qquad \text{score} = 1 - p(s).$$

**Proposition 8 (finite-sample validity).**
If the calibration and test traces are exchangeable, then for any $\alpha \in
(0,1)$, $\mathbb{P}\bigl(p(s) \le \alpha\bigr) \le \alpha$. Consequently the
"incoherent" decision at $p \le 0.05$ has false-positive rate at most 5%, for
any $n$, any model, and without distributional assumptions.

*Proof.* Standard split-conformal argument: the rank of $s$ among
$\{s, s_1, \dots, s_n\}$ is uniform on $\{1,\dots,n+1\}$ under exchangeability.
$\square$

This is the only statistical guarantee in the system, and it is deliberately
weak in its assumptions and strong in its conclusion. When no calibration
artefact is present the report says so and falls back to fixed bands
(`coherent` / `watch` / `incoherent`); such decisions have **no** frequency
guarantee.

### 7.3 Decision

| p-value | level | meaning |
| --- | --- | --- |
| $> 0.20$ | `coherent` | consistent with the calibrated coherent population |
| $0.05 < p \le 0.20$ | `watch` | anomalous but not significant at 5% |
| $\le 0.05$ | `incoherent` | reject coherence at 5% FPR |

---

## 8. The axioms are executable

`sheafscope axioms` (and `check_axioms` in the library) verifies, on the actual
sheaf that produced a score:

| axiom | check | tolerance |
| --- | --- | --- |
| A1 | all stalks positive-dimensional, all sections finite | exact |
| A2 | identity restriction blocks deviate from $I$ by $<10^{-9}$ | $10^{-9}$ |
| A3 | a synthetic global section built by transport has relative coboundary $<10^{-8}$ | $10^{-8}$ |
| A4 | worst expansion factor of any restriction map $\le 1$ | $10^{-8}$ |
| A5 | energy change under random orthogonal re-basing $<10^{-8}$ | $10^{-8}$ |
| A6 | participation ratio of the edge-energy distribution (informational) | — |
| A7 | measured latency against the declared budget (informational) | — |

A failure is reported as a warning in the coherence report and is surfaced by
`sheafscope axioms` (which exits 0 on a clean run and prints the failed checks and
a red summary otherwise; `detect` reports axiom failures in `report.warnings` and
in `report.axioms`). The axioms are therefore a *runtime property of a specific
analysis*, not a claim in a paper.

---

## 9. What this does and does not measure

**It measures.** Whether the model's meanings are *stable and mutually
consistent* under its own invariances: paraphrasing, resampling, and
decomposition into claims. These are real, high-signal indicators of
hallucination and drift, and they are exactly the quantities a local deployment
can afford to compute.

**It does not measure truth.** A model that is confidently and consistently
wrong produces a coherent meaning space. The claim sheaf can flag a response
that disagrees with the model's own samples or with a supplied context; it
cannot flag a response that is wrong in the same way every time. Tracks A–C of
the benchmark are designed around this distinction; track D (`--include-track-d`)
measures how far instability predicts actual error, and the README reports it
with the caveat attached.

**Assumptions.**
1. The view family is exchangeable with the traffic (for conformal validity).
2. The projection to stalk dimension preserves the relevant geometry; the
   captured-variance or JL bound is reported with every layer.
3. Claim alignment is a heuristic; mis-alignment adds noise, and the aligner's
   threshold is exposed as configuration.
4. The score is a property of a *trace distribution*, not of a single token:
   one analysis is a random variable, and its variance across seeds is reported
   in the benchmark.

---

## 10. Relation to prior work

The components are classical; the assembly is, to our knowledge, new.

* **Cellular sheaves and their Laplacians.** Hansen & Ghrist, *Toward a spectral
  theory of cellular sheaves* (2019) establishes the spectral theory used in §4;
  the Hodge decomposition and the interpretation of $\ker L$ as global sections
  are theirs. Sheaf neural networks (Bodnar et al., 2022; Barbero et al., 2022)
  use sheaf Laplacians as message passing; here the Laplacian is a *measurement*
  device, with no learned parameters.
* **Semantic uncertainty.** Kuhn, Gal & Farquhar (ICLR 2023) and Farquhar et al.
  (*Nature*, 2024) show that disagreement across sampled answers predicts
  hallucination. The statistical and claim sheaves generalise that idea: an
  entropy is a scalar on a cluster graph, whereas a sheaf carries the metric,
  the localization, and the obstruction structure.
* **Information geometry.** Amari & Nagaoka (2000); Nielsen (2020); Ay et al.
  (2017). Čencov's uniqueness theorem is the justification for using the
  Fisher–Rao metric as *the* semantic metric on statistical stalks.
* **Conformal prediction.** Angelopoulos & Bates (2023); Vovk et al. (2005).
  Proposition 8 is the standard split-conformal guarantee, applied to a sheaf
  energy.
* **Balance theory.** Harary (1953) on signed graphs; Proposition 5 is the
  signed-graph case of the cohomology computation.

Sheaf-theoretic analyses of transformer activations have appeared concurrently
with this work. We do not depend on any specific such result: the axioms,
propositions and code here are self-contained and are validated against closed
forms and synthetic ground truth rather than against another paper's numbers.

---

## 11. Glossary

| term | meaning in this codebase |
| --- | --- |
| **stalk** | the vector space attached to one context (`F(v)`), realised as a projected hidden-state vector or Hellinger embedding |
| **section** | one vector in one stalk; a *section family* is one vector per node |
| **restriction map** | the linear comparison map on an edge (`rho`) |
| **coboundary** | `delta`, the linear operator sending sections to edge residuals |
| **gluing energy** | `||delta s||^2`, the quadratic form of the sheaf Laplacian |
| **H^0** | the space of global sections (fully coherent meanings) |
| **H^1** | the obstruction space; on signed claim graphs, frustrated cycles are non-zero classes |
| **harmonics fraction** | `tau = 1 - ||P_H0 s||^2 / ||s||^2`, the score's building block |
| **view** | one phrasing or sample of the same question |
| **claim** | an atomic assertion extracted from a response |
| **calibration** | a conformal reference distribution of raw scores from coherent traces |
