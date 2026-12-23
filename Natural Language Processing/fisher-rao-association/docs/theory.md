# Theory: Fisher–Rao Association Dynamics

This document is the mathematical reference for FRAD. Every formula below is implemented
in the code paths named next to it; where the implementation approximates something, that is
stated explicitly. The goal is a *falsifiable* theory: clear definitions, derived quantities,
stated assumptions, and predictions that a run can refute.

Definitions live in `src/frad/geometry/simplex.py` (exact geometry),
`src/frad/manifold/observables.py` (association observables) and `src/frad/dynamics.py`
(natural-gradient relaxation). A compact summary also appears in the
[README](../README.md#theory-in-six-equations).

---

## 1. The statistical manifold

Fix a concept vocabulary `C = {1, …, C}` and a frozen audio–text model `f`. For an audio clip
`a`, the model produces concept logits `f(a) ∈ R^C`. After temperature calibration with a
single scalar `T > 0`, the **state** of the association problem is the conditional
distribution

```math
q(a) = \operatorname{softmax}\!\left(\frac{f(a)}{T}\right) \in \operatorname{int}\Delta^{C-1},
\qquad
\Delta^{C-1} = \left\{ q \in \mathbb{R}^{C} : q_c > 0,\ \sum_c q_c = 1 \right\}.
```

An optional **epistemic smoothing** step may be applied after the softmax,

```math
q(a) \leftarrow (1-s)\,q(a) + \frac{s}{C}\mathbf{1},
\qquad s \in [0, 1),
```

with `s = geometry.smoothing` (default `0`, i.e. no smoothing; the shipped Qwen preset uses
`s = 0.15` because a 7B next-token head can be nearly deterministic). Smoothing is not
calibration: it trades a small bias for a non-degenerate manifold point and must be reported
with the results.

The manifold is therefore the **open probability simplex** over concepts. It is a
`(C − 1)`-dimensional statistical manifold whose points are predictive distributions; the
coordinate system is the concept vocabulary. This is the central modelling assumption: the
objects whose geometry we study are the model's *predictions*, not raw embeddings or
activations. Consequences of this choice are discussed in
[§12](#12-assumptions-approximations-and-what-the-code-actually-computes) and
[limitations](limitations.md).

Implementation: `frad.models.concept_model.ConceptModel.q_from_logits` (calibrated softmax and
optional smoothing), `q_audio` (cached by a key combining the audio fingerprint with the clip
label, simulated concept id and any explicit synthetic embedding). Concept anchors `q_c` are
defined in [§7](#7-concept-anchors-and-the-prior).

---

## 2. Fisher–Rao metric and the square-root isometry

The Fisher information metric of a probability distribution `q` in the tangent directions
`u, v ∈ T_qΔ` (so `Σu = Σv = 0`) is

```math
g_q(u, v) = \sum_{c=1}^{C} \frac{u_c\,v_c}{q_c}.
```

This is the Hessian of the KL divergence at the diagonal, equivalently the pullback of the
Euclidean metric under the square-root chart.

**Proposition (isometry).** Define `ψ : int Δ^{C-1} → R^C`, `ψ(q) = 2√q`. Then

```math
\langle d\psi_q(u),\, d\psi_q(v)\rangle_{\mathbb{R}^C}
= \sum_c \frac{u_c v_c}{q_c} = g_q(u, v),
\qquad
\|\psi(q)\|^2 = 4\sum_c q_c = 4 .
```

So `ψ` embeds the simplex isometrically into the **round sphere of radius 2** (an octant of
it). This single observation makes the whole geometry closed-form: the simplex with the
Fisher–Rao metric is *isometric to a spherical cap*, so geodesics are great circles,
transport is sphere transport, and curvature is constant.

Implementation: `SimplexGeometry` represents tangent vectors in ambient `R^C` and projects
them onto `{Σ v = 0}` with the `g`-orthogonal projection
`v ↦ v − (Σ v_i) q` (`tangent_project`). The projection is exact, not an approximation:
the `g`-orthogonal complement of the tangent space is spanned by `q`.

---

## 3. Distance, geodesics, exponential and logarithm maps

### 3.1 Geodesic distance

On a radius-`R` sphere, the geodesic distance between unit directions `u, v` is
`R·arccos⟨u, v⟩`. With `ψ = 2√q`, `R = 2` and `⟨√q, √r⟩ = BC(q, r)` (the Bhattacharyya
coefficient),

```math
d_{FR}(q, r)
= 2 \arccos\!\left(\sum_{c=1}^{C} \sqrt{q_c\, r_c}\right)
= 2 \arccos \mathrm{BC}(q, r).
```

Properties used in tests and code: symmetry, non-negativity, `d(q, q) = 0`, and
`d(q, r) < π` because `BC > 0` for interior points. `BC` is the cosine between `√q` and
`√r`, so it lies in `(0, 1]`, and `d` is strictly decreasing in `BC`.

Implementation: `SimplexGeometry.bhattacharyya`, `distance`, `distance_matrix`.

### 3.2 Closed-form geodesic

Let `u = √q`, `v = √r`, `W = arccos⟨u, v⟩ ∈ (0, π/2]`. The great-circle interpolation is

```math
q(t) = \frac{\left(\sin((1-t)W)\,u + \sin(tW)\,v\right)^{2}}{\sin^{2} W},
\qquad t \in [0, 1].
```

(The normalisation by `sin²W` is automatic: the norm squared of the numerator at any `t` is
`sin²W`.) Both coefficients are non-negative for `t ∈ [0,1]`, so the geodesic stays inside
the positive orthant: the simplex is geodesically convex, and interpolation never leaves the
manifold. `d(q(t), q) = 2tW`, i.e. the parametrisation is by arc length in `t`.

Implementation: `SimplexGeometry.geodesic_at`, `geodesic`.

### 3.3 Exponential map

Work on the unit sphere with `u = √q`. Given an ambient tangent vector `v` at `q`
(`Σ v = 0`), the corresponding sphere tangent is `s = v / (2√q)`. Then

```math
\operatorname{Exp}_q(v)
= \frac{z^{2}}{\sum_c z_c^{2}},
\qquad
z = \cos(\|s\|)\,u + \sin(\|s\|)\,\hat{s},
```

with `ŝ = s/‖s‖` and a step factor `t` applied as `‖s‖ → t‖s‖`. The final squaring and
renormalisation is the inverse of `ψ` restricted to the sphere.

Implementation: `SimplexGeometry.exp_map`.

### 3.4 Logarithm map

The inverse map, from `q` to the tangent at `q` pointing at `r`, is

```math
\operatorname{Log}_q(r)
= 2\sqrt{q}\odot\left[
\frac{W}{\sin W}\left(\sqrt{r} - \cos W\,\sqrt{q}\right)
\right],
\qquad W = \arccos\langle\sqrt{q}, \sqrt{r}\rangle,
```

with the smooth limit `2√q ⊙ (√r − √q)` as `W → 0`. Numerically the code projects the result
back to `Σ v = 0`; the projection is exact for this formula up to floating point.

Implementation: `SimplexGeometry.log_map`; identity `Exp_q(Log_q(r)) = r` is tested.

---

## 4. Parallel transport

On the unit sphere, transporting a tangent `s` at `u = √q` along the great circle to
`w = √r` is

```math
s' = s - \frac{\langle s, w\rangle}{1 + \langle u, w\rangle}\,(u + w).
```

In simplex coordinates, with `s = v/(2√q)`:

```math
\mathcal{T}_{q \to r}(v) = 2\sqrt{r}\odot s',
```

projected back to `Σ = 0`. This is the Levi-Civita connection of the Fisher–Rao metric:
the transport is isometric (it preserves `g`-norms) and path-reversing transports compose to
the identity on the path.

Implementation: `SimplexGeometry.parallel_transport`; `transport_along_path` and
`transport_loop` compose it over discretised paths and closed loops.

---

## 5. Curvature: constant `K = 1/4`

The round sphere of radius `R` has constant sectional curvature `K = 1/R²`. Since `ψ` is an
isometry onto the radius-2 sphere,

```math
K = \frac{1}{2^{2}} = \frac{1}{4}.
```

This is **not a fitted parameter**. It is a prediction of the modelling choice "the state
lives on the Fisher–Rao probability simplex". The code exposes it as a constant
(`SimplexGeometry.curvature`, `radius = 2`, `sectional_curvature() = 0.25`); the configuration
key `geometry.curvature: 0.25` is documentary and is never used to *set* the geometry.
Measuring `angle/area` therefore tests the implementation and the metric assumption, not a
tunable hyperparameter.

---

## 6. Holonomy and Gauss–Bonnet

Take three anchor distributions `q1, q2, q3` and the geodesic triangle
`q1 → q2 → q3 → q1`. Parallel transport around the loop rotates a tangent vector by the
**holonomy angle**. For a geodesic triangle on a surface of constant curvature `K`, the
Gauss–Bonnet theorem gives

```math
\text{holonomy} = \iint_{\triangle} K\, dA = K \cdot \text{area} = \frac{\text{area}}{4}
= E,
```

where `E` is the **spherical excess** of the triangle (the amount by which its angles exceed
`π`). Equivalently `area = R²E = 4E`, so the ratio `E / area` must be `1/4`.

For unit vectors `a = √q1`, `b = √q2`, `c = √q3`, the solid angle (excess) is computed from
the Gram determinant:

```math
\tan\frac{E}{2}
= \frac{\sqrt{\det G}}{1 + a\!\cdot\! b + b\!\cdot\! c + c\!\cdot\! a},
\qquad
G = \begin{pmatrix}
1 & a\!\cdot\! b & a\!\cdot\! c\\
a\!\cdot\!b & 1 & b\!\cdot\! c\\
a\!\cdot\!c & b\!\cdot\!c & 1
\end{pmatrix}.
```

Two independent estimates are produced and compared:

1. **Transport angle** — numerically transport a tangent vector around the loop and measure
   its oriented rotation (`holonomy_triangle`).
2. **Spherical excess** — the closed-form Gauss–Bonnet prediction above.

Their relative difference `|transport − E| / E` is reported as
`gauss_bonnet_relative_error`; a correct connection gives `~1e-16` (tested to `< 1e-8`).
The measured `curvature_estimate = E / area` is the operational curvature.

Implementation: `SimplexGeometry.spherical_excess`, `triangle_area`, `holonomy_triangle`;
`HolonomyResult` in `src/frad/types.py`; `observables.holonomy_report` and
`observables.holonomy_stability` (Dirichlet resampling of the three points to quantify how
estimation noise perturbs the ratio).

---

## 7. Concept anchors and the prior

The geometry of *association* needs a target point for every concept. `ConceptModel` supports
three anchor modes (`geometry.anchor_mode`):

| Mode | Definition | Requires labels |
|---|---|---|
| `prototype` | Per-concept mean of the training distributions, computed as the normalised mean of `√q` — a stable, exact-barycentre approximation for small spreads (documented approximation, not the exact Karcher mean) | yes (falls back to `text` with no train clips) |
| `text` | `softmax(anchor_logits / T)`: the model's own scores for text-only concept prompts | no |
| `onehot` | Smoothed indicator vector: diagonal `1 − ε`, off-diagonal `ε/(C−1)`, with `ε = onehot_smoothing` (default `0.02`) | no |

The **concept prior** `π` is the empirical mean of the training distributions
(`π = mean_a q(a)`, normalised), or the mean of the anchors if no training data was fitted.
It is used only by the semantic-potential observable and never affects distances or ranking.

Implementation: `ConceptModel.build_anchors`, `onehot_anchors`, `text_anchors`, `prior`;
`SimplexGeometry.mean_point`.

---

## 8. Association observables

Each quantity below is a definition, not a metaphor: it is computed by a named function and
reported by the CLI, the API and the experiments.

| Observable | Definition | Phenomenon it operationalises | Code | Units |
|---|---|---|---|---|
| `q(a)` | calibrated predictive distribution | "what the model predicts for this sound" | `ConceptModel.q_audio` | probability |
| `d_FR(a, c)` | `2 arccos BC(q(a), q_c)` | association distance (dissimilarity) | `SimplexGeometry.distance` | radians (dimensionless) |
| `S(a, c)` | `exp(−d_FR/τ)` | association strength | `observables.association_strength` | `(0, 1]` |
| `Φ(q)` | `−log⟨π, q⟩` | semantic potential: surprisal under the concept prior | `observables.semantic_potential` | nats |
| `D(a, c)` | `(Φ(q(a)) − Φ(q_c)) / d_FR` | directionality: typicality drift along the association | `observables.directionality` | nats/radian |
| path surprise | `mean_t Φ(q(t))` | typicality cost of the path | `observables.path_surprise` | nats |
| holonomy | transport angle `= E` | curvature-induced twist of a concept loop | `SimplexGeometry.holonomy_triangle` | radians |
| curvature estimate | `E / area` | measured curvature; prediction `1/4` | `holonomy.metadata` | dimensionless |
| relaxation time | first `t` with `KL(q(t)‖q_c) < tol` | time for associative relaxation to settle | `NaturalGradientFlow.relaxation_time` | flow-time units |
| drift angle | angle between flow direction and `Log_q(q_c)` | how far association departs from the shortest path | `NaturalGradientFlow.drift_angle` | radians |

Notes.

- **Strength** is exponential because it is monotone, dimension-free, and multiplicative along
  a geodesic: `S(a,b)·S(b,c) = S(a,c)` when `a, b, c` lie on one geodesic. The temperature
  `τ` (`geometry.strength_temperature`, default `0.25`) is a reporting convention, not a
  geometric quantity.
- **Directionality** exists because the metric is symmetric and therefore cannot contain a
  direction. The direction comes from the prior `π`: associations that move towards typical
  concepts lower `Φ` ("downhill"), associations towards idiosyncratic concepts raise it
  ("uphill"). The code interprets `D > 1e-3` as downhill, `D < −1e-3` as uphill, otherwise
  neutral. A (nearly) uniform prior makes `Φ` nearly constant and `D ≈ 0`; this is a property
  of the prior, not evidence against directionality.
- **Holonomy stability** perturbs the three distributions by Dirichlet resampling
  (`concentration = 500` by default) and reports mean/std of the measured curvature ratio and
  an `anomaly` score `|mean ratio − 0.25| + std`. Large values mean the recovered geometry is
  dominated by estimation noise at the current sample size.

---

## 9. Association dynamics: natural gradient and the replicator flow

### 9.1 Natural gradient

On a statistical manifold the steepest-descent direction of a scalar field `U` is the
**natural gradient** `G^{-1}∇U`. For the Fisher–Rao simplex, `G = diag(1/q)` on the tangent
space, so for an ambient gradient `∇U` (with `Σ q = 1`)

```math
G^{-1}\nabla U = q \odot \bigl(\nabla U - \langle q, \nabla U\rangle\bigr).
```

### 9.2 Association potential

Take the potential `U(q) = KL(q ‖ q_c)` measuring the mismatch to the target concept anchor
`q_c`. Since

```math
\partial_i KL(q\|q_c) = \log q_i - \log q_{c,i} + 1,
\qquad
\langle q, \nabla U\rangle = KL(q\|q_c) + 1,
```

the natural-gradient descent flow `q̇ = −G^{-1}∇U` is

```math
\boxed{\ \dot q = q \odot \bigl(\mathrm{KL}(q\,\|\,q_c) - \log q + \log q_c\bigr).\ }
```

Equivalently, with payoff `f = log q_c − log q`, this is the **replicator equation**
`q̇ = q ⊙ (f − ⟨q, f⟩)`: the classical selection dynamics of evolutionary game theory,
applied to concepts. The flow converges to `q_c` (`KL` is a Lyapunov function, because
`dKL/dt = −⟨∇U, G^{-1}∇U⟩ ≤ 0`), and it defines the **relaxation path** an associative
process would follow.

Implementation: `NaturalGradientFlow.velocity`, `direction`, `integrate`, `path`.
Integration is explicit RK4 with `dt = 0.02`, `max_steps = 2000`, `tolerance = 1e-7` and a
clip-and-renormalise retraction after every stage. The relaxation path is resampled by
Fisher–Rao arc length so it can be compared point-by-point with the closed-form geodesic.

### 9.3 Geodesic as the zero-acceleration limit; drift angle

The Fisher–Rao geodesic is the zero-acceleration curve of the same manifold. The replicator
flow generally has non-zero acceleration, so it *bends* relative to the geodesic. The code
quantifies this with the **drift angle**

```math
\cos\theta = \frac{g_q\bigl(\hat v_{\text{flow}},\, \widehat{\operatorname{Log}_q(q_c)}\bigr)}
{\|\hat v_{\text{flow}}\|_g\,\|\widehat{\operatorname{Log}_q(q_c)}\|_g},
\qquad \theta \in [0, \pi],
```

where `v_flow = q ⊙ (KL − log q + log q_c)` with its mean removed. `θ = 0` means the
association leaves exactly along the shortest path; larger `θ` means typicality/selection
effects dominate. This is the observable that geodesic curvature alone cannot provide.

### 9.4 Relaxation time

`relaxation_time(q, q_c)` is the first time at which `KL(q(t)‖q_c)` drops below the
tolerance, or `+inf` if the step budget is exhausted. It is expressed in *flow-time units*
(`dt × steps`), not wall-clock seconds; wall-clock latency of the same computation is
measured separately by `benchmark_geometry` (`relaxation_flow_ms`).

---

## 10. Flat baselines and ranking equivalence

An experiment about geometry must compare against a baseline that does **not** already
contain the geometry. Three baselines are implemented (`AssociationSpace.distances`):

| Metric | Definition | Status |
|---|---|---|
| `fisher` | `2 arccos BC(q, q_c)` | the geometric method under test |
| `euclidean` | `‖q − q_c‖₂` | **flat baseline**: L2 in probability coordinates |
| `embedding` | `1 − cos(f_audio(a), f_concept(c))` | **flat baseline**: cosine in the backend's shared audio–text embedding space |
| `chordal` | `‖√q − √q_c‖₂ = √(2 − 2·BC)` | diagnostic only (see below) |

**Why chordal is not a test of the geometry.** Both distances are strictly decreasing
functions of the same scalar `BC ∈ (0, 1]`:

```math
d_{FR} = 2\arccos(BC), \qquad d_{\text{chord}} = \sqrt{2 - 2\,BC}.
```

A strictly decreasing function preserves the ordering of pairwise distances, and nearest-anchor
ranking depends only on that ordering. Therefore **Fisher–Rao and chordal produce exactly the
same ranking**; they can differ in *distance values* (and thus in strength `S`), but no
ranking experiment can favour one over the other. The code keeps `chordal` as a diagnostic
of that identity; it is deliberately *not* the primary baseline.

The **Euclidean-in-probability** distance is *not* a monotone function of `BC` (it is a
different quadratic form on the simplex), so it can genuinely disagree with the geodesic.
The **embedding cosine** baseline is not a function of `q` at all; it is the standard
zero-shot audio–text retrieval score. It is available only for backends with a shared
audio–text embedding space: CLAP and the synthetic simulator provide one; Qwen2-Audio does
not (its `embed_audio` is a diagnostic audio-tower pooling, not a text space), and
`distances(metric="embedding")` raises a `GeometryError` there.

This is also why the experimental claim is narrow: FRAD predicts that *the Fisher–Rao
geometry of the predictive distribution* is a better association model than a flat metric on
the same distribution or than embedding cosine. It does not claim that the Fisher–Rao
geometry beats every possible association model.

---

## 11. Falsifiable predictions

The programme is scientific only if it can lose. The following predictions are operationalised
by existing code; the falsification criteria are part of the protocol, not post-hoc
storytelling. Experiment 1 is described in [experiment1.md](experiment1.md); the power
guidance there matters: an under-powered null result is not strong evidence either way.

**P1 — Constant curvature `K = 1/4`.** For any non-degenerate concept triple, the measured
holonomy angle equals the spherical excess and `angle/area = 0.25` exactly (no fitting).
*Falsified if* `angle/area` systematically departs from `1/4` beyond the documented
`< 1e-6` Gauss–Bonnet relative-error bound, or if the transport angle disagrees with the
closed-form excess. Operationally checked by `frad geometry` and `holonomy_stability`.
The deeper prediction is that this geometry organises the association data; P2 tests that.

**P2 — Geodesic association beats the flat baseline.** Experiment 1 has two co-primary
endpoints: (i) nearest-anchor classification on held-out **paired distractor trials**, and
(ii) **full-ranking top-1** over all concepts. On each endpoint, `d_FR` should be more accurate
than Euclidean-in-`q` (or embedding cosine), tested with an exact two-sided McNemar test at
`α = 0.05` and a positive accuracy difference; the run is declared SUPPORTED if either
endpoint passes (`primary_endpoint_supported or ranking_endpoint_supported`).
*Falsified if* neither endpoint shows a significant positive difference in a sufficiently
powered run. The OR rule is not multiplicity-corrected, so a win on both endpoints is stronger
evidence; a NOT SUPPORTED verdict is a valid outcome and must be reported as such. See
[experiment1.md](experiment1.md) and [limitations](limitations.md).

**P3 — Association is directional (typicality drift).** With a non-uniform concept prior,
associations should on average flow *downhill* in semantic potential: mean `D > 0` and the
fraction of positive-`D` trials above `1/2`.
*Falsified if* `D` is symmetric around zero, or predominantly negative, under a prior that
actually varies across concepts. A class-balanced synthetic fixture has a nearly uniform
prior and therefore cannot test P3 (`D ≈ 0` by construction); that is a null fixture, not
evidence.

**P4 — The association dynamics is not the geodesic.** The natural-gradient relaxation leaves
the start point at a non-zero drift angle relative to the geodesic for most clip→concept
pairs, and the relaxation path length exceeds the geodesic distance (the latter follows from
the triangle inequality and is a sanity check, not a test).
*Falsified if* the drift angle is numerically zero across all pairs, in which case the
replicator dynamics adds nothing beyond the closed-form geodesic and the dynamical
observables should be dropped.

**Where each prediction is implemented.** P1 is checked by `frad geometry` and by
`holonomy_stability`; P2 is the formal decision rule of `frad exp1` (two co-primary endpoints,
exact McNemar); P3 is *reported descriptively* by Experiment 1 (`directionality.mean` and
`fraction_positive`) rather than tested with a formal hypothesis test, so it should be treated
as exploratory; P4 is available on demand through `frad associate --method relaxation` /
`/associate` (`drift_angle`) and `benchmark_geometry` (`relaxation_flow_ms`), but Experiment 1
does not aggregate drift angles. Adding a pre-registered test for P3/P4 would strengthen the
programme.

---

## 12. Assumptions, approximations and what the code actually computes

Honesty about the implementation is part of the theory.

1. **Strict positivity.** `q` must be strictly positive; probabilities are floored at
   `geometry.floor` (default `1e-8`; `SimplexGeometry` default `1e-12`) and renormalised
   before every geometric operation. For non-degenerate distributions the floor changes
   geodesic lengths by a negligible relative amount (the module docstring quotes `< 1e-4`
   relative at `1e-8`).
2. **Calibration matters.** The manifold is only meaningful if `q` is calibrated. A single
   temperature is fitted by NLL on labelled clips (`TemperatureCalibrator`, bounded search in
   log-temperature). The report exposes NLL and ECE before/after and a `usable` flag that is
   `False` for below-chance accuracy, mean confidence `> 0.995` (nearly degenerate), or
   post-calibration `ECE > 0.2`. Geometry computed on an unusable head is diagnostic only;
   the experiment logs a warning.
3. **Anchors.** `prototype` anchors use the normalised mean of `√q` as a fast approximation to
   the Karcher mean (exact barycentre only for small spreads); missing training clips fall
   back to text anchors with a warning.
4. **Prior.** `π` is the empirical mean distribution on the train split
   (`prior = mean q_train`). Directionality and path surprise depend on it; distances and
   rankings do not.
5. **Numerics.** Geodesics, distances, exp/log maps, transport and holonomy are closed-form.
   The natural-gradient flow is RK4 with a retraction; the `relaxation_time` is therefore a
   numerical quantity with `dt` granularity. The numerical pullback machinery in
   `frad.geometry.riemannian` is a diagnostic tool for small charts (`dim ≤ 16`), not part of
   the fast path.
6. **The config `geometry.curvature` key is documentary.** The geometry always uses
   `K = 1/4`; changing the YAML value does not change any computation. It exists so a run
   records which prediction it was validating.
7. **Epistemic smoothing is a stabiliser, not calibration.** `geometry.smoothing = s > 0`
   replaces `q` by `(1−s)q + s/C` after calibration. It prevents a nearly deterministic head
   (e.g. Qwen next-token distributions) from collapsing onto a simplex vertex, at the cost of
   a small bias; the value is recorded in the config and should be reported. It is separate
   from temperature calibration and from `onehot_smoothing` (which only affects one-hot
   anchors).
8. **Temperature/calibration is not geometry.** Calibration changes `q` and therefore changes
   distances; it must be fitted on training data only (the experiment does), and reported
   with the results.

---

## 13. Relationship to related programmes (H3, MIG, Indra, SheafAlign)

The project's research plan compares FRAD against four named programmes: **H3**, **MIG**,
**Indra** and **SheafAlign**. This repository implements FRAD only; it does not implement,
re-implement or benchmark the other four, and no claim about their internals is made here.
What can be said precisely is what kind of theory FRAD is, and how that differs in kind.

- **FRAD is a measurement framework, not a representation-learning objective.** It does not
  train or align a representation. It takes a frozen model's predictive distribution over a
  fixed vocabulary and studies the information geometry of that object, yielding observables
  (geodesic length, strength, directionality, holonomy, relaxation time) and a hypothesis
  test against a flat baseline. Any programme whose output is a learned joint embedding or an
  alignment objective differs in kind at the first step.
- **Indra.** The Indra Representation Hypothesis argues that unimodal foundation models
  converge to a shared relational structure and formalises a sample's relational profile via a
  `V`-enriched Yoneda embedding, instantiated with angular distance for training-free
  alignment ([Lu et al., 2026](https://arxiv.org/abs/2604.04496)). FRAD is also training-free
  and geometric, but its state variable is the *predictive distribution over a concept
  vocabulary*, not a relational embedding of the sample, and its metric is Fisher–Rao on the
  simplex—with the forced curvature and holonomy this entails—rather than angular distance
  between representations. The two could be compared empirically (for example, whether a
  Fisher–Rao association score recovers the same neighbourhoods as an Indra relational
  profile), but this repository does not do so.
- **SheafAlign.** SheafAlign is a sheaf-theoretic framework for *decentralised* multimodal
  alignment that keeps multiple comparison spaces and enforces local consistency through a
  sheaf structure, trained with contrastive objectives
  ([Ghalkha et al., 2025](https://arxiv.org/abs/2510.20540)). FRAD is single-model, single
  process, and training-free; its closest analogue to "gluing" is the prior-weighted semantic
  potential plus the consistency of geodesic paths and the Gauss–Bonnet identity, not sheaf
  cohomology. The frameworks address different problems (decentralised training vs a
  post-hoc association read-out) and are not substitutes.
- **H3 and MIG.** These are named comparison programmes in the project plan. They are not
  implemented in this repository and this document deliberately does not characterise their
  claims; any comparison must be made against their primary sources. FRAD's distinctive
  commitment, which a comparison should target, is: *the state is the model's predictive
  distribution; the metric is the Fisher–Rao metric; curvature is the constant `1/4` rather
  than a fitted parameter; and the framework must survive the predictions P1–P4.*

---

## 14. References

Primary geometry and inference:

- S. Amari and H. Nagaoka, *Methods of Information Geometry*, AMS, 2000.
- S. Amari, "Natural gradient works efficiently in learning", *Neural Computation* 10(2),
  251–276, 1998.
- R. E. Kass and P. W. Vos, *Geometrical Foundations of Asymptotic Inference*, Wiley, 1997.
- A. Bhattacharyya, "On a measure of divergence between two statistical populations defined
  by their probability distributions", *Bull. Calcutta Math. Soc.* 35, 99–109, 1943.
- M. P. do Carmo, *Differential Geometry of Curves and Surfaces*, Prentice-Hall, 1976
  (Gauss–Bonnet).
- P. D. Taylor and L. B. Jonker, "Evolutionarily stable strategies and game dynamics",
  *Mathematical Biosciences* 40(1–2), 145–156, 1978 (replicator equation).

Calibration and models:

- C. Guo, G. Pleiss, Y. Sun and K. Q. Weinberger, "On Calibration of Modern Neural
  Networks", ICML 2017.
- B. Wu, K. Chen, T. Zhang, Y. Hui, T. Berg-Kirkpatrick and S. Dubnov, "Large-scale
  Contrastive Language-Audio Pretraining with Feature Fusion and Keyword-to-Caption
  Augmentation", ICASSP 2023, [arXiv:2206.04769](https://arxiv.org/abs/2206.04769).
- Y. Chu et al., "Qwen2-Audio Technical Report", 2024,
  [arXiv:2407.10759](https://arxiv.org/abs/2407.10759).
- K. J. Piczak, "ESC: Dataset for Environmental Sound Classification", ACM Multimedia 2015,
  [doi:10.1145/2733373.2806390](https://doi.org/10.1145/2733373.2806390).

Related programmes cited in §13:

- J. Lu et al., "The Indra Representation Hypothesis for Multimodal Alignment", 2026,
  [arXiv:2604.04496](https://arxiv.org/abs/2604.04496).
- A. Ghalkha, Z. Tian, C. Ben Issaid and M. Bennis, "SheafAlign: A Sheaf-theoretic Framework
  for Decentralized Multimodal Alignment", 2025,
  [arXiv:2510.20540](https://arxiv.org/abs/2510.20540).
