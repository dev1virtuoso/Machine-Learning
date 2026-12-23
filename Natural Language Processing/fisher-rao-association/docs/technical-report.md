# Fisher–Rao Association Dynamics: A Technical Report

**A computable information-geometric theory of audio-to-concept association, and the system that implements it**

| | |
|---|---|
| **Software** | `fisher-rao-association` 1.0.0 (`frad`) |
| **Report date** | 2026-12-13 |
| **Artifact** | `src/frad/` — 7,388 lines of library code, 12 test modules, 156 tests, CLI, FastAPI service, Docker image |
| **Empirical scope** | CLAP on ESC-50 (1,250 clips, 50 concepts); Qwen2-Audio on an ESC-50→core50 subset (180 clips, 30 concepts); synthetic pipeline fixture |
| **Hardware for reported runs** | Apple M2 Max, 12 cores, 64 GB unified memory, macOS 27.2.1, CPython 3.12.11 |
| **Status** | Research software. One corpus, one split, one model per run. Results are first closed-loop evidence, not universal claims. |

---

## Abstract

Audio–language models can tell us *what* a sound is, but not *what it evokes*: the transition from an acoustic event to an associated concept is where model behaviour becomes hard to steer, audit, or explain. This report develops **Fisher–Rao Association Dynamics (FRAD)**, a theory that treats association as geodesic dynamics on a statistical manifold, together with a complete, deployable implementation[^1].

The theory starts from a frozen audio–text model. For an audio clip `a`, the model's temperature-calibrated predictive distribution over a concept vocabulary `C` is a point `q(a)` of the open probability simplex. The simplex carries the Fisher–Rao metric `g_q(u,v) = Σ_c u_c v_c / q_c`, which is the unique (up to scale) metric invariant under sufficient statistics. The square-root map `ψ(q) = 2√q` is an isometry onto a round sphere of radius 2; consequently the geometry of association is *closed-form*: distances are Bhattacharyya angles, geodesics are great-circle arcs, parallel transport is an explicit formula, the sectional curvature is the constant `K = 1/4`, and the holonomy of a concept loop equals the spherical excess of its geodetic triangle (Gauss–Bonnet). On top of this exact geometry the report defines five association observables — **strength** (geodesic length), **directionality** (surprisal drift against a concept prior), **holonomy** (loop twist), **relaxation time** (natural-gradient flow), and **path surprise** — and states four falsifiable predictions.

The implementation turns each definition into code: calibration and anchor estimation, exact simplex operations, a natural-gradient/replicator relaxation, three backends (a NumPy simulator, LAION-CLAP, and Qwen2-Audio 7B), an experiment harness with exact McNemar tests and paired bootstrap intervals, a CLI, a FastAPI service, a persisted-state deployment path, and a 156-test suite. On CLAP/ESC-50, the Fisher–Rao association ranking reaches top-1 accuracy 0.926 versus 0.852 for the flat embedding-cosine baseline (+7.4 points; McNemar `p = 6.1 × 10⁻¹³`, 50 vs 2 discordant pairs). On Qwen2-Audio the effect is directionally consistent (top-1 0.778 vs 0.722) but not significant at `n = 90` (`p = 0.0625`); it is reported as a negative result rather than re-run until significant. Geometry validation is exact to machine precision: measured holonomy/area equals the predicted `0.2500` with Gauss–Bonnet relative error around `10⁻¹⁶` in every run.

The report is explicit about what the framework does not yet establish: association is defined on the model's *predictive distribution*, not on human cognition; curvature is a prediction rather than a free parameter; directionality is weak on class-balanced corpora; holonomy has not yet been tied to an independent behavioural order-effect measurement; and the empirical evidence rests on single splits and two models. A detailed comparison with the four closest lines of work (H3 timbre geometry, Music Information Geometry, the Indra representation hypothesis, and SheafAlign), a limitations section, and a prioritised research agenda are included.

---

## 1. Introduction

### 1.1 The problem: association is the uncontrolled part of audio intelligence

Modern audio–language models are good at recognition and captioning. Given a clip, they can name the source ("dog barking", "rain on a window", "a train passing"), describe acoustic attributes, and answer questions. What they cannot do reliably is expose, quantify, or control **association**: the multi-step transition from a sound to a concept, and from that concept to another. The same baby cry may evoke "cute", "danger", "fatigue", or "parenting" depending on context, model, prompt, and sampling. In deployed systems — hearing aids that decide which sounds to amplify, in-car assistants that infer driver state, ambient devices that decide when to speak — these associations determine whether the product is useful, safe, and auditable, far more directly than raw classification accuracy.

Today's engineering practice treats association as an emergent property of generation. A model's associations are inspected by prompting it and reading the output, or approximated by nearest neighbours in an embedding space. Neither gives a principled answer to basic questions:

1. **Strength.** How strongly is concept `c` associated with clip `a`, beyond a ranking score?
2. **Direction.** Is the association asymmetric — does `a → b` differ from `b → a`, and why?
3. **Path dependence.** If you associate `a → b → c` and return to `a`, is the meaning of `a` unchanged, or has it been "twisted"?
4. **Diagnosis.** When an association is unreasonable, is the cause a mis-calibrated head, a distortion of the representation, or a genuine property of the concept space?
5. **Control.** Which change to the representation (or to the prompt) alters one association while leaving others intact?

Without a mathematical object for association, these questions have no stable answers, and personalisation or safety interventions become trial-and-error.

### 1.2 Why existing geometric tools are not enough

Information geometry already has a distinguished history in audio. Cont, Dubnov, and Assayag introduced *Music Information Geometry* to treat audio spectra as statistical entities and segment streams into metric balls [R4]. H3 establishes that a Gaussian model of timbre, under the Fisher information metric, is isometric to the hyperbolic plane [R3]. These are important results, but they are **static**: they describe the geometry *within* a representation (of timbre, of spectral content), not the *dynamics of moving between concepts*. At the same time, the representation-learning literature has produced relational accounts of concepts — the Indra representation hypothesis formalises a concept as its relational profile via a Yoneda embedding [R5], and SheafAlign uses sheaf theory to constrain multimodal alignment [R6] — but these are theories of *representation*, not of *transition*. The gap is precisely the dynamical object: what is the path from one concept to another, how long is it, what does it cost, and what happens when paths close into loops?

### 1.3 Research question and hypotheses

This report asks one question, split into a mathematical and an empirical part.

> **Mathematical question.** Can association be defined rigorously as geodesic dynamics on the statistical manifold of a model's predictive concept distributions, such that length, direction, curvature, and holonomy correspond to measurable association properties?

> **Empirical question.** Do the resulting geometric quantities predict held-out association behaviour better than a flat, non-geometric baseline, and are they computable within an interactive budget on consumer hardware?

The theory answers the first question constructively (§3): the manifold, metric, connection, geodesics, transport, curvature, and holonomy are all defined and, for the simplex, available in closed form. The empirical question is operationalised as four predictions:

| ID | Prediction | Observable | Falsification criterion |
|---|---|---|---|
| **P1** | Geodesic association ranking agrees with held-out labels better than a flat baseline | top-1 accuracy / McNemar | both co-primary endpoints fail at `α = 0.05` |
| **P2** | Geodesic length is a monotone, additive association strength | strength calibration / chain additivity | length fails to order held-out associations |
| **P3** | Association is directional: it drifts towards typical concepts | `D(a,c) = (Φ(q_a) − Φ(q_c)) / d` | `D` carries no signal about asymmetry |
| **P4** | Loops twist associations by an amount governed by curvature | holonomy angle vs order-dependent divergence | measured order effects are uncorrelated with holonomy |

The report's empirical work tests P1 and the geometric consistency underlying P4; P2 and P3 are implemented and measured but, as discussed in §6.7 and §8, are not yet decisively supported on the available corpora.

### 1.4 Contributions

1. **A definition, not an analogy.** Association is defined as a geodesic on the Fisher–Rao simplex of predictive concept distributions; strength, directionality, holonomy, and relaxation are derived from that definition rather than attached metaphorically (§3).
2. **Exact geometry with machine-precision validation.** Because the simplex is isometric to a radius-2 sphere, every core quantity is closed-form. The implementation reproduces the Gauss–Bonnet prediction `holonomy = spherical excess` to relative error `~10⁻¹⁶` on random triangles, and recovers the known curvatures of flat, spherical, and hyperbolic test manifolds to `10⁻⁶` (§3.5, §6.2).
3. **A dynamical completion.** The Fisher–Rao geodesic is paired with the natural-gradient flow of `KL(q ‖ q_c)`, which on the simplex becomes a replicator equation. The angle between the two defines a *drift* observable that the metric alone cannot express, and the flow's hitting time defines an association latency (§3.8).
4. **A correct treatment of baselines.** The report proves that chordal (√-probability) distance is a monotone function of the Bhattacharyya coefficient and therefore *ranking-equivalent* to Fisher–Rao; the meaningful flat baselines are Euclidean distance in probability coordinates and cosine distance in the embedding space (§3.13). This closes a subtle methodological trap that would otherwise manufacture spurious "geometry wins" results.
5. **A complete, deployable system.** Three backends behind one interface, a calibration/anchor pipeline, exact and numerical geometry, an experiment harness, a CLI, an HTTP service, a persisted-state deployment path, a Docker image, and a 1.9 MB wheel that bundles its default vocabulary and configs (§4, §5, Appendix C).
6. **An honest empirical protocol.** Two co-primary endpoints with exact paired tests, bootstrap intervals, calibration diagnostics, latency measurement that bypasses caches, and a pre-declared decision rule. The Qwen run returns a negative result and is reported as such (§5.4, §6.4).
7. **A comparison and an agenda.** A detailed positioning against H3, Music Information Geometry, Indra, and SheafAlign (§7), an explicit limitations catalogue (§8), and a prioritised research roadmap (§9).

### 1.5 Scope and non-claims

This report does **not** claim that Fisher–Rao dynamics describe human associative memory. It claims that they define a coherent, computable, and falsifiable geometric object for *model* association, and it tests one consequence of that object. It does not claim state-of-the-art audio classification — the classifiers are frozen off-the-shelf models. It does not claim that `K = 1/4` is an empirical discovery; it is a theorem about the chosen geometry, useful precisely because it is a sharp, checkable prediction. And it does not claim that the current evidence is sufficient to establish the theory: §6.4 reports a negative Qwen result and §8 lists the reasons the evidence is preliminary.

---

## 2. Background and related work

### 2.1 Information geometry

Information geometry studies families of probability distributions as Riemannian manifolds. Rao observed that the Fisher information matrix defines a Riemannian metric on a statistical model [R7]; Fisher had already introduced the information quantity [R8], and Jeffreys used it as an invariant prior [R9]. Čencov proved that, up to a positive constant, the Fisher–Rao metric is the only metric on the simplex that is invariant under sufficient statistics [R10], which is the strongest available justification for using it as *the* geometric structure of a predictive distribution.

The modern formulation, including dual affine connections, exponential families, divergences, and projection theorems, is due to Amari [R11, R12]; accessible treatments include Kass and Vos [R13], Ay et al. [R14], and Nielsen's tutorial [R15]. Two facts from this literature are used repeatedly below. First, the Fisher information is the Hessian of the KL divergence at the diagonal, so the metric is the second-order geometry of relative entropy. Second, the natural gradient — the gradient preconditioned by the inverse Fisher metric — is parameterisation-invariant and is the steepest-descent direction in the Riemannian sense [R16].

### 2.2 Geometry of categorical distributions

For a categorical distribution `q` over `C` outcomes, the Fisher–Rao metric is `g_q(u,v) = Σ_c u_c v_c / q_c` on tangent vectors with `Σu = Σv = 0`. The square-root map `ψ(q) = 2√q` is an isometry onto a sphere of radius 2, so the simplex is a spherical cap [R12, R13]. The geodesic distance is therefore `2 arccos Σ_c √(q_c r_c)`, the Bhattacharyya angle [R17, R18]. This is a classical result, but its consequences for *dynamics* — closed-form geodesics, transport, constant curvature, and loop holonomy — are exactly what makes the association theory computable, and they are developed in §3.

### 2.3 Audio–text models and datasets

The empirical work uses frozen, off-the-shelf models and public data.

**Audio–text embedding models.** CLAP learns a shared audio–text space by contrastive training on large audio–caption corpora [R19, R20]; the LAION-CLAP variant used here fuses HTS-AT audio features [R21] with a text encoder and is distributed as `laion/clap-htsat-unfused`. Because audio and text embeddings live in the same 512-dimensional space, a zero-shot concept distribution can be obtained from cosine similarities. **Audio–language models** instead generate text conditioned on audio; Qwen2-Audio-7B-Instruct [R22] is a decoder-only model with an audio encoder and projector, and exposes an explicit next-token distribution — the most faithful realisation of the theory's "conditional concept distribution".

**Datasets.** ESC-50 provides 2,000 environmental recordings in 50 classes, five folds, and is the standard small-scale benchmark for environmental sound classification [R23]. AudioSet [R24] and Google Speech Commands [R25] are supported by the data layer for larger or speech-oriented experiments, though the reported runs use ESC-50. The concept vocabulary `core50` is a curated 50-concept set spanning animals, human sounds, nature, urban/mechanical events, music, and signals.

### 2.4 The four closest lines of work

**H3 — timbre space is hyperbolic.** H3 (Diachenko, 2026, Zenodo preprint [R3]) shows that the family of Gaussian spectral-envelope models of timbre, equipped with the Fisher information metric, is isometric to the Poincaré upper half-plane with constant negative curvature. This is a genuine geometric result about *within-timbre* representation, and it is the strongest existing precedent that Fisher–Rao geometry is the right language for audio. It does not define a concept vocabulary, a conditional distribution over concepts, an association path, a connection, or a loop observable. In FRAD the manifold is the simplex of *predictive concept distributions*; curvature is positive (`1/4`) rather than negative, and the object of study is transition rather than representation. H3's hyperbolicity and FRAD's sphericity are therefore complementary, not competing: one describes a Gaussian timbre family, the other a categorical concept family.

**Music Information Geometry (MIG).** Cont, Dubnov, and Assayag [R4] model audio spectra as statistical entities via Bregman/exponential-family geometry, segment streams into metric balls, and define similarity between audio chunks. MIG is a framework for *analysis of audio signals*: it asks how to represent and compare spectral content over time. FRAD asks how a model's *concept predictions* move from one concept to another, and derives strength, direction, and loop observables from the connection. MIG's geometric objects are spectral distributions; FRAD's are categorical distributions over a semantic vocabulary.

**Indra representation hypothesis.** Lu et al. [R5] propose that unimodal foundation models converge to a shared relational structure, formalised by a V-enriched Yoneda embedding: a sample's representation is its profile of relations to other samples, shown to be unique, complete, and structure-preserving under a cost function. This is the closest existing work to "a theory of audio concept relations", and it is representation-theoretic: it characterises *what a concept is* in terms of relations. It does not define dynamics, paths, lengths, parallel transport, or holonomy, and it does not connect a distribution over concepts to a manifold with a connection.

**SheafAlign.** Ghalkha et al. [R6] use sheaf theory to align embeddings across modalities in decentralised settings: comparison spaces and restriction maps encode consistency constraints between modality-specific representations. The sheaf is an *alignment* structure — it says when local representations are compatible — not a generative dynamics. FRAD's holonomy is superficially similar (both concern consistency around loops), but the objects differ: SheafAlign studies consistency of aligned sections, FRAD studies the rotation of a tangent vector after parallel transport around a closed association path.

### 2.5 Association in cognitive science

The word "association" is borrowed from psychology, and it is important to be precise about the borrowing. Spreading-activation models describe memory retrieval as activation propagating through a semantic network [R26, R27]; free-association norms provide empirical transition statistics between words [R28, R29]; semantic-network analyses show that human association graphs have small-world structure and that semantic similarity and association strength are related but distinct [R30]. Prototype and typicality effects show that category membership is graded, with central members retrieved faster and judged more typical [R31]. This literature motivates the *shape* of the observables — graded strength, asymmetric accessibility, typicality-driven direction — but FRAD does not model neurons, reaction times, or human memory. Its state variable is a model's predictive distribution, and its empirical tests use dataset labels as a proxy for "the natural association" (see §8.3 for the resulting validity threat).

### 2.6 Calibration and statistical evaluation

Temperature scaling is the standard post-hoc fix for over-confident neural classifiers [R32]; expected calibration error and negative log-likelihood are the usual diagnostics [R32, R33]. Paired accuracy comparisons require paired tests: McNemar's exact test is the standard tool for two classifiers on the same items [R34], and Dietterich's analysis explains why naive `t`-tests on held-out accuracy are anti-conservative [R35]. Bootstrap percentile intervals are used for effect sizes [R36], and Cohen's `h` for the standardised difference of proportions [R37]. These choices are not decorative: §5 explains how each enters the decision rule.

### 2.7 Positioning

Table 1 summarises the comparison. The column "dynamics" is the decisive one: none of the four prior lines defines a connection-derived path between concepts, and therefore none can define association strength as arc length, direction as drift, or loop twist as holonomy.

**Table 1 — FRAD versus the closest prior lines.**

| System | Object | Metric | Dynamics | Concept vocabulary | Loop / holonomy | Deployable pipeline | Falsifiable endpoint |
|---|---|---|---|---|---|---|---|
| H3 [R3] | Gaussian timbre family | Fisher–Rao (hyperbolic) | none | none | no | no | geometric identity only |
| MIG [R4] | spectral distributions of audio streams | Bregman / exponential family | segmentation, not association | none | no | analysis framework | segmentation quality |
| Indra [R5] | relational profile of a sample | angular distance (instantiated) | none | implicit (other samples) | no | training-free alignment | alignment robustness |
| SheafAlign [R6] | aligned multimodal sections | sheaf restriction | alignment consistency | none | consistency, not transport | decentralised learning | retained information bounds |
| **FRAD (this work)** | **predictive concept distribution `q(a)`** | **Fisher–Rao on the simplex** | **geodesic + natural-gradient relaxation** | **explicit, curated, 50 concepts** | **yes: transport + Gauss–Bonnet** | **CLI, API, Docker, wheel** | **McNemar on held-out labels** |

The table is not a quality ranking: each row solves a different problem. Its purpose is to show that the *union* of exact geometry, explicit concept vocabulary, dynamical path, loop observable, and deployable evaluation was not previously available in one object.

---

## 3. Theoretical framework

### 3.1 Notation

| Symbol | Meaning |
|---|---|
| `a` | an audio clip |
| `C` | the concept vocabulary, `|C| = C` |
| `f(a) ∈ R^C` | raw concept scores produced by the frozen backend |
| `T > 0` | temperature (fitted or configured) |
| `s ∈ [0, 1)` | epistemic smoothing (reported, default 0) |
| `q(a) ∈ int Δ^{C−1}` | predictive concept distribution, the manifold point |
| `Δ^{C−1}` | open probability simplex `{q : q_c > 0, Σ q_c = 1}` |
| `q_c` | anchor distribution of concept `c` |
| `π` | concept prior, a probability vector over `C` |
| `g_q` | Fisher–Rao metric at `q` |
| `d_FR(q, r)` | Fisher–Rao geodesic distance |
| `γ_ab` | geodesic association path from `q_a` to `q_b` |
| `K` | sectional curvature (constant `1/4` for this manifold) |
| `Φ(q)` | semantic potential `−log ⟨π, q⟩` |
| `τ` | strength temperature (`strength_temperature`, default 0.25) |

Three modelling assumptions are made explicit because every later claim depends on them.

**A1 (predictive state).** The state of the association problem for clip `a` is the model's conditional distribution over the concept vocabulary, `q(a) = p(· | a)`, not the raw embedding, the hidden state, or the generated text. This is a deliberate abstraction: it is the coarsest object that still carries the full uncertainty over concepts, and it is the object that a deployed classifier actually exposes.

**A2 (frozen model).** The model is frozen. FRAD does not train the audio–text model, does not fine-tune the head, and does not learn the metric. The only fitted parameters are a scalar temperature and the anchor/prior estimates. This isolates the geometry from representation learning: any effect is a property of the induced distributions, not of a new training objective.

**A3 (fixed vocabulary).** The concept vocabulary is part of the measurement instrument, not a discovered object. Changing it changes the manifold, and the fingerprint of the concept set is recorded in every artifact. This is a real limitation (§8.4) and a deliberate reproducibility choice.

### 3.2 From audio to a point on the simplex

Let `f(a) ∈ R^C` be the raw scores for clip `a` (cosine similarities for CLAP; gathered next-token logits for Qwen2-Audio). The predictive distribution is

```math
q(a) = \operatorname{softmax}\!\left(\frac{f(a)}{T}\right)
     = \frac{\exp(f_c(a)/T)}{\sum_{c'} \exp(f_{c'}(a)/T)},
\qquad
q \leftarrow (1-s)\,q + \frac{s}{C}\,\mathbf{1}.
```

The temperature is fitted by minimising the negative log-likelihood on a held-out training split,

```math
T^\star = \arg\min_{T>0}\; -\frac{1}{N}\sum_{n=1}^{N}\log \operatorname{softmax}\!\left(\frac{f(a_n)}{T}\right)_{y_n},
```

with a scalar parameter, so overfitting is minimal in the sense of Guo et al. [R32]. The calibration report records NLL and expected calibration error before and after, together with a **usability flag**. The flag is false if train accuracy is below chance, if mean confidence exceeds 0.995 (a nearly degenerate distribution), or if post-calibration ECE exceeds 0.2. This flag is not cosmetic: on CLAP/ESC-50 the fitted temperature hits the lower clip `T = 0.05`, and the report correctly warns that association *strengths* are compressed even though rankings are stable (§6.3).

The smoothing term addresses a different failure. Qwen2-Audio's next-token head is nearly deterministic for salient classes (rain receives probability 0.999), so without smoothing `q` collapses onto simplex vertices, where Fisher–Rao distances saturate and the geometry carries little information. The mixture with the uniform distribution is an explicitly reported *epistemic floor* (`geometry.smoothing = 0.15` for Qwen, `0` for CLAP and the simulator). It is a modelling choice with a measurable cost: it biases the raw distribution away from the model's true prediction. §8.2 discusses when this is acceptable and when it is not.

### 3.3 The statistical manifold and its metric

The manifold is the open simplex `M = int Δ^{C−1}`. In the ambient coordinates `R^C`, the tangent space at `q` is `T_qM = {u : Σ_c u_c = 0}`. The Fisher–Rao metric is

```math
g_q(u, v) = \sum_{c=1}^{C} \frac{u_c\, v_c}{q_c},
\qquad u, v \in T_qM .
```

Three properties matter.

**It is the Hessian of KL.** For a path `q + εu`,

```math
\operatorname{KL}(q + \varepsilon u \,\|\, q)
= \frac{\varepsilon^2}{2}\sum_c \frac{u_c^2}{q_c} + O(\varepsilon^3),
```

so `g_q(u,u) = d²/dε² KL(q+εu ‖ q)|_{ε=0}`. The metric is therefore the local second-order geometry of relative entropy, which is why geodesic distance is the right notion of "informational separation".

**It is invariant and essentially unique.** Under a reparameterisation of the distribution family, `g` transforms as a `(0,2)` tensor. Čencov's theorem [R10] states that, up to a positive constant, the Fisher–Rao metric is the unique metric on the simplex that is invariant under sufficient statistics. This is the deepest justification available for the choice: any alternative metric would break a symmetry that probability theory itself respects.

**It is not the Euclidean metric.** The ambient Euclidean metric `δ(u,v) = Σ u_c v_c` weights all coordinates equally. The Fisher metric weights a coordinate by `1/q_c`, so directions that change *rare* concepts are geometrically long. This is the formal content of the intuition that distinguishing two unlikely concepts is more informative than distinguishing two likely ones — and it is exactly the mechanism by which geodesic ranking can differ from Euclidean ranking (§3.13).

### 3.4 The square-root isometry: closed-form geometry

Define `ψ : M → R^C` by `ψ(q) = 2√q`. Then

```math
\| \psi(q) \|^2 = 4 \sum_c q_c = 4,
\qquad
\langle d\psi_q(u), d\psi_q(v) \rangle_{\mathbb{R}^C}
= \sum_c \frac{u_c v_c}{q_c} = g_q(u,v).
```

So `ψ` is an isometry from `(M, g)` onto the intersection of the radius-2 sphere with the positive orthant. This single fact makes every geometric operation explicit.

**Distance.** With `BC(q,r) = Σ_c √(q_c r_c)` the Bhattacharyya coefficient [R17],

```math
d_{FR}(q,r) = 2\arccos\!\big(\mathrm{BC}(q,r)\big).
```

`BC` is the cosine between the unit vectors `√q` and `√r`, so the Fisher–Rao distance is twice the angle between them. (The factor 2 is the radius of the sphere, not a convention.)

**Geodesic.** Let `u = √q`, `v = √r`, and `Ω = arccos⟨u,v⟩ ∈ [0, π]`. The unique geodesic is

```math
\gamma(t) = \left( \frac{\sin((1-t)\Omega)\,u + \sin(t\Omega)\,v}{\sin\Omega} \right)^{2},
\qquad t \in [0,1],
```

with the limiting case `γ(t) = ((1-t)u + tv)²` when `Ω → 0`. This is the great-circle interpolation on the sphere, squared back to the simplex.

**Exponential and logarithm maps.** For a tangent vector `w ∈ T_qM`,

```math
s = \frac{w}{2\sqrt{q}},\qquad
\exp_q(w) = \left(\cos\|s\| \cdot \sqrt{q} + \sin\|s\| \cdot \frac{s}{\|s\|}\right)^{2},
```

and conversely, for `r ∈ M`,

```math
\log_q(r) = 2\sqrt{q}\;\odot\; \frac{\Omega}{\sin\Omega}\big(\sqrt{r} - \cos\Omega\,\sqrt{q}\big),
```

where `⊙` is the elementwise product. These maps satisfy `exp_q(log_q(r)) = r` and `log_q(exp_q(w)) = w` on the domain where the logarithm is defined; the implementation checks the round trip to `10⁻¹⁰` (§6.2).

**Parallel transport.** Along the geodesic from `q` to `r`, a tangent vector `w` is transported by mapping to the sphere, applying the great-circle transport formula, and mapping back:

```math
s' = s - \frac{\langle s, \hat v\rangle}{1 + \langle u, \hat v\rangle}\,(u + \hat v),
\qquad
w' = 2\hat v \odot s',
```

with `s = w/(2u)`, `u = √q`, `\hat v = √r`. The transported vector is tangent at `r`, and its norm is preserved exactly — a property tested directly (§6.2).

### 3.5 Curvature and holonomy: a sharp prediction

The sphere has constant sectional curvature `K = 1/R²`. With `R = 2`,

```math
K = \frac{1}{4}.
```

This is not fitted, tuned, or assumed: it follows from the isometry. Three consequences are testable.

**Geodesic triangles obey Gauss–Bonnet.** For a geodesic triangle on a surface of constant curvature `K`, the angle sum exceeds `π` by `K` times the enclosed area. Equivalently, the holonomy of parallel transport around the triangle — the rotation angle of a vector returned to its starting tangent space — is

```math
\Theta = K \cdot A = \frac{A}{4},
```

where `A` is the triangle's area.

**The spherical excess is computable from the vertices.** For `a = √q₁`, `b = √q₂`, `c = √q₃` (unit vectors), let `G` be the Gram matrix with entries `1`, `⟨a,b⟩`, `⟨b,c⟩`, `⟨c,a⟩`. Then

```math
\tan\frac{E}{2} = \frac{\sqrt{\det G}}{1 + \langle a,b\rangle + \langle b,c\rangle + \langle c,a\rangle},
\qquad
A = R^2 E = 4E,
\qquad
\Theta = E .
```

The implementation computes the transport angle numerically (by transporting a tangent vector around the loop with the closed-form formula) *and* the spherical excess analytically, then reports their difference as a self-check. On random Dirichlet triangles the relative error is at the level of floating-point round-off (`~10⁻¹⁶`), and on the real CLAP and Qwen anchors the measured `Θ/A` ratio is exactly `0.2500` (§6.2). This is the sense in which the theory makes a *sharp* prediction: if the association geometry is Fisher–Rao, holonomy per unit area must equal `1/4`; deviations would falsify either the geometry or the estimation procedure.

**Why holonomy is an association observable.** A loop of concepts `a → b → c → a` is a round trip in meaning. If association were a flat, path-independent relation, returning to `a` would restore the initial association vector exactly. On a curved manifold it does not: the vector returns rotated by `Θ`. The rotation is the geometric form of *order dependence*: the meaning of `a` after visiting `b` and `c` differs from its meaning after visiting `c` and `b`, and the difference is governed by the enclosed area. P4 (§3.11) turns this into a testable prediction. At present the report validates the geometric identity, not the behavioural consequence (§6.7, §8.6).

### 3.6 Association as geodesic dynamics: definitions

**Definition 1 (association path).** Given a source distribution `q_a` and a target anchor `q_c`, the association path is the Fisher–Rao geodesic `γ_{ac}(t)`, `t ∈ [0,1]`, with `γ(0) = q_a`, `γ(1) = q_c`.

**Definition 2 (association strength).** With a strength temperature `τ > 0`,

```math
S(a \to c) = \exp\!\left(-\frac{d_{FR}(q_a, q_c)}{\tau}\right) \in (0, 1].
```

Exponential decay is the maximum-entropy monotone map from length to strength; it is additive along geodesics, `S(a \to b)S(b \to c) = S(a \to c)` whenever `b` lies on the geodesic, which is exactly the product rule an association *chain* should satisfy. The temperature `τ` is a reporting convention, not a fitted parameter of the geometry.

**Definition 3 (semantic potential and directionality).** Let `π` be a concept prior (empirical distribution of concepts in the training corpus, or the mean anchor). Define

```math
\Phi(q) = -\log \langle \pi, q\rangle,
\qquad
D(a \to c) = \frac{\Phi(q_a) - \Phi(q_c)}{d_{FR}(q_a, q_c)}.
```

`Φ(q)` is the surprisal of the expected prior mass under `q`. `D > 0` means the association moves *downhill* in surprisal, towards typical concepts; `D < 0` means it moves towards surprising ones. This is the formal content of the asymmetry that a symmetric metric cannot express: Riemannian distance is symmetric, so directionality must come from an external potential, and the concept prior is the natural one.

**Definition 4 (holonomy of a concept loop).** For three concepts `(c₁, c₂, c₃)`, the holonomy is the rotation angle of a tangent vector parallel-transported around the geodesic triangle `q_{c₁} → q_{c₂} → q_{c₃} → q_{c₁}`, with the oriented frame used to give it a sign.

**Definition 5 (natural-gradient relaxation).** Let `q(t)` solve the natural-gradient descent of `KL(q ‖ q_c)`,

```math
\dot q = -G(q)^{-1}\nabla_q \operatorname{KL}(q \,\|\, q_c),
```

with `G(q) = diag(1/q)` restricted to the tangent space. The relaxation time is `τ_rel(a,c) = inf{t : KL(q(t) ‖ q_c) < ε}`.

**Definition 6 (path surprise).** For a discretised path `{q_k}`, the path surprise is `(1/K) Σ_k Φ(q_k)`: the average surprisal under the prior. A "natural" association path should stay in high-typicality regions, so path surprise is a candidate predictor of human naturalness judgements.

Table 2 maps each definition to the association phenomenon it is meant to capture.

**Table 2 — Mathematical object to observable.**

| Association phenomenon | Mathematical object | Quantity | Predicted sign / behaviour |
|---|---|---|---|
| association strength | geodesic length | `d_FR(q_a, q_c)`; `S = e^{−d/τ}` | shorter ⇒ stronger |
| association directionality | surprisal drift | `D = (Φ_a − Φ_c)/d` | `D > 0` for typical targets |
| multi-step chain cost | arc length additivity | `Σ d_FR` along a chain | additive on geodesics |
| order dependence | holonomy | `Θ` of a concept triangle | `Θ = K·A`, grows with spread |
| association latency | relaxation time | `τ_rel` of the natural-gradient flow | faster for typical targets |
| naturalness of a path | path surprise | mean `Φ` along `γ` | lower for natural paths |
| distance from geodesic | drift angle | `arccos⟨v_flow, v_geo⟩_g` | measures dynamical asymmetry |

### 3.7 Properties of the observables

**Strength is monotone and chain-additive.** `S` is strictly decreasing in `d_FR` and multiplicative along geodesics. If `b` lies on `γ_{ac}`, then `d(a,c) = d(a,b) + d(b,c)` and `S(a,c) = S(a,b)S(b,c)`. This gives a directly testable definition of a "natural chain": a chain is geodesic if its total length equals the direct length.

**Directionality is bounded and interpretable.** Because `Φ ∈ [−log max π_c, −log min π_c]` and `d_FR ∈ [0, π]`, `D` is bounded and has the units of nats per unit of information-geometric distance. It is zero when the source and target have equal expected surprisal, positive when association flows towards typical concepts, and negative otherwise. On a class-balanced corpus the prior is nearly uniform, so `Φ` varies little and `D` should be near zero — which is exactly what the ESC-50 runs show (§6.3, §6.7). P3 cannot be fairly tested on a balanced corpus; it needs a skewed prior.

**Holonomy is exact and computable in `O(C)` per triangle.** No ODE integration is required at the simplex level; the transport formula is a finite sequence of vector operations, and the spherical excess is a 3×3 determinant. The numerical Riemannian machinery in `geometry/riemannian.py` is used only for *pullback diagnostics* on embedding-space charts, where closed forms are unavailable.

**Relaxation time is dynamical, not metric.** The geodesic is the zero-drift shortest path. The natural-gradient flow is the path a gradient-based associative process would actually follow; it is generally not the geodesic. Their angle is a genuine observable (§3.8), and it is the theoretical reason directionality cannot be recovered from the metric alone.

### 3.8 The natural-gradient completion: replicator dynamics

The Fisher–Rao geodesic answers "what is the shortest informational path?" It does not answer "how would an associative process move?" For that, we use the natural gradient.

On the simplex, the inverse metric on the tangent space has a closed form. For `v ∈ R^C`, the tangent projection of `G^{-1}v` is

```math
G(q)^{-1}v = q \odot \big(v - \langle q, v\rangle \mathbf{1}\big),
```

because the `g`-orthogonal complement of `T_qM` is spanned by `q` (as `⟨q, u⟩_g = Σ u_c = 0` for tangent `u`). Taking `v = ∇_q KL(q ‖ r)` with `r = q_c` gives `v = log q − log r + 1`, hence

```math
\dot q = -G(q)^{-1}\nabla \operatorname{KL}(q\|r)
       = q \odot \big(\operatorname{KL}(q\|r) - \log q + \log r\big).
```

This is a **replicator equation**. Writing `f_c = log(r_c/q_c)` for the fitness of concept `c`,

```math
\dot q_c = q_c\left(f_c - \langle q, f\rangle\right),
```

which is the classical replicator dynamics of evolutionary game theory [R38, R39]. The fixed point is `q = r`; the KL divergence decreases monotonically, and the flow defines the relaxation time of Definition 5. The connection to natural-gradient learning [R16] and to information-geometric optimisation [R40] is direct.

Two derived quantities are reported.

**Drift angle.** The angle between the relaxation flow direction and the geodesic direction at the source,

```math
\theta_{\text{drift}} = \arccos \frac{\langle v_{\text{flow}}, v_{\text{geo}}\rangle_g}{\|v_{\text{flow}}\|_g\,\|v_{\text{geo}}\|_g},
```

is zero when the associative dynamics leaves exactly along the shortest path and grows as typicality drift dominates. This is the cleanest formal statement of "the geodesic is not the whole story".

**Relaxation time.** The hitting time `τ_rel` is a model-predicted association latency. It is reported but not yet validated against human or model reaction times; doing so requires a sequential-conditioning backend and a behavioural dataset (§9.2).

### 3.9 Anchors and the prior

The manifold needs a target point `q_c` for every concept. Three anchor modes are implemented.

1. **Prototype anchors** (default when labels exist): `q_c` is the normalised square-root barycentre of the training distributions of clips labelled `c`, `ψ̄ = Σ_n √q_n / N_c`, `q_c = ψ̄² / ‖ψ̄‖²`. This is the exact Fisher barycentre of the sphere only for small spreads; it is stable, deterministic, and documented as an approximation to the Karcher mean.
2. **Text anchors** (no labels needed): `q_c = softmax(f_text(c)/T)`, where `f_text(c)` is the backend's text-only score of the concept phrase against the vocabulary. This is the zero-shot route used by Qwen and by any `frad analyze` call without a fitted state.
3. **One-hot anchors** (ablation): `q_c = (1 − ε) δ_c + ε/C`, used to test how much of a result depends on the anchor estimation.

The prior `π` is the empirical mean of the training distributions, `π = (1/N) Σ_n q(a_n)`, i.e. the corpus frequency of concepts as predicted by the model. It enters only the directionality and path-surprise observables.

### 3.10 Estimation, identifiability, and what is (not) assumed

Several quantities are estimated rather than exact: the temperature, the anchors, the prior, and (for Qwen) the smoothing. This has consequences.

- **Temperature uncertainty** rescales all logits and therefore compresses or expands distances. The calibration report quantifies the fit (NLL, ECE) but not a posterior over `T`. A bootstrap over calibration clips would give one; it is not yet implemented (§9.3).
- **Anchor uncertainty** is `O(1/√N_c)` in the number of training clips per concept. With 6–25 clips per concept (the reported Qwen/CLAP settings), anchor noise is not negligible. The prototype barycentre is a consistent but biased estimator of the Karcher mean; the bias decreases with within-class spread.
- **Vocabulary dependence** is total: a different concept set is a different manifold. The concept fingerprint is stored in every state and artifact so that comparisons are always between identical vocabularies.
- **Local versus global.** The theory is exact globally *on the simplex*, but the empirical evidence is local: it concerns the simplex region visited by the model on a particular corpus. Claims about "the geometry of audio concepts" in general are not licensed by this evidence.

Importantly, the Fisher–Rao metric itself is **not estimated**. Once `q` is fixed, `g`, `d`, `γ`, transport, `K`, and `Θ` are exact functions of `q`. The estimation problem is entirely in `q`, `q_c`, and `π`. This separation is what makes the system auditable: a reviewer can check the geometry independently of the model.

### 3.11 Falsifiable predictions and decision rules

**P1 — geodesic ranking beats flat baselines.** Two co-primary endpoints are pre-declared. (i) *Pairwise distractor trials*: for each held-out clip, draw the true concept and `K` distractors, and let each method pick the nearest candidate. (ii) *Full-ranking top-1*: rank all `C` concepts and check whether the true concept is first. Each endpoint is tested with an exact two-sided McNemar test on paired correctness [R34], a paired percentile bootstrap CI for the accuracy difference [R36], and Cohen's `h` [R37]. The run is **SUPPORTED** if either endpoint reaches `p < α` with a positive Fisher − baseline difference; otherwise it is **NOT SUPPORTED** at that scale. The two endpoints are not α-corrected; the report says so and treats the per-endpoint evidence accordingly.

**P2 — strength is a calibrated, additive association measure.** Test: (a) rank correlation between `S` and held-out human naturalness ratings; (b) chain additivity, `d(a,c) ≈ d(a,b) + d(b,c)` for chains that humans judge natural; (c) monotonicity under controlled perturbation of the target concept. P2 is implemented (strength, path length, chain construction) but not yet tested against human ratings.

**P3 — association is directional.** Test: correlation between `D(a,c)` and an independent asymmetry measure (e.g. asymmetric human preference, or asymmetric response time in a primed-association task). Sign prediction: `D > 0` for associations towards high-prior concepts. P3 requires a corpus with a skewed concept prior; on class-balanced ESC-50 the prior is close to uniform and `D` is near zero, so the current runs can measure `D` but cannot fairly test the prediction.

**P4 — loop holonomy predicts order dependence.** Test: for concept triples, measure the divergence between sequential conditioning orders (`a→b→c` versus `a→c→b`) and correlate it with the holonomy angle `Θ`; predict positive correlation with slope consistent with `K = 1/4`. P4 needs a backend that supports sequential concept conditioning (an audio–language model with multi-turn prompting); the current geometry validates the identity `Θ = E` but does not yet measure the behavioural order effect.

A theory that cannot fail is not a theory. The failure modes are explicit: P1 fails if neither endpoint is significant; P2 fails if strength does not correlate with naturalness; P3 fails if `D` carries no asymmetry signal; P4 fails if order effects are uncorrelated with holonomy. §6.4 reports a P1 failure for Qwen at `n = 90`, and it is retained as a result.

### 3.12 Why the obvious flat baseline is not a baseline

A natural first experiment compares Fisher–Rao geodesic distance with the Euclidean distance between square-root probability vectors. That comparison is vacuous, and it is worth proving why.

**Proposition.** Let `q, r ∈ Δ^{C−1}`. The chordal distance `d_ch(q,r) = ‖√q − √r‖₂` and the Fisher–Rao distance `d_FR(q,r) = 2 arccos BC(q,r)` are both strictly decreasing functions of the Bhattacharyya coefficient `BC(q,r) ∈ (0,1]`. Therefore they induce the same ordering of any fixed source's distances to a set of targets, and any nearest-anchor classifier based on one is identical to the classifier based on the other.

*Proof.* `d_ch² = ‖√q‖² + ‖√r‖² − 2⟨√q,√r⟩ = 2 − 2BC`, and `d_FR = 2 arccos(BC)`. Both are monotone in `BC`; `arccos` is strictly decreasing on `[−1,1]`, and `2 − 2BC` is strictly decreasing. ∎

The flat baselines that can actually disagree are therefore:

1. **Euclidean in probability coordinates**, `d_E(q,r) = ‖q − r‖₂`. This is not a function of `BC` alone, and it is the default `geometry.baseline = euclidean`.
2. **Cosine in the shared embedding space**, `1 − cos(z_a, t_c)` for CLAP. This is the natural "no geometry, just embeddings" baseline and is the default for the CLAP preset (`geometry.baseline = embedding`).
3. **Chordal distance** is retained only as a diagnostic and is explicitly labelled ranking-equivalent in the reports.

This distinction is enforced in code, in the test suite, and in the experiment report. It matters: a careless implementation would have "shown" that Fisher–Rao beats Euclidean by a large margin on every dataset, because the two rankings are identical and any tie-breaking or floating-point noise would be misinterpreted. The FRAD implementation instead compares against baselines that can genuinely differ.

### 3.13 What would falsify the framework

Beyond the endpoint tests, the framework would be undermined by any of the following.

- **Metric failure:** holonomy per unit area deviates from `1/4` beyond estimation noise on data whose distributions are well calibrated. (The identity is exact for the *chosen* geometry; a deviation would mean the induced distributions are not the objects being measured, e.g. because the head is badly miscalibrated or the vocabulary is incoherent.)
- **No predictive advantage:** geodesic association fails to beat both flat baselines across multiple corpora and models, not just one underpowered run.
- **Observable failure:** directionality and holonomy carry no signal about independent behavioural measurements once P3/P4 are properly tested.
- **Instability:** small perturbations of the concept vocabulary or calibration produce large, unstructured changes in association rankings, indicating that the geometry is a numerical artifact rather than a stable property.

Conversely, support for the framework requires *convergent* evidence: the same qualitative result across models, corpora, vocabularies, and splits, with the geometric agreement `Θ/A = 1/4` holding throughout. The current evidence is one strong CLAP result, one underpowered Qwen result, and exact geometric validation — a beginning, not a conclusion.

---

## 4. System architecture and implementation

### 4.1 Design goals

The implementation was driven by five constraints, in priority order.

1. **The theory must be checkable independently of the model.** The exact geometry lives in a pure-NumPy module with no model dependency; the numerical connection code is validated against manifolds with known curvature; the test suite checks identities rather than snapshots.
2. **Backends must be interchangeable.** The same `q(a)` pipeline must work for a simulator, a contrastive embedding model, and a generative audio–language model. The backend contract is deliberately small (§4.4).
3. **Every number must be reproducible.** Deterministic splits, recorded seeds, concept fingerprints, configuration snapshots, calibration reports, and per-trial artifacts are written by default.
4. **The system must be deployable, not just runnable.** A fitted state can be persisted, a service can load it, a wheel can be installed outside the repository, and a Docker image is provided.
5. **The reporting must be honest.** The experiment declares its decision rule in advance, reports both endpoints, records negative results, and separates model-inference latency from geometry latency.

### 4.2 Layers and modules

```mermaid
flowchart TD
    subgraph L0["L0 · foundations"]
        T["types.py<br/>AudioClip · AssociationPath · HolonomyResult · ConceptScore"]
        CFG["config.py<br/>typed YAML config · env overrides · path resolution"]
        U["utils.py · errors.py · logging_utils.py · version.py"]
    end
    subgraph L1["L1 · exact geometry"]
        SX["geometry/simplex.py<br/>Fisher–Rao closed forms"]
        RM["geometry/riemannian.py<br/>numeric pullback manifold<br/>Christoffel · curvature · transport"]
    end
    subgraph L2["L2 · data"]
        MF["data/manifest.py<br/>JSONL manifests · splits"]
        LD["data/loaders.py · data/demo.py<br/>ESC-50 · Speech Commands · fixture"]
    end
    subgraph L3["L3 · models"]
        CS["models/concepts.py<br/>ConceptSet vocabulary"]
        CAL["models/calibration.py<br/>temperature · ECE · NLL"]
        BK["models/backends/<br/>synthetic · clap · qwen_audio"]
        CM["models/concept_model.py<br/>logits → q(a) · anchors · prior"]
    end
    subgraph L4["L4 · association"]
        DYN["dynamics.py<br/>natural-gradient / replicator flow"]
        OBS["manifold/observables.py<br/>strength · directionality · holonomy · stability"]
        SP["manifold/space.py<br/>AssociationSpace · paths · state"]
    end
    subgraph L5["L5 · products"]
        EXP["experiment/<br/>exp1 · McNemar · bootstrap · report · benchmark"]
        CLI["cli.py<br/>frad info/demo/analyze/associate/geometry/exp1/fit/benchmark/serve"]
        API["api/<br/>FastAPI · service · schemas"]
    end
    L0 --> L1
    L0 --> L2
    L1 --> L4
    L2 --> L3
    L3 --> L4
    L4 --> L5
    DYN --> L4
    OBS --> L4
    SP --> L4
```

The dependency graph is intentionally acyclic and one-directional: `L1` has no model dependency, `L3` has no geometry dependency, and `L5` is thin. Two consequences are worth stating. First, a reader who wants to verify the mathematics can read `geometry/simplex.py` and its tests without touching PyTorch or Transformers. Second, a new backend only implements `L3`'s interface; it inherits calibration, geometry, experiments, CLI and API.

### 4.3 End-to-end data flow

```mermaid
flowchart LR
    A["audio clip<br/>wav / upload"] --> B["backend<br/>frozen model"]
    B --> C["raw concept scores<br/>f(a) ∈ R^C"]
    C --> D["calibration<br/>temperature T, ECE"]
    D --> E["predictive distribution<br/>q(a) ∈ Δ^(C−1)"]
    E --> F["Fisher–Rao manifold<br/>g_q, d_FR, γ, transport"]
    G["concept anchors<br/>prototype / text / one-hot"] --> F
    H["concept prior π"] --> I["semantic potential Φ"]
    F --> J["association observables"]
    I --> J
    J --> K["strength S<br/>path length d"]
    J --> L["directionality D"]
    J --> M["holonomy Θ"]
    J --> N["relaxation τ_rel<br/>drift angle θ"]
    K --> O["ranking · paths · experiment 1"]
    L --> O
    M --> O
    N --> O
    O --> P["artifacts<br/>JSON · Markdown · CSV"]
    O --> Q["CLI output"]
    O --> R["HTTP JSON"]
```

The flow makes the division of labour explicit. The backend contributes only `f(a)`. The model layer contributes the calibrated distribution and the anchors. Everything downstream is exact geometry plus reporting. This is why the geometry latency (sub-millisecond) is independent of the backend latency (tens of milliseconds for CLAP, seconds for Qwen): the expensive part is the model forward pass, not the association theory.

### 4.4 The backend contract

A backend is a frozen model plus the minimum operations the manifold needs:

```text
prepare_concepts(concepts)            # precompute text embeddings / token ids / centroids
embed_audio(clips) -> (N, d)          # embeddings for embedding-space baselines
concept_logits(clips) -> (N, C)       # raw scores; softmax over C is p(·|a)
anchor_logits() -> (C, C)             # text-only concept neighbourhoods
concept_embeddings() -> (C, d)|None   # optional shared-space concept vectors
clear_cache()                          # for honest latency benchmarks
info() -> BackendInfo
```

Three implementations are shipped.

**Synthetic simulator.** A deterministic NumPy model for tests, CI, and the offline demo. Each concept owns a Gaussian cluster in `R^d` (default `d = 32`), generated from a stable hash of the concept id, and the concept head is an RBF softmax `−‖z − μ_c‖²/(2σ²)` with `σ = 3` and per-dimension embedding noise `1.5–2.0`. The resulting manifold is genuinely curved, so geodesic and Euclidean rankings can disagree; this is the reference implementation used by the geometry tests and by `frad demo`. It is **not** a semantic audio model: clip content is only used to derive a deterministic fallback embedding for unlabelled clips. The demo is explicitly labelled a pipeline fixture, not evidence.

**CLAP.** `laion/clap-htsat-unfused`, 512-dimensional shared audio–text space, HTS-AT audio encoder [R21], contrastive training [R19, R20]. For each concept, three prompt templates (`"the sound of {label}"`, `"a recording of {label}"`, `"{label}"`) are encoded, L2-normalised, averaged, and re-normalised, producing `T ∈ R^{C×512}`. Concept logits are cosine similarities `z_a · t_c`; anchors are the concept–concept cosine matrix. The learned CLAP logit scale is 18.66 (the exponential of a scalar parameter), which corresponds to a native temperature of `1/18.66` used as the prior before calibration. This is the real-time backend: one forward pass per clip, 37.7 ms median on MPS (§6.6).

**Qwen2-Audio.** `Qwen/Qwen2-Audio-7B-Instruct`, bf16 on MPS [R22]. For each clip the backend builds one chat turn containing the audio and the decision prompt `"The sound is"`, applies the chat template with a generation prompt, runs a single forward pass without KV cache, reads the logits at the last non-padding position, and gathers the logits of the first token of every concept. The softmax over those `C` gathered logits (after temperature calibration and smoothing) is `q(a)`. Text anchors use the prompt `"A sound of {label} most strongly evokes the concept"` and the same gathering. Concept tokens are validated to be **single-token and unique**; a collision aborts preparation with an explicit error rather than silently building an ambiguous manifold. This is the most faithful backend — the manifold point is the model's own next-token distribution — and the slowest: 2.0–3.9 s per clip depending on thermal state (§6.6).

**Table 3 — Backend comparison.**

| Property | synthetic | CLAP | Qwen2-Audio |
|---|---|---|---|
| Source of `f(a)` | RBF over simulated clusters | cosine with text embeddings | next-token logits |
| Shared text space | simulated | yes (512-d) | no |
| Real audio semantics | no (simulator) | yes | yes |
| Hardware | any CPU | CPU / MPS / CUDA | CPU / MPS / CUDA (7B) |
| Inference latency (M2 Max) | <1 ms | 37.7 ms | 1.97–3.87 s |
| Concept distribution | softmax(−d²/2σ²) | softmax(cos / T) | softmax(gathered logits / T) |
| Calibration | fitted | fitted (hits 0.05 clip) | fitted (T≈1.2) |
| Smoothing | 0 | 0 | 0.15 |
| Anchor default | prototype | prototype | text |
| Role in the paper | tests, CI, demo | real-time evidence | faithful/offline evidence |

### 4.5 The geometry engines

Two engines coexist, with distinct jobs.

**Exact simplex engine (`geometry/simplex.py`).** Implements every formula of §3.4–3.5 in closed form: floor and normalise, distance matrix, geodesic, chordal and Euclidean paths, log/exp maps, tangent projection, parallel transport, loop transport, spherical excess, holonomy, entropy, KL, and random sampling. It is the engine used by every association observable, experiment, CLI command and API endpoint. Because the formulas are closed-form, it has no convergence parameters and cannot silently fail to converge.

**Numerical pullback engine (`geometry/riemannian.py`).** Implements a generic low-dimensional Riemannian manifold with a callable metric: finite-difference Christoffel symbols, geodesic boundary-value problems by collocation with `scipy.optimize.least_squares`, exponential/logarithm maps by ODE integration and shooting, parallel transport along discretised paths, sectional curvature from the Riemann tensor, and curvature estimated from holonomy. Its purpose is *diagnostic*: it checks the connection implementation against manifolds with known curvature (flat, radius-1 sphere, hyperbolic plane), and it can analyse the pullback geometry of a chart `θ → q(θ)` when a closed form is unavailable. It is not on the latency-critical path.

**Validation, not assumption.** The test suite checks: distance symmetry and non-negativity; geodesic endpoint interpolation; arc length equals distance (`~10⁻⁹`); `exp(log(r)) = r` (`~10⁻¹⁰`); transport norm preservation; transport involution; holonomy equals spherical excess on random triangles (relative error `< 10⁻⁸`); small-triangle curvature estimate `0.25`; chordal ≤ Fisher; the known curvatures of the three test manifolds (`0`, `1`, `−1` to `10⁻³`); and the g-orthogonality of the tangent projection. These are identity tests, not golden-value tests, so they remain meaningful if refactored.

### 4.6 Concept vocabulary and calibration pipeline

The vocabulary is a YAML file: a list of concepts with `id`, `label`, optional `token` (single-word surface form for language-model scoring), category, description, and aliases, plus prompt templates. `core50` contains 50 concepts in six categories, with explicit single-token fields chosen so that the Qwen tokenizer maps every concept to a unique token. The concept set has a content fingerprint used to invalidate caches and to validate persisted state.

The fitting pipeline is:

```mermaid
flowchart TD
    A["labelled training clips"] --> B["raw concept scores f(a)"]
    B --> C["temperature scaling<br/>minimise NLL"]
    C --> D["calibration report<br/>NLL · ECE · usable flag"]
    D --> E["calibrated distributions q(a)"]
    E --> F{"anchor mode"}
    F -->|prototype| G["per-concept sqrt barycentre"]
    F -->|text| H["text-only concept anchors"]
    F -->|one-hot| I["smoothed vertices"]
    G --> J["prior π = mean q(a)"]
    H --> J
    I --> J
    J --> K["AssociationSpace<br/>distances · paths · observables"]
```

The calibration report is a gate, not a decoration. If it is unusable, experiment 1 logs a warning and the report marks the run as diagnostic. On CLAP the fitted temperature is `0.05` (the clip), NLL improves from 3.50 to 0.49 and ECE from 0.81 to 0.05, so calibration is effective but the head remains extremely confident; the report states the consequence for absolute strength values (§6.3, §8.2).

### 4.7 The association layer

`AssociationSpace` is the single object used by the CLI, the HTTP service and the experiment harness. It exposes:

- `q(clips)` and `q_one(clip)`, with a composite cache key (waveform hash + label + `metadata.concept_id` + hash of any simulated embedding) so that two clips with identical waveforms but different metadata cannot collide;
- `distances(clips, metric)` for `fisher`, `euclidean`, `chordal`, `embedding`;
- `associate(clip, top_k)` returning ranked `ConceptScore` objects (probability, distance, strength, prior, category, rank);
- `association_path(clip, concept, method)` for `geodesic`, `euclidean`, `chordal`, and `relaxation`;
- `holonomy(concept_ids)`, `holonomy_stability(...)`, `directionality(...)`, `drift_angle(...)`, `path_surprise(...)`;
- `geometry_report()`, `info()`, `save_state(path)`, `load_state(path)`.

State persistence writes a compressed `.npz` containing anchors, prior, temperature, anchor mode, concept ids, concept fingerprint, and the calibration report. Loading validates that the vocabulary matches. This is the deployment boundary: fitting is offline, serving is stateless with respect to the model except for the loaded weights and state.

### 4.8 Deployment surfaces

**CLI.** `frad info`, `doctor`, `concepts`, `analyze`, `associate`, `geometry`, `exp1`, `fit`, `benchmark`, `demo`, `serve`. Every command supports `--json` where a machine-readable result is meaningful. `doctor` checks the interpreter, dependencies, concept file, backend availability and MPS/CUDA without downloading weights.

**HTTP service.** FastAPI with ten routes: `/health`, `/info`, `/concepts`, `/metrics`, `/analyze`, `/analyze/upload`, `/associate`, `/associate/upload`, `/geometry/geodesic`, `/geometry/holonomy`. Model inference is serialised by a lock; geometry is fast enough that the lock is not the bottleneck. Errors are mapped to structured JSON (`FradError` → 400), and every response carries `X-Process-Time-Ms`.

```mermaid
sequenceDiagram
    participant C as client
    participant A as FastAPI
    participant S as AssociationService
    participant M as model backend
    participant G as Fisher–Rao geometry
    C->>A: POST /analyze {audio_path, top_k}
    A->>S: analyze(...)
    S->>S: decode + resample + trim
    S->>M: concept_logits(clip)
    M-->>S: f(a) ∈ R^C
    S->>G: softmax(f/T), smooth, floor
    G-->>S: q(a) ∈ Δ^(C−1)
    S->>G: d_FR(q, anchors), strengths
    G-->>S: ranked scores
    S-->>A: JSON {entropy, top_concepts, ...}
    A-->>C: 200 + X-Process-Time-Ms
```

**Deployment lifecycle.**

```mermaid
flowchart LR
    A["offline: labelled manifest"] --> B["frad fit<br/>calibrate · anchors · prior"]
    B --> C["state .npz<br/>temperature · anchors · fingerprint"]
    C --> D["frad serve<br/>load backend + state"]
    D --> E["/health · /info · /metrics"]
    D --> F["/analyze · /associate · /geometry"]
    F --> G["audit logs · latency · error rate"]
    G --> H{"drift or vocab change?"}
    H -->|yes| B
    H -->|no| F
```

**Packaging.** `uv build` produces a 1.9 MB wheel that bundles the default vocabulary, the demo manifest and audio fixture, and the YAML presets under `frad/_data`. `AppConfig.resolve_path` resolves `data/…` and `configs/…` against the working directory first, then the repository, then the package data, so a deployment can override the vocabulary without rebuilding. The wheel was installed into a clean virtual environment outside the repository and `frad demo` was verified to run. A CPU-only `Dockerfile` (`python:3.12-slim`, non-root user, healthcheck, `uvicorn --factory`), `docker-compose.yml`, `Makefile`, `scripts/smoke.sh` and `scripts/run_all.sh` are included.

### 4.9 Reproducibility and artifacts

Every experiment writes a JSON (source of truth), a Markdown report rendered from that JSON, and a per-trial CSV. The JSON records the platform, Python version, configuration blocks, data sizes, fit report (temperature, NLL, ECE, notes), both endpoints, ranking metrics, directionality, holonomy, latency, examples, and the verdict. Runs are deterministic for a fixed seed and dataset apart from floating-point non-determinism in model inference. The concept fingerprint and the configuration are part of the artifact, so a result cannot be silently attributed to a different vocabulary.

### 4.10 Testing strategy

The suite contains 156 tests (plus one environment-gated ESC-50 test that is skipped when the corpus or `FRAD_ESC50` is absent). Categories:

- **Geometry identities:** distance, geodesic, exp/log, transport, holonomy, curvature recovery on known manifolds.
- **Concept and calibration:** YAML validation, duplicate rejection, subset semantics, temperature recovery, ECE improvement, rejection of degenerate inputs.
- **Backends and model:** shapes, determinism, anchor geometry, cache keys, calibration effect.
- **Data:** manifest round-trip, split determinism, demo generation, synthetic ESC-50/Speech-Commands fixtures, safe archive extraction.
- **Dynamics and observables:** KL monotonicity, velocity sums to zero, convergence, drift-angle range, strength monotonicity, holonomy consistency.
- **Manifold:** fitted synthetic space, distances, paths, ranking, state round-trip.
- **Experiment:** stratified split leakage checks, McNemar sanity, artifact generation.
- **API and CLI:** health, analyze, upload, associate, holonomy, error paths, in-process CLI commands.

Two bugs found by the test suite during development are worth recording because they illustrate the value of identity tests: the tangent projection initially used the wrong g-orthogonal complement (`1` instead of `q`), and the pullback curvature estimator assembled a broken loop and plateaued at `K ≈ 0.91` on the unit sphere instead of converging to 1. Both are now regression tests.

---

## 5. Experimental methodology

### 5.1 Datasets and sampling

**CLAP / ESC-50.** ESC-50 has 2,000 clips in 50 classes [R23]. The run samples 25 of 40 clips per class deterministically (seed 0), giving 1,250 clips and 50 classes. The sample is class-balanced by construction.

**Qwen / ESC-50→core50.** Qwen is a 7B model and cannot process 1,250 clips in a reasonable time, so the run uses the 30 ESC-50 categories that map onto the `core50` vocabulary (dog→barking, rain→rain, engine→engine, …) and 6 clips per class, giving 180 clips and 30 concepts. The mapping is explicit in `scripts/run_real_experiment.py`; two category names were corrected during development (`thunderstorm`, `door_wood_knock`), and the reported run uses the corrected 30-category mapping. The class-balanced sampling means the concept prior is close to uniform, which is relevant to P3.

### 5.2 Splits, fitting, and anchors

Each run performs its own deterministic stratified split: for each concept, shuffle its clips with the configured seed and assign `max(min_train_per_concept, round(train_fraction · n))` to train, capped at `n − 1` so every class has at least one test clip. The default `train_fraction = 0.5`. This gives 600/650 for CLAP and 90/90 for Qwen. Using the run's own split (rather than a dataset fold) guarantees that test clips are never used for temperature fitting or anchor estimation; it also means the split is not the official ESC-50 fold split, which is a reproducibility trade-off recorded in the artifacts.

Fitting then proceeds as in §4.6: temperature scaling on the train split, prototype anchors (CLAP) or text anchors (Qwen), and the empirical prior. The baseline is selected by configuration: embedding cosine for CLAP, Euclidean-in-probability for Qwen (Qwen has no shared text space).

### 5.3 Endpoints and statistics

**Endpoint (i): paired distractor trials.** For each of `n_trials` trials, draw a test clip, its true concept, and `K` distractors uniformly without replacement; shuffle the candidate set; each method chooses the candidate with the smallest distance. Correctness is paired on the same trial set. The primary setting is `K = 1` (the classic two-alternative design); a "hard" setting with `K = 5` is run on the same fit to probe for ceiling effects.

**Endpoint (ii): full-ranking top-1.** For every test clip, rank all `C` concepts and check whether the true concept is first. Correctness is paired per test clip. This endpoint does not saturate when a model is highly accurate, and it is the endpoint that carries the CLAP evidence.

**Exact McNemar test.** Let `b` be the number of trials where Fisher–Rao is correct and the baseline wrong, `c` the reverse. Under the null hypothesis of equal accuracy, `b ~ Binomial(b + c, 0.5)`. The two-sided exact p-value is computed with `scipy.stats.binomtest`. The odds ratio `b/c` is reported (with `∞` when `c = 0`). No continuity correction is used because the test is exact.

**Paired bootstrap.** For the accuracy difference, 2,000 bootstrap resamples of the paired trial indices are drawn and the percentile interval is reported; the Qwen run uses 1,000 because of the smaller sample. The interval is a measure of effect size, not a substitute for the exact test.

**Ranking metrics.** Top-1, top-3, mean reciprocal rank (MRR), normalised MRR, and mean/median rank of the true concept are reported for every metric. These are descriptive; the inferential test on the ranking endpoint is McNemar on top-1 correctness.

**Effect size.** Cohen's `h = 2 arcsin√p₁ − 2 arcsin√p₂` is reported for the accuracy difference, together with the raw difference and its bootstrap interval.

### 5.4 Decision rule, multiplicity, and power

The decision rule is declared before the run: **SUPPORTED** if either co-primary endpoint reaches `p < 0.05` with a positive difference; otherwise **NOT SUPPORTED** at that scale. The two endpoints are not α-corrected. This is deliberate — correcting would reduce power in an already small study — but it means the per-endpoint evidence should be read as exploratory rather than confirmatory. The report states this explicitly and does not switch the primary endpoint after seeing results.

Power is the binding constraint on the small Qwen run. With `n = 90`, McNemar can only reach significance with at least 6 discordant pairs all in one direction (`2·0.5⁶ = 0.03125`). The observed 5/0 discordant pairs give `p = 0.0625`: consistent in direction but one pair short of significance. This is exactly the kind of outcome that must not be "fixed" by re-running until significant, and it is reported as a negative result. A properly powered Qwen study needs on the order of 300–600 test clips, or a stronger manipulation (more distractors, harder classes).

### 5.5 Latency methodology

Latency is split into two quantities that are routinely conflated.

**Geometry latency** is measured on a warm distribution `q(a)`: one clip to one anchor, one clip to all anchors, a 17-point geodesic, a holonomy triangle, and a full relaxation flow. These operations are pure NumPy on `C`-dimensional vectors and are measured with 100 repetitions (10–25 for the ODE flow).

**Inference latency** is measured separately with **all caches cleared**: the model-level logit and `q` caches, and the backend-level embedding/token caches. Without this, the benchmark measures dictionary lookup rather than inference — a bug found during development and fixed. The reported CLAP inference is 37.7 ms; the reported Qwen inference is 1.97 s in the primary run and 3.87 s in the hard run, the difference reflecting thermal throttling under sustained load. The hardware is stated in every artifact.

### 5.6 Diagnostics reported with every run

- Calibration: temperature, NLL before/after, ECE before/after, mean confidence, mean entropy, `usable` flag and notes.
- Anchor entropy and prior entropy.
- Directionality mean and fraction positive.
- Holonomy: number of triples, mean absolute angle, mean angle/area, maximum Gauss–Bonnet relative error.
- Latency percentiles and the `within_budget` flags for the 50 ms interactive target.
- Example associations for a few test clips.

### 5.7 Experiment 1 as a flowchart

```mermaid
flowchart TD
    A["dataset: clips + concept labels"] --> B["stratified split<br/>train / test"]
    B --> C["fit on train<br/>temperature T · anchors q_c · prior π"]
    C --> D{"calibration usable?"}
    D -->|no| E["mark run diagnostic<br/>continue, report warning"]
    D -->|yes| F["compute distances on test<br/>Fisher · flat baseline · embedding"]
    E --> F
    F --> G["endpoint i: distractor trials<br/>1 and 5 distractors"]
    F --> H["endpoint ii: full-ranking top-1"]
    G --> I["exact McNemar<br/>paired bootstrap · Cohen h"]
    H --> I
    I --> J{"either endpoint<br/>p < α and Δ > 0?"}
    J -->|yes| K["verdict SUPPORTED<br/>evidence recorded"]
    J -->|no| L["verdict NOT SUPPORTED<br/>retained as result"]
    K --> M["JSON · Markdown · trials CSV"]
    L --> M
    M --> N["docs/results.md<br/>limitations updated"]
```

### 5.8 Human annotation protocol (designed, not executed)

No human study was run. The protocol is implemented so that it can be executed without changing the system:

1. Sample test-split clips and, for each, two candidate concepts (the Fisher–Rao top-1 and a deterministically chosen competitor).
2. Ask annotators which association is more natural, plus a 1–5 naturalness rating for the top-5 list.
3. Store one JSONL row per clip: `{"clip_id": ..., "concept_id": ..., "rating": ..., "annotator_id": ...}`.
4. Run `frad exp1 --human-labels annotations.jsonl`. The scorer computes the mean rank and top-1 rate of the human choice under both metrics, on the test split only; annotations outside the test split are ignored.

The design deliberately separates the *model-vs-label* evidence reported here from the *model-vs-human* evidence that the theory ultimately needs. §9.1 prioritises that study.

---

## 6. Results

### 6.1 Environment

All reported runs were executed on an Apple M2 Max (12 cores, 64 GB unified memory, macOS 27.2.1, CPython 3.12.11). CLAP ran in float32 on MPS; Qwen2-Audio ran in bfloat16 on MPS. The CLAP run used 2,000 bootstrap resamples, the Qwen run 1,000. Seeds are recorded in the artifacts (`seed = 0`). The reported numbers come from the JSON artifacts in `results/`; the Markdown summaries are rendered from those JSON files.

### 6.2 Geometric validation

The geometry is checked at three levels: analytic identities in unit tests, numerical agreement between two independent computations of holonomy, and recovery of known curvatures on test manifolds. Table 4 reports representative measurements.

**Table 4 — Geometry validation.**

| Property | Expected | Measured | Source |
|---|---|---|---|
| geodesic arc length = distance | equality | ≤ 1e-9 relative | test suite |
| `exp_q(log_q(r)) = r` | equality | ~5 × 10⁻¹⁷ max abs | test suite |
| transport preserves norm | equality | ~1e-16 relative | test suite |
| back-and-forth transport is identity | equality | ~2e-16 max abs | test suite |
| holonomy = spherical excess | equality | ≤ 1e-14 on random Dirichlet triangles | test suite |
| small-triangle curvature | 0.25 | 0.250000 (abs error ~1e-6) | test suite |
| flat test manifold curvature | 0 | 0.0 | test suite |
| radius-1 sphere curvature | 1 | 1.000001 (finite differences) | test suite |
| hyperbolic-plane curvature | −1 | −1.0 (finite differences) | test suite |
| real CLAP holonomy/area | 0.25 | 0.2500 (max Gauss–Bonnet rel. error 1.4 × 10⁻¹⁶) | CLAP run |
| real Qwen holonomy/area | 0.25 | 0.2500 (max rel. error 2.1 × 10⁻¹⁵) | Qwen run |
| synthetic demo holonomy/area | 0.25 | 0.2500 (max rel. error 2.7 × 10⁻¹⁶) | demo |

The first two rows are identities that any correct implementation of §3.4 must satisfy. The curvature rows validate the *numerical* pullback machinery against manifolds whose curvature is known independently, so the machinery is not merely self-consistent. The last three rows are the theory's sharp prediction evaluated on real model-induced anchors: the measured holonomy per unit area is `1/4` to floating-point precision. This is a strong implementation check. It is not, by itself, evidence that the geometry describes human association; it is evidence that the computed geometry is the geometry that was defined.

### 6.3 CLAP / ESC-50

The CLAP run is the strongest empirical result. Table 5 summarises both settings and both endpoints.

**Table 5 — CLAP on ESC-50 (1,250 clips, 50 concepts, 600 train / 650 test).**

| Quantity | Primary (1 distractor) | Hard (5 distractors) |
|---|---|---|
| Fisher–Rao accuracy | **0.9967** | **0.9967** |
| Embedding-cosine accuracy | 1.0000 | 0.9833 |
| Difference (Fisher − baseline) | −0.0033 | +0.0133 |
| 95% bootstrap CI | [−0.0100, 0.0000] | [+0.0033, +0.0267] |
| McNemar p (discordant b/c) | 1.000 (0/1) | 0.125 (4/0) |
| Full-ranking top-1: Fisher / baseline | **0.9262 / 0.8523** | same fit |
| Full-ranking difference (95% CI) | **+0.0738** [+0.0538, +0.0969] | — |
| Full-ranking McNemar p (b/c) | **6.1 × 10⁻¹³** (50/2) | — |
| Cohen's h (ranking) | +0.394 | — |
| Top-1 / top-3 / MRR (Fisher) | 0.926 / 0.992 / 0.959 | — |
| Top-1 / top-3 / MRR (baseline) | 0.852 / 0.978 / 0.917 | — |
| Temperature, NLL, ECE, usable | T = 0.05; 3.496 → 0.491; 0.813 → 0.049; true | same fit |
| Directionality mean / fraction positive | +0.0020 / 0.523 | +0.0088 / 0.520 |
| Holonomy mean \|angle\|, angle/area | 26.76°, 0.2500 | same anchors |

**Interpretation.** The pairwise distractor endpoint is at a ceiling: with one distractor, CLAP is correct on 99.7–100% of trials, leaving one discordant pair in 300 and no power. This is not a failure of the theory; it is a failure of the endpoint at this model's accuracy. The full-ranking endpoint, which asks the harder question of identifying the true concept among all 50, has ample headroom and shows a large, consistent effect: Fisher–Rao improves top-1 by **7.4 points**, with 50 trials where it is correct and the embedding baseline wrong versus 2 the reverse, McNemar `p = 6.1 × 10⁻¹³`, odds ratio 25. The MRR improves from 0.917 to 0.959 and the mean rank from 1.27 to 1.11. The effect is not marginal, and it is the endpoint that was pre-declared.

**Calibration.** The fitted temperature is `0.05`, the lower clip. NLL improves by a factor of seven and ECE by a factor of seventeen, so calibration is doing real work, but the head remains extremely confident: mean confidence is near 1 and the `notes` field correctly flags the extreme temperature. The practical consequence is that absolute association strengths `S = e^{−d/τ}` are compressed (many are `~10⁻³`), while distances and rankings remain well defined. A deployment that thresholds on absolute strength should recalibrate `τ` or use rank-based strength; the report says so rather than silently presenting compressed numbers.

**Directionality.** The mean is `+0.002` and 52% of trials have `D > 0` — indistinguishable from zero. This is expected on class-balanced ESC-50: with a near-uniform prior, `Φ` varies little across concepts, so there is almost no potential gradient to measure. P3 is not refuted by this; it is untested by this corpus. A skewed-prior corpus is required.

**Holonomy.** The measured angle/area ratio is exactly `0.25` with machine-precision Gauss–Bonnet agreement. The mean absolute angle across ten top-association triples is 26.76°, i.e. the loops are substantial, not degenerate. This establishes that the geometric observable is well defined and computable on real anchors; it does not yet establish that it predicts an order effect.

### 6.4 Qwen2-Audio: a negative result at this scale

The Qwen run uses 180 clips, 30 concepts, 90/90 train/test, text anchors, and smoothing 0.15. Table 6 reports both settings.

**Table 6 — Qwen2-Audio on the ESC-50→core50 subset (180 clips, 30 concepts, 90 train / 90 test).**

| Quantity | Primary (1 distractor) | Hard (5 distractors) |
|---|---|---|
| Fisher–Rao accuracy | 0.9778 | 0.9333 |
| Euclidean-in-q accuracy | 0.9667 | 0.8889 |
| Difference (95% CI) | +0.0111 [0.0000, 0.0333] | +0.0444 [−0.0222, 0.1111] |
| McNemar p (b/c) | 1.000 (1/0) | 0.289 (6/2) |
| Full-ranking top-1: Fisher / baseline | 0.7778 / 0.7222 | 0.7778 / 0.7222 |
| Full-ranking difference (95% CI) | +0.0556 [+0.0111, +0.1000] | +0.0556 [+0.0111, +0.1000] |
| Full-ranking McNemar p (b/c) | 0.0625 (5/0) | 0.0625 (5/0) |
| Verdict | **NOT SUPPORTED** | **NOT SUPPORTED** |
| Calibration: T / NLL / ECE / usable | 1.21; 0.687→0.666; 0.082→0.096; true | same fit |
| Directionality mean / fraction positive | −0.012 / 0.556 | −0.017 / 0.489 |
| Holonomy mean \|angle\|, angle/area | 12.78°, 0.2500 | same anchors |
| Inference latency p50 | 1.97 s | 3.87 s (throttled) |

**Interpretation.** Every point estimate is in the predicted direction: Fisher–Rao is better on both endpoints in both settings, and all five full-ranking discordant pairs favour Fisher–Rao. But the exact tests do not cross `α = 0.05`. With `n = 90`, McNemar needs six one-sided discordant pairs to reach significance, and the run has five. The correct conclusion is **not supported at this scale**, and the report records it as such. Re-running the experiment with different seeds or more clips until it becomes significant would be p-hacking; the next step is a properly powered replication (§9.2), not a retry.

The contrast with CLAP is instructive. CLAP's 512-d shared space and prototype anchors are highly accurate on ESC-50, so the ranking endpoint has room to separate the metrics. Qwen's first-token distributions are extremely peaked (rain ≈ 0.999), the smoothing flattens them, and the text anchors are coarser; top-1 is lower (0.78), and the sample is five times smaller. The Qwen result is therefore best read as an underpowered pilot, not as evidence against the theory.

### 6.5 Synthetic pipeline fixture

The `frad demo` run (50 concepts × 8 clips = 400 clips, 200/200 split) returns SUPPORTED via the pairwise endpoint: Fisher–Rao 0.890 versus Euclidean 0.815 (`p = 2.75 × 10⁻⁴`), while the ranking endpoint is not significant (`p = 0.42`). The demo exists to validate plumbing — data loading, calibration, anchors, both endpoints, artifacts, CLI, API — in under a second without downloads. It is explicitly not evidence, and the report labels it as such.

### 6.6 Latency

Table 7 reports the latency measured with the cache-bypass methodology of §5.5.

**Table 7 — Latency on Apple M2 Max (MPS).**

| Operation | CLAP p50 / p95 (ms) | Qwen p50 / p95 (ms) |
|---|---|---|
| one clip → one anchor distance | 0.016 / 0.021 | 0.017 / 0.018 |
| one clip → all 50 anchors | 0.008 / 0.008 | 0.008 / 0.009 |
| 17-point geodesic path | 0.323 / 0.352 | 0.336 / 0.340 |
| holonomy triangle | 0.316 / 0.349 | 0.317 / 0.321 |
| relaxation flow (RK4 to KL < 1e-7) | 37.8 | 58.7 |
| model inference, uncached | **37.7 / 37.7** | **1,971 / 2,013** |

The deployment claim is precise: *once `q(a)` exists*, association queries, geodesic paths and holonomy triangles fit a 50 ms interactive budget with three orders of magnitude to spare. The expensive step is the model forward pass, and it differs by a factor of ~50 between the two backends. CLAP is the real-time path; Qwen is an offline validation backend. The relaxation flow (38–59 ms) is an offline diagnostic, not an interactive primitive, and it is reported as such.

### 6.7 Error analysis and what the examples show

Three qualitative observations from the runs.

**The model's top associations are semantically plausible.** In a live CLAP service with a fitted state, a dog-bark clip returns `barking` at probability 0.945; a pure 440 Hz tone returns `alarm clock` as the top concept; Qwen returns `rain` at 0.999 for a rain clip and `barking` at 0.91–0.95 for a dog clip depending on the decision prompt. These are sanity checks, not evidence — but they confirm that the manifold is being built on meaningful distributions rather than numerical noise.

**Metric differences appear where the distributions are ambiguous.** The ranking gain of Fisher–Rao over embedding cosine is concentrated on clips whose concept distribution is spread over several plausible categories. The Fisher metric weights rare-concept directions strongly, so it distinguishes distributions that differ mainly in low-probability mass — exactly the regime where the embedding baseline conflates them. This is consistent with the theory's mechanism, but the report does not claim a causal decomposition; that would require ablation over concept subsets and calibration conditions.

**Near-neutral directionality is a property of the corpus, not a bug.** On balanced ESC-50 the prior is almost uniform, `Φ` is nearly constant, and `D` is near zero. The implementation reports this honestly instead of presenting a near-zero mean as support. The prediction becomes testable only with a skewed-prior corpus.

### 6.8 What the results establish, and what they do not

**Established.** (i) The Fisher–Rao geometry of the simplex can be implemented exactly, and its sharp prediction `Θ/A = 1/4` holds to machine precision on real model-induced anchors. (ii) On a strong frozen audio–text model and a standard corpus, geodesic association ranking substantially and significantly outperforms the flat embedding baseline on the full-ranking endpoint. (iii) The geometry is fast enough for interactive use once the model embedding exists. (iv) The system can be fitted offline and served as a real HTTP service.

**Not established.** (i) That the same advantage holds for Qwen at a powered sample size. (ii) That geodesic strength predicts human naturalness judgements (no human study). (iii) That directionality predicts asymmetric retrieval (P3). (iv) That holonomy predicts order dependence (P4). (v) That the result generalises beyond one corpus, one split, and two models. (vi) That the framework describes human cognition rather than model behaviour. These are the boundaries of the current evidence and the targets of §9.

---

## 7. Discussion: innovations and advantages

### 7.1 Conceptual innovation: association as a geometric object, not a metaphor

The central move is to stop treating "association" as a score or a nearest neighbour and to define it as a path on a manifold whose metric is derived from the model's own uncertainty. This changes the type of the object: association strength becomes a length, direction becomes a drift, order dependence becomes holonomy, and multi-step association becomes path composition. Each of these is a quantity with units, identities, and testable relations, rather than a product of ad hoc similarity heuristics.

The choice of the *predictive distribution* as the state is what makes the manifold canonical. A raw embedding space has no preferred metric: Euclidean, cosine, Mahalanobis, and hyperbolic metrics are all defensible, and results depend on the choice. A probability simplex has a canonical metric, unique under sufficient-statistic invariance [R10]. The theory therefore does not need to learn or justify a metric; it inherits one from probability theory. Whether that inherited geometry is the *useful* one for association is an empirical question, which is exactly what experiment 1 asks.

### 7.2 Mathematical innovation: exactness plus a dynamical completion

Most applications of information geometry to representation learning approximate the metric (diagonal Fisher, low-rank Fisher, sampled curvature). FRAD does not approximate anything at the simplex level: because the simplex is isometric to a sphere, distance, geodesics, transport, curvature and holonomy are closed-form. This has three consequences:

1. **No convergence failures.** The geometry cannot silently fail to converge; there are no step sizes, tolerances, or shooting initialisations on the critical path.
2. **Sharp predictions.** Constant curvature is a theorem, not a fit. The identity `holonomy = area/4` is checkable to machine precision, which turns an abstract geometric claim into a numerical test.
3. **Speed.** The full association query, path and holonomy are sub-millisecond on a laptop.

The dynamical completion is the second mathematical contribution. The geodesic answers "shortest path", but association also has a natural gradient flow (the replicator equation). The angle between the two is a genuine observable that the metric alone cannot express, and it formalises the intuition that association is pulled towards typical concepts. The theory therefore has both a kinematic layer (geodesics) and a dynamic layer (natural-gradient relaxation), which is what the original research question demanded.

### 7.3 Methodological innovation: correct baselines and honest endpoints

Two methodological choices are, in the author's view, as important as the theory.

**Chordal distance is not a baseline.** Because chordal and Fisher–Rao distances are monotone transforms of the same Bhattacharyya coefficient (§3.12), a "geodesic versus Euclidean" experiment using √-probability coordinates is guaranteed to produce identical rankings. Any apparent difference would be a tie-breaking artifact. FRAD proves this, excludes chordal from the inferential comparison, and uses Euclidean-in-`q` and embedding cosine instead. This closes a trap that a less careful implementation would have fallen into, and it is enforced in code and tests.

**Two co-primary endpoints, declared in advance.** The pairwise distractor design is psychologically natural but saturates for accurate models; the full-ranking design is harder and retains power. Declaring both before the run, reporting both, and refusing to switch the primary after seeing results is what makes the CLAP result credible despite the pairwise ceiling. It is also what makes the Qwen negative result reportable rather than embarrassing.

### 7.4 Engineering innovation: a theory that ships

The system is not a notebook. It has three interchangeable backends, a calibration pipeline, exact and numerical geometry engines, a 156-test suite, a CLI, an HTTP service, a persisted-state deployment path, a Docker image, and a wheel that runs outside the repository. The wheel bundles its default vocabulary and configuration, and a clean-environment install was verified to run `frad demo`. The API was exercised live with a fitted CLAP state: a dog-bark clip returns the correct top concept, and `/health`, `/metrics`, upload and error paths behave as documented.

This matters for the research programme, not just for software quality: a theory whose quantities cannot be computed in a deployment setting cannot be used to audit or steer a real system, which is the motivating application.

### 7.5 Advantages over the closest prior systems

Table 8 expands Table 1 with the specific advantage each comparison exposes.

**Table 8 — What FRAD adds relative to each prior line.**

| Prior line | What it establishes | What FRAD adds | Why the addition matters |
|---|---|---|---|
| H3 [R3] | Gaussian timbre family is hyperbolic under Fisher–Rao | a categorical concept manifold, an explicit vocabulary, geodesic association paths, loop holonomy, and a deployable pipeline | H3 explains the geometry *inside* a timbre model; FRAD explains *transitions between concepts* and tests them |
| MIG [R4] | audio spectra as statistical entities; metric-ball segmentation; similarity | a conditional distribution over *concepts*, a connection-derived path, directionality, holonomy, and a falsifiable association endpoint | MIG analyses signals; FRAD analyses meaning transitions |
| Indra [R5] | concepts as Yoneda relational profiles; uniqueness/completeness | dynamics: paths, lengths, transport, relaxation; an explicit probability model and metric | Indra says what a relation *is*; FRAD says how association *moves* and what it costs |
| SheafAlign [R6] | sheaf-theoretic consistency constraints for multimodal alignment | a generative geometry of association; holonomy as a measurable loop twist of a concept triangle | SheafAlign aligns representations; FRAD characterises path dependence of meaning |
| kNN / cosine probing (standard practice) | a ranking score in an embedding space | a canonical metric derived from model uncertainty, strength with units, direction and loop observables, calibration reporting | standard practice has no principled distance, no dynamics, and no way to diagnose why an association is odd |

The comparison is not "our system beats theirs on their task". Each prior line is solving a different problem, and several are deeper on their own ground. The claim is that FRAD fills a specific gap — the *dynamical* link between a model's predictive distribution and observable association behaviour — and that it does so with exact mathematics, a working system, and a declared falsification rule.

### 7.6 Practical implications

For a deployed audio assistant, the system provides four capabilities that engineering practice currently lacks:

1. **A calibrated association score with a geometric meaning.** `S = e^{−d/τ}` is not an arbitrary similarity; `d` is an information-geometric length, and its additivity makes chain costs meaningful.
2. **A diagnosis pathway.** If an association is unreasonable, the system reports the calibration report, the anchor entropy, the distance, the path, and the holonomy, which together distinguish "the head is miscalibrated" from "the concept is far" from "the loop is strongly twisted".
3. **A latency budget.** Geometry is sub-millisecond; only the model forward pass is expensive, which tells an engineer exactly where to optimise (quantisation, batching, distillation of the embedding model).
4. **An audit trail.** Every artifact contains the concept fingerprint, configuration, calibration report, and trial-level predictions, so a result can be reproduced or challenged.

---

## 8. Limitations and threats to validity

A technical report that only lists strengths is not useful. This section is deliberately adversarial.

### 8.1 The predictive-state assumption is a strong idealisation

`q(a)` is the model's distribution over a *fixed vocabulary*, not the model's full semantic state. If the true association depends on concepts outside the vocabulary, or on compositional structure the vocabulary cannot express, the manifold is a projection and the geometry inherits the projection's distortions. This is not a small caveat: it means the theory is about *the model as interrogated through a vocabulary*, not about the model's latent semantics in general.

### 8.2 Calibration and smoothing materially shape the geometry

The CLAP run hits the temperature clip (`T = 0.05`). The Qwen run requires `smoothing = 0.15` to avoid vertex collapse. Both are modelling choices that change distances. The calibration report makes them visible, but it does not eliminate the dependence. A different calibration (Dirichlet calibration [R33], isotonic regression, or a learned smoothing) would change the numbers, possibly the ranking. The framework's claims are therefore conditional on the calibration procedure, and the report should be read that way.

### 8.3 Labels are a proxy for "natural association"

Experiment 1 uses the dataset label as the ground truth for the "natural" association. This is convenient but not the same construct as human association: a clip labelled "dog" may naturally evoke "bark", "pet", "fear", or "park", and the dataset label picks one. A method can win the label game while losing the association game. The human annotation protocol (§5.8) exists precisely to close this gap, and it has not been executed. Until it is, P1 is evidence about *classification consistency*, not about association naturalness.

### 8.4 Vocabulary dependence

Changing the concept set changes the manifold, the anchors, the prior, and the distances. The 50-concept `core50` vocabulary is curated by hand; it is not learned, and it is English-centric. The Qwen token constraints (single-token, unique) further shape it. Comparisons across papers that use different vocabularies are therefore not directly comparable, even if they use the same audio model.

### 8.5 Statistical limitations

The evidence rests on one corpus, one split, and one model per run. The CLAP effect is large and highly significant, but it is not a cross-validated estimate. The Qwen run is underpowered (`n = 90`). The two endpoints are not α-corrected. There is no mixed-effects analysis over clips, no cross-validation over folds, and no equivalence testing. The bootstrap intervals quantify sampling variability of the accuracy difference, not model or corpus variability. These are substantial limitations for a claim of the form "geodesic association is better".

### 8.6 P2, P3, P4 are implemented but not validated

Strength is defined and computed, but its correlation with human naturalness has not been measured. Directionality is near zero on balanced corpora and has not been tested on a skewed prior. Holonomy is exact but has not been tied to an independent order-effect measurement. The report is careful to call these *observables*, not *findings*. The geometric identity `Θ = E` validates the implementation; it does not validate the psychological interpretation.

### 8.7 Curvature is a prediction, not a free diagnostic

Because the simplex has constant curvature, there is no "curvature anomaly" to discover at the simplex level: any correct computation yields `1/4`. The pullback machinery can analyse non-constant metrics in embedding coordinates, but the theory's own curvature is fixed. This is a strength for falsifiability and a weakness for diagnosis: a clinician hoping to read "the curvature is off" from a bad association will not find it here. Deviations can arise from estimation noise, and a stability analysis (perturbing anchors and recomputing holonomy) is implemented, but the framework does not currently offer a validated curvature-based pathology detector.

### 8.8 Local versus global geometry

The empirical claim concerns the region of the simplex visited by the model on a corpus. The theory is global on the simplex, but the data are local. Statements about "the geometry of audio concepts" in general are not licensed. Concept drift, domain shift, and new vocabularies can move the effective manifold without changing the model.

### 8.9 Engineering limitations

Qwen2-Audio is a 7B model: 2–4 s per clip on an M2 Max, ~15 GB of weights in bf16, and thermal throttling under sustained load. It is not a real-time component. The CLAP backend is 37.7 ms per clip but is a 512-d contrastive model with the known limitations of contrastive audio–text training. The service has no authentication and is single-process with a global inference lock; production deployment requires a TLS/auth proxy and, for throughput, batching or model serving infrastructure. MPS-specific numerical behaviour (float32 fallbacks, cache invalidation) is handled but adds complexity. The concept fingerprint, cache keys, and state validation were hardened during development after real bugs (metadata-insensitive cache keys, a broken curvature loop), which is a reminder that the engineering surface is not trivial.

### 8.10 Ethical and safety considerations

Association is a semantic construct with social content; a model's associations can encode bias (e.g. associating a speaker's accent with a concept). The framework can *measure* such associations, and could be used to audit them, but it can also be used to steer them. Because the system reports calibrated distributions and geometric quantities rather than only top-1 labels, it is better suited to auditing than a black-box generator — but it is not a bias detector by itself, and any deployment that uses it to personalise associations needs consent, provenance, and human oversight.

---

## 9. Future work

The roadmap is ordered by expected scientific value per unit of effort.

### 9.1 A preregistered human study (highest priority)

Run the protocol of §5.8 on 300–500 test clips with 3–5 annotators, pre-register the endpoint (mean rank of the human choice under each metric, plus a paired bootstrap), and report inter-annotator agreement. This is the only way to test P1 as a claim about *association naturalness* rather than label consistency. A pilot with 100 clips is enough to estimate variance and power the full study.

### 9.2 Sequential conditioning and the order-effect test of P4

Extend the Qwen backend to multi-turn concept conditioning: condition the model on `a`, then on concept `b`, then ask for the next-concept distribution, and compare the orders `a→b→c` and `a→c→b`. The divergence between the two final distributions is an independent order-effect observable. Predict a positive correlation with the holonomy angle `Θ` of the triangle `(a,b,c)`, with a slope consistent with `K = 1/4`. This is the most direct behavioural test of the loop structure and the natural next experiment.

### 9.3 Statistical and estimation upgrades

- Cross-validated (k-fold) evaluation instead of a single split, with per-fold effect sizes.
- Mixed-effects or hierarchical models over clips and concepts.
- A bootstrap over calibration clips to propagate temperature and anchor uncertainty into distances and holonomy.
- Multiple-comparison control (Benjamini–Hochberg [R41]) or a single pre-registered primary endpoint in future studies.
- Equivalence testing for negative results, so that "not significant" can be distinguished from "equivalent".

### 9.4 Larger and more efficient Qwen evaluation

The Qwen pilot needs 300–600 test clips and a protocol that reduces per-clip cost: batched forward passes, KV-cache reuse for the shared audio prefix, quantisation (int8/int4), or distillation of the audio-conditioned concept head. The goal is a powered replication of the CLAP effect on the most faithful backend.

### 9.5 Theory extensions

- **α-connections and dual geometry.** The Fisher–Rao metric is the self-dual case of the Amari α-family [R11, R12]. The e- and m-connections give different geodesics; comparing them would formalise the difference between "informational shortest path" and "exponential-family straight line".
- **Non-constant metrics.** The pullback machinery can analyse a chart `θ → q(θ)` with a learned or estimated metric. A natural extension is a metric that combines Fisher information with an embedding-space prior, with curvature as a diagnostic of distortion rather than a fixed constant.
- **Uncertainty over distributions.** Replace the point estimate `q(a)` with a Bayesian posterior (e.g. Dirichlet) and study the induced geometry of the posterior; the metric becomes a Fisher–Rao metric on a higher-dimensional manifold.
- **Temporal manifolds.** For music and continuous audio, define association between *trajectories* rather than points, using path signatures or geodesic regression [R42].

### 9.6 Steering and intervention

The practical goal is controllable association. Two directions follow naturally: (i) find the minimal perturbation of `q` that changes a target association while leaving others stable (a constrained optimisation on the simplex); (ii) lift that perturbation back to the embedding space and verify it causally. The geometry gives the objective (geodesic displacement) and the constraint (preserve other distances); the backend gives the intervention. This is the bridge from measurement to control.

### 9.7 Richer concept structure

Hierarchical vocabularies (WordNet-style hypernymy [R43]), multi-token concepts with full sequence scoring, and multi-modal concept anchors (text + image + audio prototypes) would make the manifold closer to a semantic ontology. The current single-token, flat vocabulary is a simplification that the token-collision checks make visible.

### 9.8 Deployment and monitoring

For production: quantised CLAP on edge devices, batched inference, drift detection on the distribution of `q(a)` and on association rankings, audit logging of calibration and holonomy, and a safety layer that flags associations whose strength or directionality crosses configured bounds. The current service is a correct single-process reference; a production deployment needs these operational additions.

```mermaid
flowchart LR
    subgraph NOW["now: v1.0"]
        A1["exact geometry"] --> A2["CLAP + Qwen backends"]
        A2 --> A3["exp1 + honest reporting"]
        A3 --> A4["CLI · API · Docker · wheel"]
    end
    subgraph NEXT["next 6–12 months"]
        B1["preregistered human study"] --> B2["powered Qwen replication"]
        B2 --> B3["sequential conditioning + P4"]
        B3 --> B4["uncertainty propagation"]
    end
    subgraph LATER["later"]
        C1["α-connections and dual geometry"] --> C2["steering / intervention"]
        C2 --> C3["temporal + hierarchical manifolds"]
        C3 --> C4["production monitoring and safety"]
    end
    A4 --> B1
    B4 --> C1
```

---

## 10. Conclusion

This report has argued that association can be defined, computed, and tested as geodesic dynamics on the Fisher–Rao manifold of a model's predictive concept distributions. The theory is exact: the simplex is a spherical cap, distances are Bhattacharyya angles, geodesics and transport are closed-form, curvature is `1/4`, and holonomy equals spherical excess. The system is complete: three backends, a calibration and anchor pipeline, exact and numerical geometry, an experiment harness with paired statistics, a CLI, an HTTP service, persisted state, a Docker image, and a wheel that runs outside the repository. The evidence is real but preliminary: on CLAP/ESC-50, geodesic ranking is 7.4 points better than the flat embedding baseline on the all-class endpoint (`p = 6.1 × 10⁻¹³`); on Qwen2-Audio, the direction is consistent but the 90-clip study is underpowered and returns a negative result (`p = 0.0625`), reported as such.

The honest summary is that FRAD establishes a *computable and falsifiable* bridge between the probabilistic output of an audio–text model and the geometry of association, and provides the first closed-loop evidence that the bridge carries signal. It does not yet establish that the geometry describes human association, that directionality and holonomy predict behaviour, or that the result generalises across models and corpora. Those are empirical questions with clear experiments attached. The value of the framework is that it turns them into questions that can be answered — with lengths, angles, loops, and `p`-values — rather than questions that can only be argued about.

---

## Appendix A — Derivations

### A.1 The Fisher metric as the Hessian of KL

Let `q ∈ int Δ` and `u ∈ T_qΔ` (so `Σu = 0`). For `ε` small enough that `q + εu` stays in the simplex,

```math
\operatorname{KL}(q + \varepsilon u \,\|\, q)
= \sum_c (q_c + \varepsilon u_c)\log\frac{q_c + \varepsilon u_c}{q_c}.
```

Expanding `log(1 + εu_c/q_c) = εu_c/q_c − ε²u_c²/(2q_c²) + O(ε³)` and using `Σu_c = 0`,

```math
\operatorname{KL}(q + \varepsilon u \,\|\, q)
= \varepsilon\sum_c u_c + \frac{\varepsilon^2}{2}\sum_c \frac{u_c^2}{q_c} + O(\varepsilon^3)
= \frac{\varepsilon^2}{2}\,g_q(u,u) + O(\varepsilon^3).
```

Hence `g_q(u,u) = d²/dε² KL(q+εu‖q)|_{0}`, which is the defining property of the Fisher information. Because the Hessian is symmetric and positive definite on the tangent space, `g` is a Riemannian metric.

### A.2 The square-root isometry

Define `ψ(q) = 2√q` componentwise. For a tangent vector `u`,

```math
d\psi_q(u) = \frac{u}{\sqrt{q}},
\qquad
\langle d\psi_q(u), d\psi_q(v)\rangle = \sum_c \frac{u_c v_c}{q_c} = g_q(u,v).
```

Also `‖ψ(q)‖² = 4Σq_c = 4`. The image is the intersection of the radius-2 sphere with the positive orthant; the map is a diffeomorphism onto its image, hence an isometry [R1, R2, R12, R13]. This is the fact that converts every intrinsic computation into a Euclidean computation on the sphere.

### A.3 Geodesics from great circles

On the unit sphere, the geodesic from unit `u` to unit `v` with `Ω = arccos⟨u,v⟩` is the great-circle arc

```math
\tilde\gamma(t) = \frac{\sin((1-t)\Omega)\,u + \sin(t\Omega)\,v}{\sin\Omega}.
```

Since `ψ(q) = 2√q` maps the simplex to the radius-2 sphere and is an isometry, the Fisher–Rao geodesic is the inverse image of `2\tilde\gamma(t)`, i.e. `γ(t) = \tilde\gamma(t)²`. The distance is `2Ω` because the radius is 2. The limiting case `Ω → 0` follows by Taylor expansion and gives the linear interpolation of `√q` and `√r`, squared.

### A.4 Exponential map, logarithm, and transport

Write `u = √q`. A tangent vector `w ∈ T_qΔ` corresponds to a sphere tangent vector `s = w/(2u)`, because `dψ_q(w) = w/√q = 2s` up to the factor from `ψ = 2√q`. The exponential map walks a distance `‖s‖` along the great circle in the direction `s/‖s‖`:

```math
\tilde\gamma(1) = \cos\|s\|\,u + \sin\|s\|\,\frac{s}{\|s\|},
\qquad
\exp_q(w) = \tilde\gamma(1)^2.
```

The logarithm inverts this. Let `v = √r`, `Ω = arccos⟨u,v⟩`; the derivative of the great-circle interpolation at `t = 0` is `(Ω/\sinΩ)(v − \cosΩ\,u)`, so

```math
\log_q(r) = 2u \odot \frac{\Omega}{\sin\Omega}(v - \cos\Omega\,u).
```

Parallel transport on the sphere along the great circle from `u` to `v` is the rotation that maps `u` to `v`; for a tangent vector `s` at `u`,

```math
s' = s - \frac{\langle s, v\rangle}{1 + \langle u, v\rangle}(u + v),
```

which is tangent at `v` (`⟨s',v⟩ = 0`) and norm-preserving. Mapping back with `w' = 2v \odot s'` gives the simplex transport. These formulas are implemented in `SimplexGeometry` and checked by the identities in Table 4.

### A.5 Curvature, spherical excess, and Gauss–Bonnet

A sphere of radius `R` has constant sectional curvature `K = 1/R²` [R1]. With `R = 2`, `K = 1/4`. For a geodesic triangle enclosing area `A` on a surface of constant curvature, Gauss–Bonnet gives

```math
\Theta = K A,
```

where `Θ` is the holonomy angle (equivalently, the angle sum minus `π`). On the radius-2 sphere, `A = R²E = 4E` where `E` is the spherical excess of the unit-sphere triangle formed by the directions `√q_i`. Hence `Θ = E`.

For unit vectors `a, b, c`, the solid angle is given by

```math
\tan\frac{E}{2} = \frac{\sqrt{\det G}}{1 + \langle a,b\rangle + \langle b,c\rangle + \langle c,a\rangle},
\qquad
G = \begin{pmatrix} 1 & \langle a,b\rangle & \langle c,a\rangle \\ \langle a,b\rangle & 1 & \langle b,c\rangle \\ \langle c,a\rangle & \langle b,c\rangle & 1 \end{pmatrix}.
```

The Gram determinant is the squared scalar triple product in the 3-dimensional span of `a, b, c`; if the triangle is degenerate (the three vectors are coplanar through the origin), the determinant vanishes and `E = 0`. This handles the general `C`-dimensional case, where the triangle still lies in a 3-dimensional linear subspace of `R^C`.

### A.6 Natural gradient and the replicator equation

On the simplex, the metric is `G(q) = diag(1/q)` on the ambient space, restricted to `Σw = 0`. For a vector `v ∈ R^C`, the `g`-orthogonal projection of `w = G^{-1}v` onto the tangent space is `w = q \odot (v - \langle q, v\rangle\mathbf{1})`: indeed `⟨q, u⟩_g = Σ u_c = 0` for tangent `u`, so the `g`-orthogonal complement of the tangent space is spanned by `q`.

For `F(q) = KL(q‖r)`, `∇F = log q - log r + 1`, and `⟨q, ∇F⟩ = KL(q‖r) + 1`. Therefore

```math
G^{-1}\nabla F = q \odot (\log q - \log r - \operatorname{KL}(q\|r)),
```

and natural-gradient descent `q̇ = -G^{-1}∇F` gives

```math
\dot q = q \odot (\operatorname{KL}(q\|r) - \log q + \log r).
```

Writing `f_c = \log(r_c/q_c)`, this is `q̇_c = q_c(f_c - \langle q, f\rangle)`, the replicator equation [R38, R39]. The fixed point `q = r` is stable, and `d/dt KL(q‖r) = -⟨∇F, G^{-1}∇F⟩ ≤ 0`, so the flow converges monotonically.

### A.7 Temperature calibration

The negative log-likelihood as a function of `β = 1/T` is

```math
\mathcal{L}(\beta) = -\frac{1}{N}\sum_n \left[\beta f_{y_n}(a_n) - \log\sum_c \exp(\beta f_c(a_n))\right],
```

which is convex in `β` (a log-sum-exp of linear functions is convex, and the negative is convex). The implementation optimises in `log T` with a bounded scalar search, which is numerically stable across many orders of magnitude and avoids the hard constraint `T > 0`.

### A.8 Anchors and the prior

The prototype anchor is the normalised square-root barycentre

```math
\bar\psi_c = \frac{1}{N_c}\sum_{n: y_n = c}\sqrt{q(a_n)},
\qquad
q_c = \frac{\bar\psi_c^2}{\|\bar\psi_c\|^2}.
```

This is the exact Fréchet mean on the sphere only when the points lie on a common great circle; in general it is a first-order approximation to the Karcher mean. It is used because it is closed-form, deterministic, and stable for small within-class spreads. The prior is `π = (1/N)Σ_n q(a_n)`, the model's empirical concept frequency.

### A.9 Numerical regularisation

Three safeguards keep the geometry well defined:

1. **Probability floor.** Every distribution is clipped to `[floor, ∞)` and renormalised, with `floor = 10⁻⁸` by default. This changes geodesic lengths by < `10⁻⁴` relative for non-degenerate distributions.
2. **Tangent projection.** Ambient vectors are projected with `v ↦ v − (Σv)q`, which is exact and idempotent; it is applied before every inner product and transport.
3. **Epistemic smoothing.** For near-deterministic heads, `q ← (1−s)q + s/C` keeps the point away from the simplex boundary, at the cost of a reported bias.

For the numerical pullback engine, the metric is symmetrised and its eigenvalues floored at `10⁻⁹`; the condition number is reported with every curvature estimate so that an ill-conditioned chart is not silently trusted.

---

## Appendix B — Algorithms

**Algorithm 1 — Build the association manifold.**

```text
Input : labelled clips {(a_n, y_n)}, concept vocabulary C, backend B, config
Output: AssociationSpace (q, anchors, prior, calibration report)

1  B.load(); B.prepare_concepts(C)
2  logits ← B.concept_logits({a_n})
3  T ← argmin_T  −mean_n log softmax(logits_n / T)[y_n]
4  report ← {T, NLL_before, NLL_after, ECE_before, ECE_after, usable}
5  for each clip a_n:
6      q_n ← floor(softmax(logits_n / T))
7      if smoothing s > 0: q_n ← (1−s)q_n + s/C
8  if anchor_mode = prototype:
9      for each concept c: q_c ← normalised sqrt-barycentre of {q_n : y_n = c}
10 else if anchor_mode = text:
11     q_c ← softmax(B.anchor_logits()_c / T)
12 else:
13     q_c ← smoothed one-hot
14 π ← normalise(mean_n q_n)
15 return AssociationSpace(q, {q_c}, π, report)
```

**Algorithm 2 — Association query.**

```text
Input : audio clip a, concept vocabulary C, AssociationSpace M, k
Output: ranked concepts, strengths, optional path and directionality

1  q_a ← M.q(a)
2  d[c] ← 2 · arccos(Σ_c' sqrt(q_a[c'] · q_c[c']))   for all c   (vectorised)
3  order ← argsort(d)
4  for c in order[:k]:
5      S[c] ← exp(−d[c] / τ)
6      D[c] ← (Φ(q_a) − Φ(q_c)) / d[c]
7  return [{c, d[c], S[c], D[c]}]
```

**Algorithm 3 — Geodesic path and loop holonomy.**

```text
Input : q_a, q_c, optional concept triple (c1, c2, c3)
Output: path γ(t), length, holonomy angle

1  u ← sqrt(q_a); v ← sqrt(q_c); Ω ← arccos(⟨u,v⟩)
2  for t in linspace(0,1,n):
3      γ(t) ← ((sin((1−t)Ω)u + sin(tΩ)v) / sinΩ)²
4  length ← 2Ω
# holonomy of a triangle
5  for each edge (q_i → q_j):
6      w ← log_{q_i}(q_j); s ← w / (2 sqrt(q_i))
7      s ← s − (⟨s, sqrt(q_j)⟩ / (1 + ⟨sqrt(q_i), sqrt(q_j)⟩)) (sqrt(q_i) + sqrt(q_j))
8      w ← 2 sqrt(q_j) ⊙ s
9  Θ_transport ← oriented angle between w_initial and w_returned
10 E ← 2 atan2(sqrt(det Gram), 1 + ⟨a,b⟩ + ⟨b,c⟩ + ⟨c,a⟩)
11 return length, Θ_transport, E, area = 4E
```

**Algorithm 4 — Experiment 1.**

```text
Input : clips + labels, config (n_trials, n_distractors, α, bootstrap)
Output: JSON report + Markdown + per-trial CSV

1  (train, test) ← stratified_split(clips, labels, train_fraction, seed)
2  M ← Algorithm 1 on train
3  F ← distances(test, M, metric = fisher)
4  B ← distances(test, M, metric = baseline)
5  for trial in 1..n_trials:
6      clip ← sample(test); true ← label(clip)
7      cand ← {true} ∪ sample(C \ {true}, n_distractors); shuffle(cand)
8      pick_F ← argmin_{c∈cand} F[clip, c];  pick_B ← argmin_{c∈cand} B[clip, c]
9  (p_pair, b, c) ← exact McNemar(pick_F == true, pick_B == true)
10 top1_F ← (argmin F[clip, :] == true) for all test clips
11 top1_B ← (argmin B[clip, :] == true)
12 (p_rank, b_rank, c_rank) ← exact McNemar(top1_F, top1_B)
13 CI_pair ← paired bootstrap(pick_F, pick_B); CI_rank ← paired bootstrap(top1_F, top1_B)
14 holonomy ← mean angle/area over top-association triples
15 verdict ← (p_pair < α and Δ_pair > 0) or (p_rank < α and Δ_rank > 0)
16 write artifacts
```

---

## Appendix C — Reproducibility and artifact map

### C.1 Environment

The reported runs used Python 3.12.11, NumPy [R46], SciPy [R47], PyTorch [R44], and Transformers [R45] on an Apple M2 Max (12 cores, 64 GB, macOS 27.2.1). The package declares its dependencies in `pyproject.toml`, with optional extras `clap`, `qwen`, `serve`, `data`, and `dev`. Model weights are downloaded by `transformers` on first use and are not redistributed; ESC-50 is downloaded by the user under its own license and is not redistributed.

### C.2 Commands

```bash
# install (development)
python -m venv .venv && . .venv/bin/activate
pip install -e ".[dev,serve]"

# offline pipeline check (~1 s, no downloads)
frad demo --out results

# tests
PYTHONPATH=src python -m pytest tests -q

# CLAP / ESC-50 (downloads ESC-50 once)
PYTHONPATH=src python scripts/run_real_experiment.py \
    --backend clap --per-class 25 --out results --n-trials 300

# Qwen2-Audio (downloads ~15 GB of weights once; ~9 min)
PYTHONPATH=src python scripts/run_real_experiment.py \
    --backend qwen --per-class 6 --out results --n-trials 200

# fit a serving state and serve it
frad fit --config configs/clap.yaml --manifest labelled.jsonl --state state/clap.npz
frad serve --config configs/clap.yaml --state state/clap.npz --host 127.0.0.1 --port 8000

# build a deployable wheel (bundles defaults)
uv build
```

### C.3 Artifact schema

Each experiment writes `exp1_<backend>_<dataset>_<timestamp>.json` with the following top-level keys:

| Key | Contents |
|---|---|
| `experiment`, `created_utc`, `dataset`, `backend`, `baseline` | identity and provenance |
| `platform`, `config` | Python/OS/hardware; experiment and geometry configuration |
| `data` | `n_clips`, `n_train`, `n_test`, `n_concepts`, `n_concepts_in_test` |
| `fit` | temperature, anchor mode, anchor entropy, calibration report, notes, prior |
| `ranking` | per-metric top-1/top-3/MRR/normalised MRR/mean rank |
| `ranking_test` | full-ranking endpoint: top-1 accuracies, difference, CI, McNemar |
| `primary` | distractor endpoint: accuracies, CIs, McNemar, mean strength margin |
| `directionality`, `holonomy`, `latency`, `examples` | observables and diagnostics |
| `verdict` | supported flag, co-primary endpoint flags, evidence, p-values, CI, effect size |
| `trials` | per-trial rows (also written as CSV) |

### C.4 Repository layout

```text
fisher-rao-association/
├── src/frad/                 # library
│   ├── geometry/             # simplex.py (exact), riemannian.py (numeric)
│   ├── models/               # concepts, calibration, backends, concept_model
│   ├── data/                 # manifest, loaders, demo
│   ├── manifold/             # space.py, observables.py
│   ├── experiment/           # exp1.py, metrics.py, report.py, benchmark.py
│   ├── api/                  # FastAPI app, service, schemas
│   ├── dynamics.py           # natural-gradient / replicator flow
│   └── cli.py                # frad CLI
├── configs/                  # default, clap, qwen_audio presets
├── data/concepts/core50.yaml # 50-concept vocabulary
├── data/demo/                # deterministic fixture audio + manifest
├── docs/                     # theory, architecture, experiment, API, deployment, ...
├── results/                  # JSON/Markdown/CSV run artifacts
├── scripts/                  # run_real_experiment.py, demo assets, smoke tests
├── tests/                    # 156 tests
├── Dockerfile, docker-compose.yml, Makefile
└── pyproject.toml
```

### C.5 Concept vocabulary

`core50` contains 50 concepts with explicit ids, labels, categories, and single-token surface forms. The vocabulary fingerprint `8b81830591750727` is recorded in the reported artifacts. Changing any label, prompt template, or token changes the fingerprint and invalidates persisted state, by design.

---

## Appendix D — Glossary

| Term | Definition |
|---|---|
| **Association path** | The Fisher–Rao geodesic between a clip distribution and a concept anchor. |
| **Anchor** | The distribution `q_c` representing concept `c` on the manifold (prototype, text, or one-hot). |
| **Bhattacharyya coefficient** | `BC(q,r) = Σ_c √(q_c r_c)`; cosine between `√q` and `√r`. |
| **Čencov uniqueness** | The Fisher–Rao metric is the unique (up to scale) sufficient-statistic-invariant metric on the simplex. |
| **Chordal distance** | `‖√q − √r‖`; monotone in `BC`, hence ranking-equivalent to Fisher–Rao. |
| **Directionality** | `D(a,c) = (Φ(q_a) − Φ(q_c)) / d_FR`; signed typicality drift. |
| **Drift angle** | Angle between the natural-gradient flow and the geodesic at the source. |
| **Fisher–Rao metric** | `g_q(u,v) = Σ u_c v_c / q_c`; the Hessian of KL at the diagonal. |
| **Gauss–Bonnet** | For a geodesic triangle on a constant-curvature surface, `holonomy = K · area`. |
| **Holonomy** | Rotation of a tangent vector after parallel transport around a closed loop. |
| **Natural gradient** | `G^{-1}∇f`; steepest descent under the Fisher metric. |
| **Predictive distribution** | `q(a) = softmax(f(a)/T)`, the model's distribution over the concept vocabulary. |
| **Prototype anchor** | Normalised square-root barycentre of the training distributions of a concept. |
| **Replicator equation** | `q̇_c = q_c(f_c − ⟨q,f⟩)`; the simplex form of natural-gradient flow. |
| **Relaxation time** | Hitting time of the natural-gradient flow to `KL < ε`. |
| **Semantic potential** | `Φ(q) = −log ⟨π, q⟩`; surprisal under the concept prior. |
| **Spherical excess** | `E`; for a unit-sphere triangle, `tan(E/2) = √det G / (1 + ⟨a,b⟩ + ⟨b,c⟩ + ⟨c,a⟩)`. |
| **Strength** | `S = exp(−d_FR/τ)`; monotone, additive association score. |
| **Temperature scaling** | Single-parameter calibration `softmax(f/T)` fitted by NLL. |

---

## References

[R1] do Carmo, M. P. (1992). *Riemannian Geometry*. Birkhäuser.

[R2] Lee, J. M. (2018). *Introduction to Riemannian Manifolds* (2nd ed.). Springer.

[R3] Diachenko, M. (2026). *H3: Timbre Space is Isometric to the Poincaré Upper Half-Plane* (preprint). Zenodo. https://doi.org/10.5281/zenodo.20967280

[R4] Cont, A., Dubnov, S., & Assayag, G. (2011). On the information geometry of audio streams with applications to similarity computing. *IEEE Transactions on Audio, Speech, and Language Processing*, 19(4), 837–846. https://doi.org/10.1109/TASL.2010.2066266

[R5] Lu, J., Wang, H., Yang, K., Zhang, Y., Jenni, S., & Fu, Y. (2025). The Indra Representation Hypothesis for Multimodal Alignment. *Advances in Neural Information Processing Systems 38 (NeurIPS 2025)*. https://openreview.net/forum?id=D2NR5Zq6PG

[R6] Ghalkha, A., Tian, Z., Ben Issaid, C., & Bennis, M. (2025). SheafAlign: A Sheaf-Theoretic Framework for Decentralized Multimodal Alignment. arXiv:2510.20540. https://arxiv.org/abs/2510.20540

[R7] Rao, C. R. (1945). Information and the accuracy attainable in the estimation of statistical parameters. *Bulletin of the Calcutta Mathematical Society*, 37, 81–91.

[R8] Fisher, R. A. (1925). Theory of statistical estimation. *Mathematical Proceedings of the Cambridge Philosophical Society*, 22(5), 700–725. https://doi.org/10.1017/S0305004100009580

[R9] Jeffreys, H. (1946). An invariant form for the prior probability in estimation problems. *Proceedings of the Royal Society A*, 186(1007), 453–461. https://doi.org/10.1098/rspa.1946.0056

[R10] Čencov, N. N. (1982). *Statistical Decision Rules and Optimal Inference* (Translations of Mathematical Monographs, Vol. 53). American Mathematical Society.

[R11] Amari, S. (1985). *Differential-Geometrical Methods in Statistics* (Lecture Notes in Statistics 28). Springer.

[R12] Amari, S., & Nagaoka, H. (2000). *Methods of Information Geometry*. American Mathematical Society / Oxford University Press.

[R13] Kass, R. E., & Vos, P. W. (1997). *Geometrical Foundations of Asymptotic Inference*. Wiley.

[R14] Ay, N., Jost, J., Lê, H. V., & Schwachhöfer, L. (2017). *Information Geometry*. Springer.

[R15] Nielsen, F. (2020). An elementary introduction to information geometry. *Entropy*, 22(10), 1100. https://doi.org/10.3390/e22101100

[R16] Amari, S. (1998). Natural gradient works efficiently in learning. *Neural Computation*, 10(2), 251–276. https://doi.org/10.1162/089976698300017746

[R17] Bhattacharyya, A. (1943). On a measure of divergence between two statistical populations defined by their probability distributions. *Bulletin of the Calcutta Mathematical Society*, 35, 99–109.

[R18] Atkinson, C., & Mitchell, A. F. S. (1981). Rao's distance measure. *Sankhyā: The Indian Journal of Statistics, Series A*, 43(3), 345–365.

[R19] Wu, Y., Chen, K., Zhang, T., Hui, Y., Berg-Kirkpatrick, T., & Dubnov, S. (2023). Large-scale contrastive language-audio pretraining with feature fusion and keyword-to-caption augmentation. *ICASSP 2023*, 1–5. arXiv:2211.06687

[R20] Elizalde, B., Deshmukh, S., Al Ismail, M., & Wang, H. (2023). CLAP: Learning audio concepts from natural language supervision. *ICASSP 2023*, 1–5. arXiv:2206.04769

[R21] Chen, K., Du, X., Zhu, B., Ma, Z., Berg-Kirkpatrick, T., & Dubnov, S. (2022). HTS-AT: A hierarchical token-semantic audio transformer for sound classification and detection. *ICASSP 2022*, 646–650. arXiv:2202.00874

[R22] Chu, Y., Xu, J., Zhou, X., Yang, Q., Zhang, S., Yan, Z., Zhou, C., & Zhou, J. (2024). Qwen2-Audio Technical Report. arXiv:2407.10759. https://arxiv.org/abs/2407.10759

[R23] Piczak, K. J. (2015). ESC: Dataset for environmental sound classification. *Proceedings of the 23rd ACM International Conference on Multimedia*, 1015–1018. https://doi.org/10.1145/2733373.2806390

[R24] Gemmeke, J. F., Ellis, D. P. W., Freedman, D., Jansen, A., Lawrence, W., Moore, R. C., Plakal, M., & Ritter, M. (2017). Audio Set: An ontology and human-labeled dataset for audio events. *ICASSP 2017*, 776–780. https://doi.org/10.1109/ICASSP.2017.7952261

[R25] Warden, P. (2018). Speech commands: A dataset for limited-vocabulary speech recognition. arXiv:1804.03209. https://arxiv.org/abs/1804.03209

[R26] Collins, A. M., & Loftus, E. F. (1975). A spreading-activation theory of semantic processing. *Psychological Review*, 82(6), 407–428. https://doi.org/10.1037/0033-295X.82.6.407

[R27] Anderson, J. R. (1983). A spreading activation theory of memory. *Journal of Verbal Learning and Verbal Behavior*, 22(3), 261–295. https://doi.org/10.1016/S0022-5371(83)90201-3

[R28] Nelson, D. L., McEvoy, C. L., & Schreiber, T. A. (2004). The University of South Florida free association, rhyme, and word fragment norms. *Behavior Research Methods, Instruments, & Computers*, 36(3), 402–407. https://doi.org/10.3758/BF03195588

[R29] De Deyne, S., Navarro, D. J., Perfors, A., Brysbaert, M., & Storms, G. (2019). The "Small World of Words" English word association norms for over 12,000 cue words. *Behavior Research Methods*, 51, 987–1006. https://doi.org/10.3758/s13428-018-1115-5

[R30] Steyvers, M., & Tenenbaum, J. B. (2005). The large-scale structure of semantic networks: Statistical analyses and a model of semantic growth. *Cognitive Science*, 29(1), 41–78. https://doi.org/10.1207/s15516709cog2901_3

[R31] Rosch, E. (1975). Cognitive representations of semantic categories. *Journal of Experimental Psychology: General*, 104(3), 192–233. https://doi.org/10.1037/0096-3445.104.3.192

[R32] Guo, C., Pleiss, G., Sun, Y., & Weinberger, K. Q. (2017). On calibration of modern neural networks. *Proceedings of the 34th International Conference on Machine Learning*, PMLR 70, 1321–1330. arXiv:1706.04599

[R33] Kull, M., Perello-Nieto, M., Kängsepp, M., Silva Filho, T., Song, H., & Flach, P. (2019). Beyond temperature scaling: Obtaining well-calibrated multiclass probabilities with Dirichlet calibration. *Advances in Neural Information Processing Systems 32*. arXiv:1910.12656

[R34] McNemar, Q. (1947). Note on the sampling error of the difference between correlated proportions or percentages. *Psychometrika*, 12(2), 153–157. https://doi.org/10.1007/BF02295996

[R35] Dietterich, T. G. (1998). Approximate statistical tests for comparing supervised classification learning algorithms. *Neural Computation*, 10(7), 1895–1923. https://doi.org/10.1162/089976698300017197

[R36] Efron, B., & Tibshirani, R. J. (1993). *An Introduction to the Bootstrap*. Chapman & Hall.

[R37] Cohen, J. (1988). *Statistical Power Analysis for the Behavioral Sciences* (2nd ed.). Lawrence Erlbaum.

[R38] Taylor, P. D., & Jonker, L. B. (1978). Evolutionary stable strategies and game dynamics. *Mathematical Biosciences*, 40(1–2), 145–156. https://doi.org/10.1016/0025-5564(78)90077-9

[R39] Hofbauer, J., & Sigmund, K. (1998). *Evolutionary Games and Population Dynamics*. Cambridge University Press.

[R40] Ollivier, Y., Arnold, L., Auger, A., & Hansen, N. (2017). Information-geometric optimization algorithms: A unifying picture via invariance principles. *Journal of Machine Learning Research*, 18(18), 1–65.

[R41] Benjamini, Y., & Hochberg, Y. (1995). Controlling the false discovery rate: A practical and powerful approach to multiple testing. *Journal of the Royal Statistical Society: Series B*, 57(1), 289–300. https://doi.org/10.1111/j.2517-6161.1995.tb02031.x

[R42] Fletcher, P. T. (2013). Geodesic regression and the theory of least squares on Riemannian manifolds. *International Journal of Computer Vision*, 105(2), 171–185. https://doi.org/10.1007/s11263-012-0591-y

[R43] Miller, G. A. (1995). WordNet: A lexical database for English. *Communications of the ACM*, 38(11), 39–41. https://doi.org/10.1145/219717.219748

[R44] Paszke, A., Gross, S., Massa, F., Lerer, A., Bradbury, J., Chanan, G., et al. (2019). PyTorch: An imperative style, high-performance deep learning library. *Advances in Neural Information Processing Systems 32*. arXiv:1912.01703

[R45] Wolf, T., Debut, L., Sanh, V., Chaumond, J., Delangue, C., Moi, A., et al. (2020). Transformers: State-of-the-art natural language processing. *Proceedings of EMNLP 2020: System Demonstrations*, 38–45. https://doi.org/10.18653/v1/2020.emnlp-demos.6

[R46] Harris, C. R., Millman, K. J., van der Walt, S. J., Gommers, R., Virtanen, P., Cournapeau, D., et al. (2020). Array programming with NumPy. *Nature*, 585, 357–362. https://doi.org/10.1038/s41586-020-2649-2

[R47] Virtanen, P., Gommers, R., Oliphant, T. E., Haberland, M., Reddy, T., Cournapeau, D., et al. (2020). SciPy 1.0: Fundamental algorithms for scientific computing in Python. *Nature Methods*, 17, 261–272. https://doi.org/10.1038/s41592-019-0686-2

[^1]: The complete artifact — source, tests, configuration, run reports and this document — is the `fisher-rao-association` repository described in Appendix C. It contains no license file, code of conduct, contribution guide, security policy, citation file, or CI configuration; those are deliberately out of scope for this report.
