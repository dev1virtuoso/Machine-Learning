# Mathematics of TopoBind

This document states precisely what TopoBind computes, what is proved, and what
is *analogy*. It is written so that a reader can check every claim against the
code and the test suite.

---

## 1. Where the structure comes from

In (2+1)-dimensional topological order, excitations (*anyons*) are labelled by
representations of a quantum double, braiding them implements unitary gates, and
the resulting logical action is invariant under continuous deformations of the
worldlines (isotopy). The canonical exactly solvable model is Kitaev's quantum
double $\mathcal{D}(G)$ of a finite group $G$ [1, 2, 3]. Its anyon types are pairs

$$
\{(C, \rho)\;:\; C \subset G \text{ a conjugacy class},\; \rho \text{ an irrep of the centraliser } N(C)\},
\qquad d_{(C,\rho)} = |C|\cdot \dim \rho,
$$

with total quantum dimension squared $\sum_{(C,\rho)} d^2 = |G|^2$.

The *flux* sector carries the group element itself. Braiding a flux $a$ around a
flux $b$ conjugates it:

$$
a \;\mapsto\; b^{-1} a b .
$$

That single formula is the entire dynamical core of TopoBind. Everything else is
exact bookkeeping, and the bookkeeping is what makes the system deployable.

> **Scope statement.** TopoBind does **not** simulate a physical topological
> phase, does not use a Hilbert space of dimension $|G|^n$ explicitly, and makes
> no quantum-advantage claim. It realises the *combinatorial* structure of the
> $\mathcal{D}(G)$ flux sector as a deterministic semantic machine. See §7 for a
> point-by-point list of what is theorem and what is analogy.

---

## 2. The Braided Gauge Register (BGR)

### 2.1 State and invariant

Fix a finite group $G$ with identity $e$. A register state is

$$
s = (w, R), \qquad w = (w_1,\dots,w_n) \in G^n, \quad R \in G .
$$

The **total charge** is the ordered product

$$
P(s) \;=\; w_1 w_2 \cdots w_n \, R \;\in\; G .
$$

$w$ is the *site word* (one charge per register site) and $R$ is a *reservoir*
ancilla that keeps the ledger closed. The physical interpretation is a one-
dimensional lattice gauge theory: $P = e$ is the Gauss-law (neutrality)
constraint, and $R$ absorbs charge moved off the visible sites.

### 2.2 Physical operations

| Operation | Action on $w$ | Effect on $P$ |
|---|---|---|
| `BRAID(i)` | $(w_i,w_{i+1}) \mapsto (w_{i+1},\, w_{i+1}^{-1} w_i w_{i+1})$ | preserved exactly |
| `BRAID_INV(i)` | inverse of the above | preserved exactly |
| `MOVE(dst,src)` | adjacent-braid word (see below) | preserved exactly |

`MOVE(dst, src)` applies the adjacent transpositions
$\sigma_{src-1}\cdots\sigma_{dst}$ for $dst<src$ and the mirrored word otherwise.
It is a genuine braid-group element, not a shortcut.

**Proposition 1 (braid relations).** The operators $\sigma_i$ satisfy

$$
\sigma_i\sigma_j=\sigma_j\sigma_i \quad (|i-j|>1), \qquad
\sigma_i\sigma_{i+1}\sigma_i=\sigma_{i+1}\sigma_i\sigma_{i+1}.
$$

*Proof.* Let $\sigma_i(a,b)=(b,\,b^{-1}ab)$. On a triple $(a,b,c)$,

$$
\sigma_1\sigma_2\sigma_1(a,b,c) = (c,\; c^{-1}bc,\; c^{-1}b^{-1}abc),
$$
$$
\sigma_2\sigma_1\sigma_2(a,b,c) = (c,\; c^{-1}bc,\; c^{-1}b^{-1}abc).
$$

The first relation is immediate because the actions act on disjoint pairs. ∎

The implementation is tested against random states for $S_3$, $A_4$, $Q_8$ and
$D_4$ (`tests/test_vm.py::TestBraidAction`, `tests/test_groups_math.py`).

**Proposition 2 (total-charge conservation).** Every physical operation preserves
$P$ exactly.

*Proof.* Let $L = w_1\cdots w_{i-1}$, $M = w_{i+1}\cdots w_n$. Then

$$
P = L\,(w_i w_{i+1})\,M R
  = L\,w_{i+1}\,\bigl(w_{i+1}^{-1} w_i w_{i+1}\bigr)\,M R ,
$$

so replacing the pair by $(w_{i+1}, w_{i+1}^{-1} w_i w_{i+1})$ leaves the product
unchanged. $R$ is untouched. A `MOVE` is a composite of braids. ∎

**Proposition 3 (class-multiset invariance).** The multiset of conjugacy classes
$\{\![w_1],\dots,[w_n]\!\}$ is invariant under braiding.

*Proof.* $\sigma_i$ replaces $w_i$ by $w_{i+1}$ (already in the multiset) and
$w_{i+1}$ by its conjugate $w_{i+1}^{-1} w_i w_{i+1}$. Conjugation preserves the
class, so the multiset of classes is unchanged. ∎

This is the invariant used by the `protected` task family: it is a *topological*
readout in the precise sense that no braid word can change it.

### 2.3 Bookkeeping operations and the ledger

Assignments and aliases modify the visible word. To keep the register a closed
system, the reservoir is updated by an exact compensating formula.

**Proposition 4 (SET ledger).** Let $SET(i,g)$ set $w_i := g$, keeping all other
sites fixed, and let

$$
M = w_{i+1}\cdots w_n, \qquad R' = M^{-1} g^{-1} a\, M\, R,
$$

where $a = w_i$ is the old charge. Then the total charge is unchanged.

*Proof.* With $L = w_1\cdots w_{i-1}$,

$$
L\,g\,M\,R'
= L\,g\,M\,\bigl(M^{-1} g^{-1} a M R\bigr)
= L\,a\,M\,R = P. \qquad \blacksquare
$$

`ALIAS(i,j)` is $SET(i, w_j)$ and `RESET(i)` is $SET(i,e)$. Non-commutativity is
handled by keeping the order; no approximation enters. The formula is implemented
in `GaugeRegister.set_site` and property-tested over random states for four groups.

Because a `SET` is information-replacing, its inverse is position-dependent: the
inverse program must be derived by replaying the forward program. This is
implemented by `topobind.vm.executor.invert_ops` and checked by
`execute(..., verify_reversible=True)`: the concrete inverse program is replayed
from the final state and must restore the initial state *exactly*.

### 2.4 Complexity

| Operation | Time | Memory |
|---|---|---|
| `BRAID` | $O(1)$ | $O(1)$ |
| `SET` / `ALIAS` | $O(n)$ (suffix product) | $O(1)$ |
| program of length $L$ | $O(L\cdot n)$ | $O(n)$ |
| certificate (streaming) | $O(1)$ extra | digest only |

With $n\le 16$ sites and $G=S_3$ (order 6), the engine executes on the order of
$10^6$ instructions per second per core with **no learned parameters and no
matmul**. This is why million-token extrapolation is possible at all: cost is
linear in the input length with a tiny constant.

---

## 3. What the engine computes

### 3.1 `binding`: variable binding as gauge transport

A binding instance is an imperative program over variables `x0..x_{m-1}` with
`assign`, `alias` and `overwrite` statements plus a query. Its **reference
semantics** is a plain environment (a partial map from variables to values) —
see `topobind.tasks.binding.reference_solve`. It has nothing to do with groups.

The compiler maps each variable to a site and each statement to a gauge operation:

* `assign x value` $\mapsto$ `SET(site(x), value-to-element)`
* `alias x y` $\mapsto$ `ALIAS(site(x), site(y))`
* `overwrite x value` $\mapsto$ `SET(...)`
* answer = charge at `site(query)`, decoded through the finite value codebook
  (identity $\leftrightarrow$ "unbound", the other $|G|-1$ elements $\leftrightarrow$
  the $|G|-1$ values).

The engine is therefore an *exact* implementation of the reference semantics, and
`tests/test_tasks.py` checks agreement on thousands of random instances over
$S_3$ and $A_4$. Distractor statements are executed as real bookkeeping
operations — they are not skipped — but they cannot influence the query because
they only touch sites outside the query's dependency cone.

Two properties make the benchmark interesting:

1. **Distractor independence.** The answer depends only on the dependency cone.
   The engine's accuracy is therefore *independent of the number of distractors*
   by construction, while a fixed-width sequence model must filter them.
2. **Topological loops.** Appending a random braid word $B$ followed by $B^{-1}$
   changes the local site values but restores the state exactly; the answer is
   invariant. This is the "scramble" used in the demos and in the invariance
   experiments.

### 3.2 `protected`: a braid-invariant readout

A protected instance starts from a random charge configuration and applies a
random braid word. The answer is the multiset of conjugacy classes of the final
word (Proposition 3). Measured claims:

* $P(\text{answer changes under a braid perturbation}) = 0$ — verified, not
  assumed;
* $P(\text{local charge word changes under the same perturbation}) > 0$ —
  the invariant is *coarse*: it forgets local data, exactly as a topological
  invariant should.

---

## 4. The quantum double layer

`topobind.groups.characters` computes character tables by the Burnside–Dixon
method: class-algebra structure constants, a random combination of commuting class
matrices, simultaneous eigen-decomposition, and normalisation by the orthogonality
relations. Every table is audited (`verify()`): $\sum_i \dim\rho_i^2 = |G|$,
row/column orthogonality, integrality.

`topobind.groups.quantum_double` builds $\mathcal{D}(G)$ from those tables:

* anyon types $(C,\rho)$ with centraliser irreps computed by constructing the
  centraliser subgroup and running Burnside–Dixon on it;
* quantum dimensions $d_{(C,\rho)} = |C|\dim\rho$ and the audit
  $\sum d^2 = |G|^2$ (for $S_3$: 8 anyons with $1,1,2,3,3,2,2,2$ and
  $\sum d^2 = 36 = 6^2$);
* flux fusion from the class algebra;
* the modular $S$-matrix, verified unitary and symmetric where it is derived.

**Consistency with the VM.** `QuantumDouble.braid_flux` is *the same operation* as
`BRAID` in the register. The engine is the flux sector of $\mathcal{D}(G)$; the
test suite asserts the two agree, so the physics layer and the execution layer
cannot silently diverge.

The full non-abelian $R$-matrices of $\mathcal{D}(G)$ (which entangle flux and
charge sectors) are **not** used by the engine and are reported honestly as not
implemented beyond the flux sector. TopoBind's claims depend only on the flux
sector and on the invariants above.

---

## 5. Verification: what a certificate proves

An execution emits a `Certificate` containing the initial and final total charge,
a digest of the program, the number of physical conservation violations, and an
optional per-step ledger. `Certificate.verify(program)` checks:

1. the digest matches the recomputed digest (tamper evidence);
2. no physical operation violated conservation;
3. if the program consists only of physical operations, the initial and final
   total charges are equal;
4. every ledger row's conservation flag is arithmetically correct;
5. the program digest and length match the replayed program.

If `verify_reversible=True`, the executor additionally derives the *concrete*
inverse program, replays it from the final state, and requires an exact return to
the initial state. This is a strong exactness proof: the trace is a bijection on
the reachable state space.

**What a certificate does *not* prove.** It proves that the answer follows from the
program by exact algebra. It does **not** prove that the program is the right
translation of the natural-language input. That is a semantic question, and
TopoBind addresses it with three honest tools (§6): structural validation,
definedness analysis, and self-consistency over multiple compilations. A
well-formed program that encodes a different assignment is undetectable without
grounding; the repository says so in `docs/BENCHMARKS.md` and reports the measured
detection rates per error class rather than promising 100 %.

---

## 6. The Qwen semantic compiler

The LLM never emits group elements or braid words. It emits a small JSON
*statement DSL*:

```json
{"statements": [{"kind": "assign", "target": "x0", "value": "a"},
                {"kind": "alias",  "target": "x1", "source": "x0"}],
 "query": "x1"}
```

The pipeline is:

```
text ──Qwen──▶ statement DSL ──validate──▶ Program ──execute──▶ answer + certificate
                    ▲                        │
                    └──── repair ◀── error ──┘
```

Validation steps (all deterministic, model-free):

1. **Parse** the outermost JSON object out of the model output.
2. **Schema**: known keys, known kinds, required fields, known variables/values.
3. **Compile** to the instruction set and run `Program.validate`.
4. **Definedness**: a dry run that flags `ALIAS` reads of unbound sites.
5. **Execute** and verify the certificate.
6. **(Optional) self-consistency**: draw $k$ samples and take the modal answer;
   report the agreement fraction.

The repair loop feeds the exact error message back to the model (bounded number of
retries). The deterministic `RuleBackend` implements the same DSL without any
model, so the whole system works offline and every test runs without a network.

---

## 7. Theorem vs. analogy — an explicit ledger

| Claim | Status |
|---|---|
| The braid action satisfies the braid relations | **Theorem**, Prop. 1; tested |
| Physical operations conserve the total charge | **Theorem**, Prop. 2 |
| The class multiset is braid-invariant | **Theorem**, Prop. 3 |
| `SET` keeps the closed system exact | **Theorem**, Prop. 4 |
| Execution is reversible with a concrete inverse | **Theorem** + tested |
| $\sum_{\text{anyons}} d^2 = \lvert G\rvert^2$ for the constructed $\mathcal{D}(G)$ | **Computed and audited** |
| The engine implements exactly the classical binding semantics | **Tested** on random instances (not a proof for all instances, but the compiler is a structural identity) |
| "Topological protection of reasoning" in the language-model sense | **Hypothesis under test.** We measure invariance of a gauge-invariant readout (a theorem about *our* invariant) and length/noise robustness of the engine (a measured property). We do **not** claim that trained Transformers possess or lack a topological phase. |
| Non-abelian $R$-matrices, charge–flux entanglement | **Not implemented**; out of scope for the engine |
| Quantum speed-up / physical realisation | **Not claimed** |

---

## 8. Relation to the motivating work

The motivating 2026 preprint (described in the project brief; no bibliographic
record is fabricated here) argues that standard Transformers reason in a "metric
phase" whose logical consistency is fragile, and that robust reasoning can be
constructed as a symmetry-protected topological phase whose logical operations are
formally braiding. TopoBind takes the *algebraic* content of that proposal —
finite-group braiding, conjugate-class invariants, exact composition — and builds
a discrete, exact, CPU-scale machine around it, then measures:

* exact length extrapolation of the discrete engine (no learned positional
  parameters, no depth-dependent error amplification);
* robustness of the engine to semantic misreads relative to trained baselines;
* invariance of a gauge-invariant readout under braid deformations;
* the cost and the verification properties of the deployed pipeline.

These are empirical statements about the system in this repository. They do not
adjudicate the preprint's claims about Transformers' internal geometry.

---

## References

1. A. Yu. Kitaev, *Fault-tolerant quantum computation by anyons*, Annals of
   Physics **303**, 2–30 (2003).
2. A. Kitaev, *Anyons in an exactly solved model and beyond*, Annals of Physics
   **321**, 2–111 (2006).
3. R. Dijkgraaf and E. Witten, *Topological gauge theories and group cohomology*,
   Communications in Mathematical Physics **129**, 393–429 (1990).
4. C. Nayak, S. H. Simon, A. Stern, M. Freedman, S. Das Sarma, *Non-Abelian
   anyons and topological quantum computation*, Reviews of Modern Physics **80**,
   1083 (2008).
5. V. G. Drinfeld, *Quantum groups*, Proceedings of the ICM (1986).
6. Burnside–Dixon character-table algorithm: J. D. Dixon, *High speed computation
   of group characters*, Numerische Mathematik **10**, 446–450 (1967).
7. P. Dehornoy, *Braid groups and left distributive structures*, in *Handbook of
   Group Theory* (2007), for the braid-group action used here.
