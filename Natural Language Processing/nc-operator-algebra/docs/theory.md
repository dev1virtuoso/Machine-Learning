# Theory: semantics as an ordered product in a non-commutative algebra

This document states the formal system implemented by NCALG, the theorems the
code checks numerically, and the precise sense in which the construction is (and
is not) a theory of natural-language meaning.

---

## 1. The problem: composition is not addition

Almost every compositional operation in modern NLP is commutative at the level
of the semantic carrier:

- embedding composition uses sums or means: `a + b = b + a`;
- attention aggregates values with a weighted sum;
- residual streams add sublayer outputs.

Order enters only through an external signal (positional encodings, causal
masks, recurrence). That is an architectural patch, not a property of the
composition operation. The linguistic observation is old: *dog bites man* and
*man bites dog* have the same bag of words and different meanings. The
distributional hypothesis makes the same point from the other side: the meaning
of a phrase depends on the *order in which its parts are combined*.

The thesis of this project is that the carrier itself should be non-commutative.
Words are elements of an associative algebra `A`; a phrase is their ordered
product; syntax constrains which products are licensed; a representation of `A`
supplies the vector space in which similarity and readout live.

---

## 2. The formal system

### 2.1 Syntax and semantics as a monoid homomorphism

Let `V` be a vocabulary and `V*` the free monoid of token sequences (a phrase is
a sequence, so concatenation is associative and non-commutative). A lexicon is a
map

```
[[·]] : V -> A
```

from words to elements of a finite-dimensional real associative algebra `A`
(with unit `1`). It extends **uniquely** to a monoid homomorphism

```
[[·]] : V* -> A,        [[w_1 ... w_n]] = [[w_1]] * [[w_2]] * ... * [[w_n]]
```

because `A` is associative. This is the entire semantic composition operation:
one multiplication per word, in order. There is no positional encoding, no
recurrence and no attention in the composition law itself.

Two structural facts follow immediately.

**Proposition 1 (order sensitivity).** If `a, b in A` do not commute, then
`[[u v]] != [[v u]]` for the one-word phrases `u, v` with those meanings.
Reversing a phrase conjugates its meaning by the reversal permutation of the
letters: `[[w_n ... w_1]]` is the reversed product.

**Proposition 2 (compositionality).** For any phrase `s = u v`,
`[[s]] = [[u]] * [[v]]`. The meaning of the whole is a fixed bilinear function of
the meanings of the parts and their order — the algebra is a compositional
semantic model in the strict sense of Partee/Montague, with the syntax monoid
acting on the algebra by multiplication.

### 2.2 Representations, states and matrix coefficients

An algebra alone is a symbolic object. To compare meanings and to feed a
classifier we use a **faithful representation**

```
rho : A -> End(R^D)
```

the left regular representation `rho(a) x = a * x`, which is injective for every
finite-dimensional algebra (this is the content of the left regular
representation theorem). Choose a **state** (a context vector) `v_0 in R^D`.
The meaning of a phrase is the matrix coefficient

```
    m(s)  =  <u, rho([[s]]) v_0>          (a scalar),   or the vector
    x(s)  =  rho([[s]]) v_0               (the "acted-on" state).
```

The map `a -> <u, rho(a) v_0>` is a linear functional on `A`; varying `u, v_0`
spans the dual `A*`, so no information about `[[s]]` is lost. This is the
GNS/matrix-coefficient picture: **semantics = expectations of operators in a
state**. The implementation calls `x(s)` the *state readout* and trains `v_0`
and the probe.

### 2.3 What is learned, what is fixed

Three choices define a model family:

1. **the algebra** `A` (matrix algebra, group algebra, Weyl algebra, ...);
2. **the lexicon parameterization**: free elements, unit-norm elements,
   orthogonal/unitary elements `exp(skew)`, or fixed generators times learned
   scalars;
3. **the readout and task head**.

The *composition law* is never learned. This is the inductive bias the project
tests: put the order structure in the algebra, not in the parameters.

---

## 3. The four algebras

### 3.1 Matrix algebras `M_n(R)`

`dim = n^2`, multiplication is matrix multiplication, and every
finite-dimensional real algebra embeds into some `M_n(R)` (left regular
representation). `M_n(R)` is therefore the "free" carrier. For stable products
we use the element mode

```
    a = exp(S),      S^T = -S,
```

which yields `a in SO(n)`. Products of orthogonal operators are orthogonal, so a
phrase of any length has bounded, invertible operator — order matters and
neither collapse nor explosion can occur. This is the default learned-operator
model (`algebra: matrix:3`, `operator_mode: unitary`).

**Empirical note.** The minimal faithful dimension matters. `S_3` has a
faithful 3-dimensional *orthogonal* representation (the symmetries of a
triangle), so `M_3(R)` suffices and trains to exact length generalization. With
`M_4(R)` the same task has exact solutions too, but SGD sometimes finds a
spurious one that fits short phrases and fails at longer lengths. Minimality is a
useful inductive bias; this is reported as a negative/ablation result in
`docs/experiments.md`.

### 3.2 The group algebra `R[S_3]`

`dim = 6`; basis `{e_g : g in S_3}`; multiplication is group convolution

```
    (a * b)_k = sum_{h g = k} a_h b_g.
```

`S_3` is the smallest non-abelian group, so `R[S_3]` is the smallest
non-commutative semisimple real group algebra. Its Wedderburn (Artin–Wedderburn)
decomposition is completely explicit:

```
    R[S_3]  ~=  R  x  R  x  M_2(R),
```

from the trivial, sign and standard 2-dimensional real irreducibles. The
non-commutative Fourier transform

```
    F(a)_rho = sum_g a_g rho(g),       rho in {triv, sign, standard}
```

is a vector `(a_triv, a_sign, M)` with `M` a 2x2 matrix, and it satisfies the
non-abelian convolution theorem

```
    F(a * b) = F(a) . F(b)        (blockwise scalar and 2x2 products).
```

The code computes `F`, `F^{-1}`, verifies the convolution theorem and the
Plancherel identity

```
    sum_g a_g b_g = (1/|G|) sum_rho d_rho <F(a)_rho, F(b)_rho>
```

numerically in `tests/test_algebras.py`. This matters conceptually: the abelian
Fourier transform cannot distinguish orders that differ only in the `M_2(R)`
block; the non-abelian one can. Order information lives exactly in the
non-commutative Wedderburn block.

The **structured lexicon** variant (`nc_s3`) uses the six group elements as
fixed token operators (the regular representation), and only the readout/head is
trained. It is the purest instantiation of the thesis: 863 parameters, perfect
generalization from 8 examples per class.

### 3.3 The finite Weyl algebra (rational non-commutative torus)

For `theta = p/q`, Connes' rotation algebra `A_theta` is generated by unitaries
`U, V` with

```
    U V = omega V U,        omega = exp(2 pi i p / q).
```

Its canonical finite-dimensional representation is by the clock and shift
matrices

```
    U = diag(1, omega, ..., omega^{q-1}),      V e_j = e_{j+1 mod q},
```

which generate `M_q(C)`. We implement exactly this finite image, storing complex
matrices as real pairs `(Re, Im)` so that everything remains real `float32` and
autograd/MPS-compatible: `dim = 2 q^2`.

The non-commutativity is a *phase*: `[U, V] = (omega - 1) V U`, so
`||[U,V]||_HS = |omega - 1| sqrt(q)`. For `q = 3` this is exactly `sqrt(3)`;
`ncalg tour` prints it. Because the phase of a product of monomials depends on
the adjacency pattern of the letters (`U V` has phase 0, `V U` has phase 1), a
task whose label is the accumulated phase is invisible to every commutative
composition rule. The `weyl_phase` suite uses exactly that task.

### 3.4 Quaternions `H`

`dim = 4`, `i j = k`, `j i = -k`. Unit quaternions form `S^3 = SU(2)`, the
double cover of `SO(3)`. The element mode `exp(v)` for a pure quaternion `v`
lands on `S^3`; composition stays there. `H` is a division algebra, so every
non-zero phrase operator is invertible — a strong "no information destroyed by
composition" property.

### 3.5 Commutative limits

Two commutative controls are implemented and used in every experiment:

- **bag of words**: mean of token embeddings (commutative by construction);
- **sum/mean composition** of the *same* token operators as the non-commutative
  model (`compose: sum`), which shares every parameter and every readout with
  the ordered model. The accuracy difference between `nc` and `sum` is therefore
  attributable to non-commutativity alone, not to capacity.

---

## 4. The exact commutative ceiling

For the synthetic tasks we can *prove* what commutative composition can achieve.
A bag-of-words-like model sees only the multiset of letters. Given a phrase
length `L`, let `C(m)` be the multiset. Any predictor `f(C(m))` has accuracy

```
    E[ 1{f(C(m)) = y} ]  <=  E[ max_y P(y | C(m)) ],
```

and the right-hand side is computable exactly. For `S_3`, condition on a
multiset and count, by dynamic programming over `(multiplicity vector, product)`,
how many orderings produce each product. Then

```
    ceiling(L) = sum_{m : |m| = L}  P(m) * max_y  count(m, y) / L! .
```

For `L = 2` this gives exactly `3/4`; for `L = 16` it is `0.336` — the
asymptotic value is exactly `1/3`, because the multiset determines the sign of
the product (the abelianization `S_3 -> Z_2`), leaving a uniform choice among the
three even (or three odd) permutations. So a perfect commutative model can never
exceed 1/3 on the long-phrase distribution, while the ordered product is exact.
`docs/experiments.md` reports these ceilings next to measured accuracies; the
implementation is `ncalg.data.order.exact_multiset_ceiling`.

This is the cleanest scientific statement the project makes: *non-commutativity
is not decoration; without it the task is information-theoretically capped.*

---

## 5. Why this is a representation-theoretic semantic model

The proposal asks for more than "matrix multiplication": it asks for a semantic
model built on representation theory. The pieces are:

1. **Algebra of meanings.** `A` is the semantic carrier; its multiplication is
   composition.
2. **Representation.** `rho` is a faithful `*`-representation; `rho(a)` is the
   operator meaning of `a`. Equivalence of meanings is equality of operators:
   `a ~ b` iff `rho(a) = rho(b)`.
3. **States.** A state is a positive linear functional; in finite dimension every
   state is `a -> tr(rho(a) sigma)` for a density matrix `sigma`, or
   `a -> <v, rho(a) v>` for a vector state. The readout is a vector state.
4. **GNS.** The GNS construction turns a state into a Hilbert-space
   representation; for the tracial state on a finite-dimensional algebra this is
   the Hilbert–Schmidt inner product, which is exactly the `inner` method used
   throughout (`<a,b> = tr(a* b)` in the regular representation).

So the system is a finite-dimensional, computable shadow of the
operator-algebraic picture: meanings are operators, composition is operator
product, similarity is a state expectation, and order is the non-commutativity of
the algebra. The non-commutative torus is the direct bridge to Connes' program;
the group algebra is the bridge to categorical compositional distributional
semantics (a monoid algebra is the simplest monoidal functor target).

**What is not claimed.** We do not claim that natural language *is* an operator
algebra, nor that these models understand text. The claim is narrower and
testable: (i) ordered products are a well-defined compositional semantics whose
inductive bias matches order-sensitive tasks; (ii) this bias yields measurable
sample-efficiency and out-of-distribution gains on controlled tasks; (iii) the
construction scales to pretrained LLMs as a compositional head.

---

## 6. Relationship to prior work

- **Compositional distributional semantics** (Coecke, Sadrzadeh, Clark 2010;
  Baroni & Zamparelli 2010; Mitchell & Lapata 2010) treats composition as a
  bilinear map, usually commutative (tensor product, sum, pointwise product).
  NCALG makes the bilinear map the multiplication of a chosen non-commutative
  algebra and studies the algebra as the inductive bias.
- **Word embeddings as operators/matrices** (e.g. recent unitary-matrix word
  representations) is a special case: `M_n(R)` with unitary elements. NCALG
  generalizes the carrier and, more importantly, treats the *algebra* (and its
  representation theory) as the object of study, not a single parameterization.
- **Prompt algebra / Koopman operators** model prompts or semantic
  transformations as operators on a latent vector space; composition remains
  operator composition on a commutative vector space. Here the *elements
  themselves* are the algebra, so order is intrinsic and no external position
  signal is needed.
- **Non-commutative geometry** (Connes) supplies the torus example and the
  philosophy that a space can be recovered from a non-commutative algebra of
  observables. The finite Weyl algebra is the simplest exactly computable case.

---

## 7. Falsifiable predictions

The framework makes predictions that the repository tests directly:

1. On an order-sensitive task with a nontrivial commutator, ordered-product
   models should approach 100% while multiset-only models saturate at the exact
   ceiling. → `perm_s3` sweep.
2. Length generalization should hold for algebraically structured lexicons with
   no length-specific parameters. → `ood_lengths: [8, 12, 16]`.
3. A learned operator lexicon should need more data than a fixed algebraic one,
   but once learned should also generalize exactly. → `nc` vs `nc_s3`.
4. A recurrent/attention baseline can fit the training distribution while
   failing length generalization, because order is encoded in an external
   mechanism. → `gru`, `transformer` rows.
5. Phase-sensitive tasks should be unsolvable by commutative composition even
   when class labels are balanced. → `weyl_phase` sweep.

Where a prediction fails (e.g. `M_4(R)` at small data, or the learned Weyl model
needing much more data), it is reported as such in `docs/experiments.md`.
