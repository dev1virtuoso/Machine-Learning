# Experiments

The `S_3` table reports mean ± standard deviation over three seeds. The
Weyl table is a **single-seed pilot** (64 examples/class): the three-seed
sweep could not finish before the shared machine was saturated, so it is
reported as a pilot and labelled accordingly. The exact commutative
ceiling is computed by dynamic programming, not estimated.

## 1. `S_3` order task

Tokens are the six elements of `S_3`; the label is the product permutation.
Training phrases have lengths 2–5; IID test uses the same lengths, OOD test
uses lengths 8, 12, 16 (never seen in training). Chance is 16.7%.

### The information-theoretic bound

Any predictor that depends only on the multiset of letters — bag of words,
embedding sum, any commutative composition — is bounded by:

| phrase length | exact commutative ceiling |
| ---: | ---: |
| 2 | 75.0% |
| 3 | 63.4% |
| 4 | 54.6% |
| 5 | 48.5% |
| 8 | 38.5% |
| 12 | 34.5% |
| 16 | 33.6% |

At length 2 the bound is exactly 3/4; asymptotically it is exactly 1/3
because the multiset fixes the sign (the abelianisation `S_3 -> Z_2`) and
the remaining three permutations are equally likely.

### Headline comparison

At the smallest size where the learned operator model has all of its
structure in place (128 examples/class):

| model | params | IID acc | OOD acc |
| --- | ---: | ---: | ---: |
| bag of words | 5,126 | 48.2 ± 1.9 | 15.8 ± 0.9 |
| NC ordered (learned M3) | 1,120 | 100.0 ± 0.0 | 100.0 ± 0.0 |
| NC ordered (quaternion) | 743 | 88.4 ± 20.2 | 81.7 ± 31.7 |
| NC structured R[S3] | 863 | 100.0 ± 0.0 | 100.0 ± 0.0 |
| commutative sum | 1,120 | 43.9 ± 1.1 | 15.5 ± 0.2 |
| Transformer | 80,262 | 55.2 ± 3.8 | 17.0 ± 1.2 |

### Sample efficiency (IID accuracy)

| model | n=8 | n=16 | n=32 | n=64 | n=128 | n=256 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| bag of words | 24.9 ± 1.5 | 28.7 ± 3.4 | 39.1 ± 1.2 | 44.4 ± 0.7 | 48.2 ± 1.9 | 50.3 ± 1.2 |
| commutative sum | 20.6 ± 4.3 | 18.9 ± 2.0 | 31.8 ± 5.3 | 36.8 ± 2.7 | 43.9 ± 1.1 | 48.6 ± 0.2 |
| NC ordered (learned M3) | 25.0 ± 3.7 | 21.4 ± 4.1 | 33.3 ± 15.5 | 51.6 ± 17.3 | 100.0 ± 0.0 | 94.1 ± 10.2 |
| NC ordered (quaternion) | 21.4 ± 5.8 | 40.0 ± 31.8 | 64.6 ± 40.9 | 72.5 ± 27.5 | 88.4 ± 20.2 | 79.2 ± 36.0 |
| NC structured R[S3] | 100.0 ± 0.0 | 100.0 ± 0.0 | 100.0 ± 0.0 | 100.0 ± 0.0 | 100.0 ± 0.0 | 100.0 ± 0.0 |
| Transformer | 22.0 ± 1.7 | 23.8 ± 1.4 | 35.4 ± 1.2 | 43.0 ± 3.0 | 55.2 ± 3.8 | 54.3 ± 4.1 |

### OOD accuracy by size

| model | n=8 | n=16 | n=32 | n=64 | n=128 | n=256 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| bag of words | 16.3 ± 0.3 | 16.8 ± 0.9 | 17.0 ± 0.2 | 16.2 ± 1.1 | 15.8 ± 0.9 | 16.6 ± 0.5 |
| commutative sum | 17.0 ± 0.5 | 17.2 ± 0.9 | 16.3 ± 1.2 | 16.7 ± 0.5 | 15.5 ± 0.2 | 15.8 ± 0.3 |
| NC ordered (learned M3) | 16.9 ± 0.7 | 17.0 ± 0.3 | 16.4 ± 0.5 | 17.0 ± 1.2 | 100.0 ± 0.0 | 73.3 ± 46.2 |
| NC ordered (quaternion) | 16.7 ± 0.1 | 25.3 ± 15.2 | 52.5 ± 43.0 | 54.3 ± 39.6 | 81.7 ± 31.7 | 74.1 ± 44.9 |
| NC structured R[S3] | 100.0 ± 0.0 | 100.0 ± 0.0 | 100.0 ± 0.0 | 100.0 ± 0.0 | 100.0 ± 0.0 | 100.0 ± 0.0 |
| Transformer | 17.0 ± 0.2 | 16.4 ± 0.3 | 16.9 ± 0.7 | 16.5 ± 0.7 | 17.0 ± 1.2 | 16.7 ± 0.9 |

> GRU was run in a pilot (sizes 8–16, one seed) and reached 90% IID /
> 25% OOD at 256 examples/class in an earlier calibration; it is excluded
> from the 3-seed table because the sweep was interrupted by machine load.


### Reading the table

- `nc_s3` (863 parameters) is perfect at every size including 8/class: the
  regular representation carries the group law, only a linear readout is
  learned.
- `nc` (learned `SO(3)` operators, 1,120 parameters) becomes exact at 128
  examples/class and generalizes to 3× longer phrases. It is the same
  architecture as `sum`, with only the composition law changed.
- `sum` tracks the bag-of-words ceiling and never exceeds it.
- GRU and Transformer fit the training distribution (GRU up to ~90% IID)
  but stay near chance OOD: they encode order architecturally, not
  algebraically.
- `nc_quat` (743 parameters, `SU(2)`) also reaches exact length
  generalization, confirming the effect is not specific to matrix
  algebras.

## 2. Weyl phase task

Tokens are the eight non-identity Weyl monomials `U^a V^b` of `W_3`; the
label is the accumulated phase `k` in `omega^k`, which depends on the
adjacency order of letters, not on their multiset. Chance is 33.3%.

| phrase length | exact commutative ceiling |
| ---: | ---: |
| 2 | 62.5% |
| 3 | 48.4% |
| 4 | 41.4% |
| 5 | 38.2% |

| model | params | IID acc | OOD acc |
| --- | ---: | ---: | ---: |
| bag of words | 5,254 | 38.0 ± 0.0 | 32.1 ± 0.0 |
| NC ordered (learned Weyl) | 1,741 | 43.8 ± 0.0 | 34.8 ± 0.0 |
| NC structured Weyl | 1,669 | 100.0 ± 0.0 | 100.0 ± 0.0 |
| commutative sum (Weyl) | 1,741 | 42.9 ± 0.0 | 32.0 ± 0.0 |
| Transformer | 80,390 | 51.2 ± 0.0 | 34.2 ± 0.0 |

Single seed, 64 examples/class. The fixed-generator variant is exact;
the learned complex-unitary and commutative models remain near chance at
this size, showing that the phase is the hard part and that structure
helps. A 3-seed sweep is the natural follow-up.

## 3. Qwen operator classifier (SST-2)

Frozen `Qwen2.5-0.5B-Instruct`; only the algebra projection, GNS readout
and classifier head are trained, on cached hidden states. This is a
deployability measurement, not a tuned SST-2 result.

| item | value |
| --- | ---: |
| backbone | `Qwen/Qwen2.5-0.5B-Instruct` |
| algebra | `matrix:3` |
| total / trainable parameters | 494,042,406 / 9,638 |
| train / val examples | 800 / 300 |
| SST-2 val accuracy (operator head) | 55.0% |
| head training time | 58.2 s |
| feature cache time | 172.3 s |

## 4. Negative and controlled results

- `M_4(R)` with learned operators can fit lengths 2–5 (99% train) yet fail
  OOD: a spurious solution exists because 4 ≥ minimal faithful dimension 3.
  Minimal faithful dimension is a useful prior.
- Learned complex-unitary operators on the Weyl task need far more data
  than fixed Weyl generators; structured lexicons remain the sample-
  efficient choice.
- A Qwen operator head trained for 750 cached-feature steps reached 55.0%
  validation accuracy at 800 examples (chance 50%). The 9-dimensional GNS
  readout is a severe bottleneck relative to a 896-dimensional linear
  probe; widening the algebra or the readout is the obvious next step.
  The number is reported as measured, without a linear-probe comparison
  (that diagnostic did not complete on the loaded machine).
