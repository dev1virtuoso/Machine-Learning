# Architecture

NCALG is a small, dependency-light PyTorch library plus experiment tooling. It
is organized so that the mathematical object (the algebra) is separate from the
neural parameterization and from the task.

```
                         +-----------------------------+
                         |        ncalg.algebras       |
   token ids  ------>    |  M_n(R) | R[S3] | W_q | H    |  <------ specs
                         |  mul, inner, regular rep,   |
                         |  Fourier, exp-map modes     |
                         +--------------+--------------+
                                        |
                         +--------------v--------------+
                         |          ncalg.nn           |
   Qwen hidden states -> |  TokenOperatorEncoder       |
                         |  ProjectedOperatorMap       |
                         |  OrderedComposer / Sum      |
                         |  AlgebraReadout (GNS state) |
                         |  OperatorClassifier         |
                         |  QwenOperatorClassifier     |
                         |  QwenOperatorPrefixLM       |
                         +--------------+--------------+
                                        |
              +-------------------------v--------------------------+
              |                   ncalg.data                       |
              |  permutation / weyl order tasks, exact ceilings,   |
              |  HF text loaders, vocabulary, Split                |
              +-------------------------+--------------------------+
                                        |
              +-------------------------v--------------------------+
              |           ncalg.train / sweep / serve              |
              |  Trainer, metrics, checkpointing, sweeps, FastAPI  |
              +----------------------------------------------------+
```

## Module map

| path | purpose |
| --- | --- |
| `src/ncalg/algebras/base.py` | `Algebra` interface: `mul`, `inner`, `identity`, `left_regular`, `commutator`, `check_algebra` |
| `src/ncalg/algebras/matrix.py` | `M_n(R)`, orthogonal elements via `exp(skew)` |
| `src/ncalg/algebras/s3.py` | `R[S_3]`, explicit non-commutative Fourier transform, Wedderburn blocks |
| `src/ncalg/algebras/weyl.py` | finite Weyl algebra / rational non-commutative torus, complex-as-real pairs |
| `src/ncalg/algebras/quaternion.py` | `H`, unit quaternions via `exp` |
| `src/ncalg/algebras/registry.py` | `"s3"`, `"matrix:3"`, `"weyl:q=3,p=1"`, `"quaternion"` specs |
| `src/ncalg/nn/operators.py` | lexicon: token id / feature -> algebra element (free, unit, unitary, fixed) |
| `src/ncalg/nn/compose.py` | ordered product, commutative sum/mean, non-commutativity magnitude |
| `src/ncalg/nn/readout.py` | GNS/state and coefficient readouts |
| `src/ncalg/nn/models.py` | `OperatorClassifier` + bag/GRU/Transformer baselines |
| `src/ncalg/nn/qwen.py` | Qwen backbone integration (classifier and prefix LM) |
| `src/ncalg/data/order.py` | synthetic order-sensitive tasks, exact commutative ceiling |
| `src/ncalg/data/text.py` | SST-2 / AG News / IMDB loaders |
| `src/ncalg/train.py` | `Trainer`, evaluation, checkpoints, single-run pipeline |
| `src/ncalg/sweep.py` | variant x size x seed sweeps, aggregation to JSON/Markdown |
| `src/ncalg/qwen_experiments.py` | offline smoke test, SST-2 training, commutator demo |
| `src/ncalg/serve.py` | FastAPI app for algebra and Qwen checkpoints |
| `src/ncalg/cli.py` | `ncalg` command line |

## Data flow of an operator classifier

```
input_ids (B, T)
   -> TokenOperatorEncoder            (B, T, D)      # word = algebra element
   -> OrderedComposer (masked)        (B, D)         # phrase = left-to-right product
   -> AlgebraReadout                  (B, F)         # x = P * v0 (GNS matrix coefficient)
   -> LayerNorm -> Linear -> GELU -> Linear  -> logits (B, C)
```

For the Qwen variant, `TokenOperatorEncoder` is replaced by

```
hidden states (B, T, H_qwen) -> Linear(H_qwen, param_dim) -> exp(skew) -> (B, T, D)
```

and the rest is identical. The backbone can be frozen with the hidden states
detached, so training a 0.5B model on a laptop only optimizes ~10k parameters.

## Design decisions

**Uniform real tensor interface.** Every algebra exposes elements as real
vectors of dimension `D` with a batched bilinear `mul`. Complex algebras are
stored as `(Re, Im)` pairs. This keeps the entire stack `float32` autograd,
CPU/MPS/CUDA compatible, and makes algebras interchangeable behind a config
string.

**Composition is not a parameter.** The product order is fixed. All learned
parameters live in the lexicon or the readout. This is what makes the
`nc`/`sum` ablation parameter-identical and the comparison interpretable.

**Unitary/orthogonal element modes.** `exp` of a skew matrix is the only
element parameterization used for the learned operator models. It guarantees
bounded, invertible phrase operators for arbitrary length, avoiding the
exploding/vanishing products that make long matrix-product models unstable.

**Padding is the identity.** Masked positions are replaced by the algebra
identity before multiplication, so batching variable-length phrases does not
change the result (tested in `tests/test_nn.py`).

**The structured lexicon is an explicit model.** Fixing the lexicon to the
regular representation of a group/Weyl algebra and learning only a linear
readout is a legitimate model, not a trick: it isolates the contribution of the
algebraic inductive bias. It has 743–863 parameters and is reported separately.

**Checkpoints are self-describing.** A run directory contains
`config.json` (experiment, model config, task config, vocabulary),
`model.pt` (state dict, including fixed-generator buffers), `metrics.json` and
`history.json`. `load_checkpoint` reconstructs the model without the original
task object, which is what makes `ncalg serve` work.

## Extension points

- **New algebra**: subclass `Algebra`, implement `_identity_single`, `mul`,
  `inner`, optionally `left_regular` and `from_params`; add it to
  `registry.build_algebra`. Add theorem-shaped tests to `tests/test_algebras.py`.
- **New element parameterization**: implement `from_params(raw, mode)` and
  `param_dim(mode)`.
- **New task**: return a dict with `train/val/iid/ood` `Split`s, `vocab`,
  `token_generators`, `algebra`, `n_classes`; see `ncalg/data/order.py`.
- **New backbone**: `ProjectedOperatorMap` accepts any feature extractor; Qwen is
  just the shipped one.
