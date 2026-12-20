# API reference

## Python

### Algebras

```python
from ncalg.algebras import build_algebra, check_algebra

A = build_algebra("s3")             # R[S3], dim 6
A = build_algebra("matrix:3")       # M_3(R), dim 9
A = build_algebra("weyl:q=3,p=1")   # finite Weyl algebra, dim 18
A = build_algebra("quaternion")     # H, dim 4

e = A.identity()                    # (D,)
a = A.from_params(raw, mode="unitary")   # (..., D)
c = A.mul(a, b)                     # batched product
n = A.norm(a)                       # Hilbert-Schmidt norm
rho_a = A.left_regular(a)           # (..., D, D), faithful representation
assert torch.allclose(rho_a @ v, A.mul(a, v))

check_algebra(A)                    # dict of residuals: associativity, representation, ...
```

Group algebra extras:

```python
from ncalg.algebras import GroupAlgebraS3
A = GroupAlgebraS3()
A.fourier(a); A.inverse_fourier(f); A.mul_fourier(a, b)
A.plancherel(a, b)
A.generator_names()                 # ['e', '(12)', '(01)', '(012)', '(021)', '(02)']
```

Weyl extras:

```python
from ncalg.algebras import WeylAlgebra
W = WeylAlgebra(q=3, p=1)
U, V = W.weyl_generators()
W.monomial(a=1, b=2)
W.monomial_table()
W.phase()                           # exp(2*pi*i/3)
```

### Models

```python
from ncalg.nn.models import ModelConfig, build_model

cfg = ModelConfig(
    kind="operator",        # operator | bag | transformer | gru
    algebra="matrix:3",
    operator_mode="unitary",
    compose="ordered",      # ordered | sum | mean
    readout="state",        # state | flat | state_flat
    fixed_generators=False,
    hidden=64,
    num_classes=6,
)
model = build_model(cfg, vocab_size=7, token_generators=None)
logits = model(input_ids, attention_mask)
ops = model.embed(input_ids)                    # (B, T, D)
element = model.compose(ops, attention_mask)    # (B, D)
```

### Qwen

```python
from ncalg.nn.qwen import QwenOperatorConfig, QwenOperatorClassifier

cfg = QwenOperatorConfig(model_name="Qwen/Qwen2.5-0.5B-Instruct", algebra="matrix:3")
model = QwenOperatorClassifier(cfg)
logits = model(input_ids, attention_mask)
element = model.algebra_element(input_ids, attention_mask)
model.save_pretrained("path/")
```

### Training

```python
from ncalg.train import TrainConfig, Trainer, train_and_evaluate

metrics = train_and_evaluate(experiment_dict, "runs/my_run")
model, payload, vocab_tokens = load_checkpoint("runs/my_run")
```

## CLI

| command | what it does |
| --- | --- |
| `ncalg info` | list algebras with dimensions and commutativity |
| `ncalg tour` | verify Fourier / Weyl / quaternion identities numerically |
| `ncalg train --config FILE [--out DIR] [--quick]` | train one YAML experiment |
| `ncalg eval --run DIR [--device cpu]` | evaluate val/IID/OOD splits of a run |
| `ncalg sweep --config FILE [--out DIR]` | run variant x size x seed sweep |
| `ncalg reproduce [--quick] [--include-text]` | both headline suites + report |
| `ncalg bench` | parameter counts and step timings |
| `ncalg qwen-smoke [--algebra matrix:3]` | offline tiny-Qwen integration test |
| `ncalg qwen-train ...` | train a Qwen operator classifier on SST-2 |
| `ncalg qwen-demo --prompt "dog bites man"` | real-Qwen non-commutativity demo |
| `ncalg serve --checkpoint DIR --port 8000` | FastAPI server |

### Experiment YAML

```yaml
task:
  kind: permutation            # permutation | weyl
  train_lengths: [2, 3, 4, 5]
  ood_lengths: [8, 12, 16]
  n_train_per_class: 128
  n_val_per_class: 48
  n_iid: 4000
  n_ood: 4000
  seed: 0
model:
  kind: operator
  algebra: "matrix:3"
  compose: ordered
  hidden: 64
train:
  epochs: 120
  batch_size: 64
  lr: 0.01
  patience: 25
  device: cpu                  # cpu | mps | cuda | auto
seed: 0
```

### Sweep YAML

```yaml
suite: perm_s3
task: { ... }
train_sizes_per_class: [8, 16, 32, 64, 128, 256]
seeds: [0, 1, 2]
train: { ... }
variants:
  - {name: bag, model: {kind: bag, hidden: 64}}
  - {name: nc,  model: {kind: operator, algebra: "matrix:3", compose: ordered}}
```

## HTTP API

### `GET /v1/info`

```json
{
  "version": "0.1.0",
  "kind": "algebra",
  "algebra": {"name": "R[S3]", "dim": 6, "commutative": false},
  "vocab_size": 7,
  "params": 863
}
```

### `POST /v1/classify`

```json
{"texts": ["(012) (01)", "(01) (012)"], "top_k": 2}
```

```json
{"predictions": [
  {"text": "(012) (01)",
   "top_k": [{"label": 3, "probability": 0.99}, {"label": 1, "probability": 0.01}]}
]}
```

### `POST /v1/compose`

```json
{"texts": ["(012) (01)"]}
```

```json
{"algebra": {"name": "R[S3]", "dim": 6, "commutative": false},
 "results": [{"text": "(012) (01)",
              "element": [0.0, 0.0, 1.0, 0.0, 0.0, 0.0],
              "norm": 1.0,
              "relative_noncommutativity": 1.414,
              "token_count": 2}]}
```

`relative_noncommutativity` is `||P - P_reversed|| / ||P||`; it is exactly zero
for any commutative composition rule and positive for a non-commutative one.

## Checkpoint format

Synthetic run:

```
run/
├── config.json     # experiment, model config, task config, vocabulary
├── model.pt        # torch state dict (includes fixed-generator buffers)
├── metrics.json
└── history.json
```

Qwen run:

```
qwen_run/
├── qwen_config.json   # QwenOperatorConfig
├── head.pt            # projection + readout + head only (no backbone)
└── metrics.json
```
