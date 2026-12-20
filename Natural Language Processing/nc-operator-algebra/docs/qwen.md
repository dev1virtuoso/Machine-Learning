# Qwen integration

NCALG ships two Qwen-backed architectures. Both keep the algebra as the carrier
of composition; Qwen supplies the lexicon (contextual token representations).

## 1. Qwen operator classifier

```
text --tokenizer--> Qwen2/Qwen2.5 backbone (frozen) --last_hidden_state-->
     Linear -> skew -> exp  (per position)  -> ordered product -> GNS readout -> head
```

Implemented in `ncalg.nn.qwen.QwenOperatorClassifier`.

- Works with any `transformers` Qwen2/Qwen2.5 checkpoint (`AutoModel`).
- `freeze_backbone=True` + `detach_backbone=True`: the backbone runs in inference
  mode and its hidden states are detached, so only the projection, readout and
  head are trained. For `Qwen2.5-0.5B` that is **9,638 trainable parameters out
  of 494M**.
- `lora=True` (requires `peft`) fine-tunes the backbone with LoRA instead.
- `save_pretrained` writes only the head (`head.pt` + `qwen_config.json`), not
  the 1 GB backbone.
- `ncalg serve` auto-detects such a checkpoint and serves it with the right
  tokenizer.

### Train on SST-2

```bash
export HF_HOME="$PWD/.hf-cache"        # keep the 1 GB model inside the repo
pip install -e ".[qwen]"

ncalg qwen-train \
  --model Qwen/Qwen2.5-0.5B-Instruct \
  --algebra matrix:3 \
  --max-train 2000 --max-val 500 \
  --epochs 3 --batch-size 8 --lr 1e-3 \
  --out results/qwen_sst2
```

Measured on an Apple M2 Max (MPS), 800 training / 300 validation examples:
**55.0% SST-2 validation accuracy** with 9,638 trainable parameters (chance 50%).
The point of this experiment is not a new SST-2 SOTA; it is that the operator
composition head (a) trains end-to-end on consumer hardware and (b) is an
explicit non-commutative composition. The 9-dimensional readout is the current
bottleneck; widening the algebra/readout or training longer are the obvious next
steps. Full numbers: `results/qwen_sst2/metrics.json`.

### Non-commutativity demo

```bash
ncalg qwen-demo --prompt "dog bites man"
```

This loads the real model, tokenizes the prompt and its word-reversed version,
composes both phrase operators, and prints
`||P_forward - P_reverse|| / ||P_forward||`. With an *untrained* projection this
is a mechanism check: the composition head is genuinely order-sensitive. After
training, the same quantity is available from `POST /v1/compose`.

## 2. Qwen operator prefix LM

`QwenOperatorPrefixLM` computes a phrase operator from the prompt and projects
its readout to `prefix_len` soft prompt vectors that are prepended to the token
embeddings of a frozen causal Qwen. Language-model loss trains only the
projection/prefix; gradient flows from the LM loss back into the algebraic
summary. `generate()` returns token ids.

This is the generation-side counterpart of the classifier: semantics enters
generation through an algebra element rather than through extra tokens. It is
fully wired and tested against a tiny Qwen in `tests/test_qwen.py`; training a
large prefix LM is left as an exercise because it needs a real corpus.

## Memory and speed notes

| setup | what runs | measured |
| --- | --- | --- |
| tiny random Qwen2 (2 layers, 64 hidden) | full smoke test, CI | seconds, CPU |
| Qwen2.5-0.5B, frozen, MPS | classifier forward/backward, SST-2 head training | model load 1.9 s; ~1 GB download |
| Qwen2.5-7B, frozen | classifier head with `--batch-size 1` | needs ~16 GB, gradient checkpointing recommended |

The algebra operations themselves are tiny (`D <= 18`). The cost is almost
entirely the backbone forward pass; freezing lets you run it under
`torch.no_grad`-equivalent semantics while still training the head.

## Configuration reference

`QwenOperatorConfig` (`ncalg/nn/qwen.py`):

| field | default | meaning |
| --- | --- | --- |
| `model_name` | `Qwen/Qwen2.5-0.5B-Instruct` | HF checkpoint |
| `algebra` | `matrix:3` | algebra spec |
| `operator_mode` | `unitary` | element parameterization |
| `num_classes` | `2` | task head size |
| `hidden` | `128` | head hidden width |
| `freeze_backbone` | `True` | freeze Qwen weights |
| `detach_backbone` | `True` | detach hidden states (memory) |
| `lora` / `lora_r` | `False` / `8` | optional LoRA fine-tuning |
| `max_length` | `256` | tokenizer truncation |
| `prefix_len` | `8` | soft prompt length (prefix LM only) |

## Limitations

- A frozen 0.5B backbone's hidden states already encode word order through
  causal attention; the Qwen experiment demonstrates *composition-head
  deployability*, not that the algebra is the only source of order information.
  The controlled synthetic tasks are the clean test of the thesis.
- The algebra projection is applied to every token, including subword pieces, so
  word boundaries are not explicit. A word-level alignment would be a natural
  next step.
