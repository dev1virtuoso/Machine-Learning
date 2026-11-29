# 06 · Training

## 1. The five variants

| Variant | Task loss | DEL | Encoder | Force input | Supervision required |
|---|---|---|---|---|---|
| `task_only` | onset BCE | ✗ ($\beta=0$) | Trainable | ✗ | Only "is there contact" |
| `pdl_full` | onset BCE | ✓ | Trainable | ✗ | onset + **force ratio** |
| `pdl_posthoc` | — | ✓ | **Frozen** | ✗ | Force ratio |
| `oracle` | onset BCE + $\|\hat s-\ln F\|^2$ | ✗ | Trainable | ✗ | onset + **absolute force** |
| `force_inject` | onset BCE | ✗ | Trainable | ✓ (also at inference) | onset + force channel |

`oracle` is the **information ceiling**: it regresses absolute force directly and is an
upper bound for any representation-geometry method. `force_inject` is the report §6.3
"modality injection" baseline: force is an input channel, not representation geometry.

The key difference between PDL and oracle: PDL needs only **paired ratios**, while
oracle needs absolute labels. In real data, absolute force labels are far harder to
obtain than "same trajectory, different setpoint".

## 2. Training data flow

```mermaid
flowchart LR
    P["PairDataset<br/>12 096 pairs"] --> B1["image_a (2×3×128×128)"]
    P --> B2["image_b"]
    P --> B3["advance frames (no contact, negative samples)"]
    B1 --> E["ImageEncoder"]
    B2 --> E
    B3 --> E
    E --> Z["z_a, z_b, z_n"]
    Z --> H["OnsetHead → L_task"]
    Z --> D["DimensionalDecomposition<br/>u·(z_b − z_a) vs ln α → L_DEL"]
    D --> L["L = L_task + β·L_DEL + γ·L_reg"]
    H --> L
    L --> U["AdamW (encoder 3e-4 / u 1e-2)"]
```

Each batch provides two kinds of supervision at once: **contact detection** (onset,
including negative samples) and **force ratio** (DEL). `task_only` sees only the former,
so its representation is only required to "tell whether there is contact".

## 3. Hyperparameters (`configs/default.yaml`)

| Parameter | Default | Description |
|---|---|---|
| `epochs` | 24 | 292 batches per epoch (batch 48) |
| `batch_size` | 48 | |
| `lr_encoder` | 3e-4 | AdamW |
| `lr_direction` | 1e-2 | Higher learning rate for $u$ |
| `weight_decay` | 1e-4 | |
| `beta` | 0.1 | DEL weight |
| `lam` | 1.0 | Purity term |
| `gamma` | 0.01 | Orthogonality regularization |
| `n_frames` | 2 | Temporal stack (includes motion cues) |
| `latent_dim` | 64 | |
| `image_size` | 128 | |

## 4. Model selection and checkpoints

* Each epoch computes decodability on the **val templates** (3 unseen templates):
  * `task_only` / `oracle` / `force_inject`: $R^2$ of a full-latent ridge probe;
  * `pdl_*`: $R^2$ of the projected $u^\top z$ (the quantity PDL actually optimizes;
    with a frozen encoder the full-latent $R^2$ does not change, so only the projection
    can drive selection).
* The best epoch is saved (`checkpoint.pt` contains encoder / head / directions /
  config / history).
* The test templates (3) are never used during training or model selection.

## 5. Compute cost (measured, Apple M2 Max / MPS)

| Item | Time |
|---|---|
| One epoch | ~30 s (including validation) |
| `task_only` (24 epochs) | ~12 min |
| All 12 variants | ~2.5 h |
| Data collection (192 episodes) | ~8 min |

CPU-only also works (`--device cpu`), roughly 3–4× slower.

## 6. Reproducibility

* All randomness is controlled by `train.seed` (torch / numpy / DataLoader).
* The configuration is written to `config.json` in each run directory.
* `checkpoint.pt` contains `model_cfg` / `pdl_cfg` / `train_cfg` / `split`, so `eval`
  does not need the original YAML.
