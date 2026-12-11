# Plugging in a real VLA (OpenVLA / PaliGemma / π0-style)

The reference implementation is deliberately small, but the adaptation interface
is the same one a real VLA exposes. This page is a **recipe**, not a validated
result: nothing here was executed on a real 7B checkpoint.

> **What this repository does validate end-to-end:** the OpenArm v2 path. The
> tiny reference VLA is pretrained on the analytic `S6` arm, adapted to the
> OpenArm MuJoCo digital twin, exported to a TorchScript bundle and executed by
> a real-hardware runner built on the official Enactic CAN driver. See
> [`OPENARM.md`](OPENARM.md) and [`DEPLOYMENT.md`](DEPLOYMENT.md). The 7B-VLA
> recipe below is the same interface applied to a real checkpoint, not a claim
> that it was run here.

## The interface in one sentence

Freeze the trunk, expose one feature vector `φ` per observation, keep a linear
canonical action head `z = W_c φ`, replace the embodiment output with
`a = P z + BA φ`.

## Step 1 — extract the frozen feature

```python
from transformers import AutoModelForVision2Seq, AutoProcessor
import torch

class FrozenVLA(torch.nn.Module):
    def __init__(self, name="openvla/openvla-7b"):
        super().__init__()
        self.model = AutoModelForVision2Seq.from_pretrained(
            name, torch_dtype=torch.bfloat16, device_map="auto",
            load_in_4bit=True,          # 8 GB budget
        )
        for p in self.model.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def forward(self, pixel_values, input_ids, attention_mask):
        out = self.model(
            pixel_values=pixel_values,
            input_ids=input_ids,
            attention_mask=attention_mask,
            output_hidden_states=True,
        )
        # last non-padding token of the last hidden state
        idx = attention_mask.sum(-1) - 1
        phi = out.hidden_states[-1][torch.arange(len(idx)), idx]
        return phi.float()
```

Two practical notes:

1. **Which layer?** The last hidden state is the natural choice, but for
   action-expert architectures (π0, GR00T) use the action-expert's hidden state.
2. **Pooling.** OpenVLA's action tokens are decoded autoregressively; a linear
   head on a pooled feature is a different (much cheaper) interface. If you need
   the original token decoder, keep it and attach `P` to the *continuous*
   de-tokenised action instead.

## Step 2 — canonical head and adapters

```python
phi = trunk(pixel_values, input_ids, attention_mask)   # (B, d)
z   = canonical_head(phi)                              # (B, 6) frozen
a   = projection(z) + head_lora(phi)                   # trainable
```

`projection` and `head_lora` are exactly `lowrank_vla.models.layers`.
Initialise `projection` from the target robot's `J†(q_home)`:

```python
from lowrank_vla.train import home_projection
# home_projection(arm) = damped pseudo-inverse of the MuJoCo/analytic Jacobian
# at the arm's home pose; for OpenArm it is the real `mj_jacSite` Jacobian.
proj.set_projection(r_p, init_matrix=home_projection(target_arm))
```

For a real robot, compute `J†` with your own kinematics library (Pinocchio,
PyBullet, `placo`) at the *pre-grasp* configuration used by the demonstrations,
and normalise the twist units to match the action scaling of your data.

## Step 3 — LoRA on the trunk (optional, outside the theorem)

```python
from peft import LoraConfig, get_peft_model

cfg = LoraConfig(
    r=r_l, lora_alpha=r_l, lora_dropout=0.05, bias="none",
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
)
model = get_peft_model(model, cfg)
```

This corresponds to `lora_scope="head+blocks"`. It is strictly more expressive
than the linear class in the theory and is not covered by Theorem 1; report it
separately.

## Step 4 — 8 GB budget

| Component | Setting |
|---|---|
| backbone | 4-bit NF4, `bfloat16` compute |
| LoRA | `r ≤ 16`, `q/k/v/o` only |
| images | 224×224 (native), no tiling |
| batch | 1 with gradient accumulation 16 |
| checkpointing | `gradient_checkpointing_enable()` |
| optimiser | 8-bit AdamW |
| projection | fp32 (it is 48 numbers) |

A 7B model in 4-bit is ≈ 4.2 GB; activations at batch 1 with checkpointing are
≈ 1–2 GB; LoRA + optimiser state ≈ 0.3 GB. The reference `configs/gpu8gb.yaml`
uses the *small* model with a larger batch instead, because the experiment is
about the adapter, not the trunk.

## Step 5 — what to keep from this repo

- `theory/bounds.py` — compute `σ(N)`, `σ(M(I−Q))` and the floor from *your*
  data before committing to a rank budget. This is the practical deliverable:
  a 10-line diagnostic that tells you whether a projection is worth training.
- `sweep.py` — the same `(r_p, r_l)` protocol works with any `run_adapt`
  implementation.
- `analyze.py` — the theory-vs-measurement comparison, including whitening.
- `deploy/bundle.py` — pack the trunk, projection, LoRA and interface metadata
  into one TorchScript artefact with a hardware manifest. The same pattern works
  for a large VLA: trace the frozen trunk + linear adapters and keep the config
  in the manifest.

## Caveats

- Real VLAs output **action chunks** `(T, n)`; either project each step
  independently or treat the chunk as `n·T` dimensions (which changes the rank
  budget interpretation).
- Action normalisation differs per robot; a diagonal normaliser should be folded
  into `P` (it does not change the rank).
- If the pretrained action space is discrete (RT-2 style), a low-rank linear map
  is the wrong model; use a codebook-alignment method instead.
