# LowRank-VLA

**Joint theory and system for action-space low-rank linearization and LoRA rank in cross-embodiment VLA adaptation.**

[![CI](https://github.com/your-org/lowrank-vla/actions/workflows/ci.yml/badge.svg)](.github/workflows/ci.yml)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](pyproject.toml)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Tests](https://img.shields.io/badge/tests-26%20passed-brightgreen.svg)](tests)

A frozen vision-language-action model, a **rank-`r_p` linear projection** into a
new robot's joint space, and a **rank-`r_l` LoRA residual**. This repository
contains the theory of how the two ranks trade off, a dependency-free kinematic
simulator with two morphologies, the full adaptation pipeline, and the scripts
that reproduce every number below.

```bash
pip install -e ".[dev]" && make quickstart
```

---

## TL;DR

- **Theory.** The adapted action head is `P W_c + B A`, so its rank is at most
  `r_p + r_l`. That gives a hard rank-budget lower bound (Eckart–Young) and an
  *irreducible floor*: whatever part of the embodiment operator is not a
  function of the canonical action can never be absorbed by the projection and
  must be paid for in LoRA rank.
- **Measurement.** On a 7-DoF target arm the frozen-trunk estimate puts
  **98.2 % of the ideal action map outside the 6-dimensional canonical row
  space**. The theory predicts — correctly — that the projection alone cannot
  transfer, and that a large LoRA floor is unavoidable in this setting.
- **Positive control.** Applying the *same* rank-6 analytic projection to a
  state-aware canonical command reaches **100 %** success on both arms. The
  projector is fine; it is the **frozen 6-D command** that is the bottleneck.
- **System.** ~200k-parameter reference VLA, two arms (6-DoF and 7-DoF), a
  NumPy renderer, a task-space expert, theory-instantiation code, a rank sweep,
  and generated figures. Runs end-to-end on a laptop CPU; no MuJoCo, no
  downloads.

---

## The question

A pretrained VLA emits some general action representation. Each robot has a
different action space, kinematics and limits. Standard LoRA adapts *everything
at once*, and the capacity spent aligning the action interface is
indistinguishable from the capacity spent on the task. Can a **low-rank linear
map absorb the embodiment difference**, and if so, **how much LoRA rank is left
over for the residual**?

This repo answers it with a controlled experiment in which the *only*
systematic difference between source and target is the embodiment operator
`J†(q)`.

---

## Theory in four lines

Let `φ` be the frozen feature, `W_c` the frozen 6-D canonical head (`z = W_c φ`),
`M` the ideal linear map from `φ` to the target action, `Q` the projector onto
`row(W_c)`, and `N = M W_c^T (W_c W_c^T)^{-1}`.

1. **Rank budget.** `rank(P W_c + BA) ≤ r_p + r_l`, so
   `err ≥ Σ_{i > r_p+r_l} σ_i(M)²`.
2. **Exact collapse (no bottleneck).** If `W_c = I`, only `r_p + r_l` matters.
3. **Bottleneck.** `M − P W_c = M(I−Q) + (N−P)W_c`, orthogonal terms; the first
   is invisible to *any* projection.
4. **Irreducible floor.** `err(r_p, r_l) ≥ Σ_{i > r_l} σ_i(M(I−Q))²`, with
   equality as `r_p → ∞`.

The full statements, proofs, the data-weighted version, and the Rademacher bound
are in **[docs/THEORY.md](docs/THEORY.md)**. Every constant is computable from
the frozen features; `lowrank_vla.theory` implements all of them.

---

## Results (measured in this repository)

All numbers below were produced by the commands in
[`docs/REPRODUCE.md`](docs/REPRODUCE.md) on an Apple M2 (MPS). The full sweep is
reproducible with `make sweep`; the snapshot in [`results/`](results) contains
the theory instantiation, its figures and a short report.

**Sanity / oracle.** The task-space expert reaches every held-out goal:
`success = 1.00`, median distance `0 m`.

**Source pre-training.** The 6-DoF source policy reaches **0.71** success on 48
held-out goals (oracle `1.00`), with held-out action RMSE `0.018 rad`.

**The analytic projection is not the problem.** Replacing the learned policy
with `Δq = J†(q_home) · z_expert` — one **rank-6 linear projection**, no learning
— reaches **1.00** success on both `S6` and `T7`. Closed-loop feedback absorbs a
fixed projection error, so a low-rank projector is sufficient *when the command
it receives is state-aware*.

**The canonical command is the problem.** The theory instantiation on the target
demonstrations (2 791 held-out samples, feature dim 65, canonical dim 6, action
dim 7):

| quantity | value |
|---|---|
| `rank(M)` at 99 % energy | **7** (of 7 action dims) |
| `rank(N)` at 99 % energy | **4** (of 6 canonical dims) |
| `rank(M(I−Q))` at 99 % energy | **7** |
| energy outside `row(W_c)` | **98.2 %** |
| predicted RMSE floor (`r_p → ∞`, `r_l = 0`) | **≈ 0.031** |

![spectra](results/fig_spectra.png)

The `6`-dimensional canonical head can reach only a `6/65` subspace of the frozen
feature space, and the measured ideal map is essentially orthogonal to it. The
prediction is therefore a **large, irreducible LoRA floor** — and that is what
adaptation exhibits.

**Adaptation.** One complete cell of the frontier, `(r_p, r_l) = (2, 8)` with
block-level LoRA, 16 epochs: success **0.19** (reach 0.19), final distance
`0.082 m`, held-out action RMSE `0.016 rad`. The zero-shot projection in the same
cell is `0.00`, so *all* of the transfer came from the residual adapters, not
from `P` — exactly what the 98.2 % figure predicts.

```bash
make sweep     # resume-friendly; fills in the remaining cells
make analyze   # regenerates results/REPORT.md + the six frontier figures
```

**Why this is a useful negative result.** The strong form of the thesis — "a
low-rank projection absorbs the embodiment gap, so LoRA rank can be small" —
fails here, and the theory says precisely why and by how much. The projector is
not the limiting factor; the **dimension of the canonical action** is. The
practical consequence is testable with the shipped diagnostic: compute
`||M(I−Q)||²/||M||²` on your own frozen features before committing to a
projection-first adaptation recipe
(`python -m lowrank_vla.cli theory --ckpt ...`).

## What is in the box

| Path | What it is |
|---|---|
| [`src/lowrank_vla/sim/`](src/lowrank_vla/sim) | serial-arm kinematics, NumPy renderer, task-space expert, goals, episodes |
| [`src/lowrank_vla/models/`](src/lowrank_vla/models) | reference VLA, `LowRankProjection`, LoRA layers |
| [`src/lowrank_vla/theory/`](src/lowrank_vla/theory) | spectra, bounds, floors, allocation solver |
| [`src/lowrank_vla/train.py`](src/lowrank_vla/train.py) | pre-training and adaptation |
| [`src/lowrank_vla/sweep.py`](src/lowrank_vla/sweep.py) | the `(r_p, r_l)` grid |
| [`src/lowrank_vla/analyze.py`](src/lowrank_vla/analyze.py) | theory instantiation, figures, generated report |
| [`docs/THEORY.md`](docs/THEORY.md) | statements + proofs |
| [`docs/METHOD.md`](docs/METHOD.md) | architecture and design rationale |
| [`docs/EXPERIMENTS.md`](docs/EXPERIMENTS.md) | protocol and decision rules |
| [`docs/REPRODUCE.md`](docs/REPRODUCE.md) | exact commands |
| [`docs/INTEGRATION.md`](docs/INTEGRATION.md) | OpenVLA / PaliGemma / 8 GB recipe |
| [`docs/LIMITATIONS.md`](docs/LIMITATIONS.md) | threats to validity |

## Quickstart

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
pytest -q                       # ~40 s, 26 tests
make quickstart                 # pre-train -> sweep -> figures -> report
```

Individual stages:

```bash
lvla pretrain --out runs/pretrain
lvla adapt    --ckpt runs/pretrain/best.pt --rp 6 --rl 8 --scope head+blocks
lvla theory   --ckpt runs/pretrain/best.pt --out results/theory.json
lvla sweep    --ckpt runs/pretrain/best.pt --out runs/sweep --rp 0,2,4,6 --rl 0,4,8
lvla analyze  --sweep runs/sweep --ckpt runs/pretrain/best.pt --out results
```

Override any config field without editing YAML:

```bash
lvla sweep --ckpt runs/pretrain/best.pt --out runs/sweep_big \
  --set sweep.epochs=16 --set data.n_target=400
```

## Configuration

Three configs ship in [`configs/`](configs):

| file | purpose |
|---|---|
| `quick_cpu.yaml` | laptop reproduction (CPU/MPS) |
| `gpu8gb.yaml` | 8 GB GPU / larger model / block LoRA |
| `ci_smoke.yaml` | one-epoch CI run |

## Design notes you should know before reading the numbers

1. **The reference model receives the object pose as an extra proprioceptive
   input** (`model.use_target_pose: true`). This isolates the action-interface
   question from the perception question; set it to `false` to force the model
   to read the target from the image only.
2. **The projection is frozen during pre-training** and initialised from
   `J†(q_home)`; the source policy uses a full-rank residual for the
   state-dependent part. Adaptation replaces that residual with a rank-`r_l`
   one — which is exactly the quantity the theorem constrains.
3. **Block-level LoRA is outside the linear theorem.** The exact rank-budget
   statements are for the head residual; block LoRA is reported separately.
4. **Success is not action error.** The report always shows both.
## License

MIT — see [LICENSE](LICENSE).
