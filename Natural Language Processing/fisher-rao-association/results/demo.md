# Experiment 1 — Fisher–Rao geodesic association vs flat baseline

- **Dataset:** `synthetic-demo`
- **Backend:** `synthetic`
- **Baseline metric:** `euclidean`
- **Created (UTC):** 2026-12-13T05:02:21.939258+00:00
- **Data:** 400 clips, 200 train / 200 test, 50 concepts

## Verdict

**✅ SUPPORTED** — SUPPORTED: Fisher-Rao geodesic association is significantly more consistent with held-out labels (evidence from pairwise distractor endpoint); pairwise p=0.0002747, ranking p=0.424.

Co-primary endpoints: pairwise = True, full-ranking = False (evidence: pairwise distractor endpoint).

McNemar exact test: *p* = 0.0003 (α = 0.05); accuracy 0.8900 vs 0.8150 (Δ = 0.0750, 95% CI [0.0350, 0.1200]).

## Calibration diagnostics

| quantity | value |
|---|---|
| temperature | 0.4366 |
| accuracy (train holdout) | 0.6600 |
| NLL before / after | 1.6459 → 1.1469 |
| ECE before / after | 0.3596 → 0.0664 |
| usable | True |

## Primary result (paired distractor trials)

| method | accuracy | 95% CI | trials |
|---|---|---|---|
| Fisher–Rao geodesic | 0.8900 | [0.8450, 0.9350] | 200 |
| flat baseline | 0.8150 | [0.7600, 0.8700] | 200 |

Discordant pairs: b = 16 (Fisher only correct), c = 1 (baseline only correct), odds ratio = 16.0000.

## Co-primary endpoint: full-ranking top-1

Fisher–Rao top-1 0.6450 vs baseline 0.6650 (Δ = -0.0200, 95% CI [-0.0550, 0.0150], n = 200).
McNemar exact p = 0.4240; discordant b = 5, c = 9.

## Full-ranking metrics (true concept among all concepts)

| method | top-1 | top-3 | MRR | normalised MRR | mean rank |
|---|---|---|---|---|---|
| Fisher-Rao (geodesic) | 0.6450 | 0.8300 | 0.7481 | 0.7429 | 2.9900 |
| Euclidean in probability space (flat baseline) | 0.6650 | 0.7250 | 0.7157 | 0.7099 | 6.0000 |
| Embedding cosine (flat baseline) | 0.6450 | 0.8650 | 0.7658 | 0.7610 | 2.3000 |

## Latency

| operation | p50 (ms) | p95 (ms) |
|---|---|---|
| distance | 0.016 | 0.020 |
| distance_to_all_concepts | 0.008 | 0.012 |
| geodesic_path | 0.326 | 0.351 |
| holonomy_triangle | 0.307 | 0.326 |
| relaxation flow | 55.592 | — |
| model inference (synthetic, cpu) | 0.102 | 0.146 |

Interactive budget (50 ms) satisfied for: distance=True, distance_to_all_concepts=True, geodesic_path=True

## Association observables

- Directionality: mean 0.0371, positive fraction 0.6800 (positive = association flows towards typical concepts).
- Holonomy: 10 concept triples, mean |angle| 42.4549°, mean angle/area 0.2500 (theory K = 0.25), max Gauss–Bonnet relative error 0.0000.

## Example associations

### `aircraft_5`

| rank | Fisher–Rao concept | distance | strength |
|---|---|---|---|
| 0 | snoring | 1.488 | 0.0026 |
| 1 | aircraft flying | 1.838 | 0.0006 |
| 2 | train passing | 1.938 | 0.0004 |
| 3 | drilling | 2.027 | 0.0003 |
| 4 | frog croaking | 2.038 | 0.0003 |

### `aircraft_0`

| rank | Fisher–Rao concept | distance | strength |
|---|---|---|---|
| 0 | aircraft flying | 1.654 | 0.0013 |
| 1 | alarm clock | 1.882 | 0.0005 |
| 2 | ocean waves | 1.929 | 0.0004 |
| 3 | train passing | 2.027 | 0.0003 |
| 4 | snoring | 2.037 | 0.0003 |

### `aircraft_1`

| rank | Fisher–Rao concept | distance | strength |
|---|---|---|---|
| 0 | ocean waves | 1.450 | 0.0030 |
| 1 | drilling | 1.859 | 0.0006 |
| 2 | violin music | 2.254 | 0.0001 |
| 3 | alarm clock | 2.369 | 0.0001 |
| 4 | aircraft flying | 2.438 | 0.0001 |

## Reproducibility

- Python 3.12.11 on macOS-27.2.1-arm64-arm-64bit (arm64)
- Geometry config: `{'floor': 1e-08, 'smoothing': 0.0, 'geodesic_points': 17, 'calibration': 'temperature', 'temperature': None, 'anchor_mode': 'prototype', 'onehot_smoothing': 0.02, 'baseline': 'euclidean', 'strength_temperature': 0.25, 'curvature': 0.25, 'pullback_dims': 8, 'pullback_points': 11}`

Reproduce with:

```bash
frad exp1 --config configs/clap.yaml --manifest <manifest.jsonl> --out results/
```
