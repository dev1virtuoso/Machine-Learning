# Experiment 1 — Fisher–Rao geodesic association vs flat baseline

- **Dataset:** `esc50-core50map-hard`
- **Backend:** `qwen_audio`
- **Baseline metric:** `euclidean`
- **Created (UTC):** 2026-12-13T05:23:26.894378+00:00
- **Data:** 180 clips, 90 train / 90 test, 30 concepts

## Verdict

**❌ NOT SUPPORTED** — NOT SUPPORTED at alpha: neither the pairwise nor the full-ranking test established an advantage over the flat baseline; the core hypothesis needs reassessment at this scale (a valid negative result).

Co-primary endpoints: pairwise = False, full-ranking = False (evidence: neither endpoint).

McNemar exact test: *p* = 0.2891 (α = 0.05); accuracy 0.9333 vs 0.8889 (Δ = 0.0444, 95% CI [-0.0222, 0.1111]).

## Calibration diagnostics

| quantity | value |
|---|---|
| temperature | 1.2102 |
| accuracy (train holdout) | 0.8444 |
| NLL before / after | 0.6871 → 0.6662 |
| ECE before / after | 0.0824 → 0.0965 |
| usable | True |

## Primary result (paired distractor trials)

| method | accuracy | 95% CI | trials |
|---|---|---|---|
| Fisher–Rao geodesic | 0.9333 | [0.8778, 0.9889] | 90 |
| flat baseline | 0.8889 | [0.8222, 0.9556] | 90 |

Discordant pairs: b = 6 (Fisher only correct), c = 2 (baseline only correct), odds ratio = 3.0000.

## Co-primary endpoint: full-ranking top-1

Fisher–Rao top-1 0.7778 vs baseline 0.7222 (Δ = 0.0556, 95% CI [0.0111, 0.1000], n = 90).
McNemar exact p = 0.0625; discordant b = 5, c = 0.

## Full-ranking metrics (true concept among all concepts)

| method | top-1 | top-3 | MRR | normalised MRR | mean rank |
|---|---|---|---|---|---|
| Fisher-Rao (geodesic) | 0.7778 | 0.9000 | 0.8499 | 0.8447 | 2.0889 |
| Euclidean in probability space (flat baseline) | 0.7222 | 0.8222 | 0.7924 | 0.7853 | 2.9111 |

## Latency

| operation | p50 (ms) | p95 (ms) |
|---|---|---|
| distance | 0.032 | 0.032 |
| distance_to_all_concepts | 0.014 | 0.014 |
| geodesic_path | 0.653 | 0.665 |
| holonomy_triangle | 0.633 | 0.742 |
| relaxation flow | 107.903 | — |
| model inference (qwen_audio, mps) | 3867.232 | 3921.897 |

Interactive budget (50 ms) satisfied for: distance=True, distance_to_all_concepts=True, geodesic_path=True

## Association observables

- Directionality: mean -0.0168, positive fraction 0.4889 (positive = association flows towards typical concepts).
- Holonomy: 10 concept triples, mean |angle| 12.7849°, mean angle/area 0.2500 (theory K = 0.25), max Gauss–Bonnet relative error 0.0000.

## Example associations

### `3-193767-A-47`

| rank | Fisher–Rao concept | distance | strength |
|---|---|---|---|
| 0 | aircraft flying | 1.097 | 0.0124 |
| 1 | bird chirping | 2.031 | 0.0003 |
| 2 | dog barking | 2.151 | 0.0002 |
| 3 | sneezing | 2.163 | 0.0002 |
| 4 | rooster crowing | 2.168 | 0.0002 |

### `2-74361-A-47`

| rank | Fisher–Rao concept | distance | strength |
|---|---|---|---|
| 0 | aircraft flying | 0.945 | 0.0228 |
| 1 | bird chirping | 2.125 | 0.0002 |
| 2 | dog barking | 2.271 | 0.0001 |
| 3 | rooster crowing | 2.290 | 0.0001 |
| 4 | sneezing | 2.308 | 0.0001 |

### `4-161103-A-47`

| rank | Fisher–Rao concept | distance | strength |
|---|---|---|---|
| 0 | aircraft flying | 0.943 | 0.0230 |
| 1 | bird chirping | 2.132 | 0.0002 |
| 2 | dog barking | 2.286 | 0.0001 |
| 3 | rooster crowing | 2.299 | 0.0001 |
| 4 | sneezing | 2.309 | 0.0001 |

## Reproducibility

- Python 3.12.11 on macOS-27.2.1-arm64-arm-64bit (arm64)
- Geometry config: `{'floor': 1e-08, 'smoothing': 0.15, 'geodesic_points': 17, 'calibration': 'temperature', 'temperature': None, 'anchor_mode': 'text', 'onehot_smoothing': 0.02, 'baseline': 'euclidean', 'strength_temperature': 0.25, 'curvature': 0.25, 'pullback_dims': 8, 'pullback_points': 11}`

Reproduce with:

```bash
frad exp1 --config configs/clap.yaml --manifest <manifest.jsonl> --out results/
```
