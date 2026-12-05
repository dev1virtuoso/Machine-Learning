# 05 · Dataset

## 1. Scale

| Item | Value |
|---|---|
| Templates | 24 (force-plate position ±12 mm; camera/light/distractor variation) |
| Force setpoints | 4, 5.6, 8, 11, 16, 22, 31, 45 N (log-spaced) |
| Episodes | 192 |
| Frames stored per episode | 30 (advance 6 + press 12 + hold 12) |
| Total frames | 5 760 |
| Resolution | 128 × 128 RGB |
| Disk | ~50 MB (npz compressed) |

The force span is $\ln(45/4)=2.42$, enough for zero-shot extrapolation with
"in-range $F\le22$ N, out-of-range 31/45 N".

## 2. File layout

```
artifacts/data/tier1/
├── manifest.json           # settings, cameras, tool parameters, valid rate
├── summary.json
└── templates/
    ├── t000.npz            # 8 force setpoints × (30 frames + 1775-step control log)
    └── ...
```

The keys and shapes of each npz are documented in the docstring of
`src/pdl_openarm/data/schema.py`. The important ones:

| Key | Shape | Description |
|---|---|---|
| `images` | (8, 30, 128, 128, 3) uint8 | Selected frames |
| `frame_phase` | (8, 30) int8 | Phase (`advance/press/hold`) |
| `frame_progress` | (8, 30) float32 | Progress within the phase, 0–1 (used for pairing) |
| `frame_log_idx` | (8, 30) int32 | Index into the log arrays |
| `force_n` | (8, 1775) float32 | Measured axial force |
| `sea_force` | (8, 1775) float32 | Spring force (cross-validation) |
| `compression` | (8, 1775) float32 | Tool compression (m) |
| `qpos` / `qvel` | (8, 1775, 7) | Arm joints |
| `phase` | (8, 1775) int8 | Phase at each control step |
| `force_sp` | (8,) | Setpoint |
| `valid` | (8,) bool | Validity |

## 3. Tier-1 pairing

`data/pairs.py::build_pairs(template, frame_kind="hold")`:

* Take two episodes of the same template ($F_j > F_i$) and frames with the same phase
  and the same phase progress;
* $\ln\alpha = \ln(\bar F_j / \bar F_i)$ is computed from the **measured** hold force;
* Keep only `valid` episodes.

Each template yields $P(8,2)\times 12 = 672$ pairs; the 18 training templates give
12 096 pairs.

The live demo relies on this structure: it **replays a template**, regenerating that
template's plate offset and its camera/light/distractor variation from the collection
seeds (`data.seed`, `data.seed + 7`), and only changes the force setpoint. A demo
episode is therefore a genuine Tier-1 scene — same context, new force — which is why
its in-scene readings land within 0.15 N instead of carrying the cross-context offset
reported in §08.4.

## 4. Splits

```python
template_split(n_templates=24, n_train=18, n_val=3)  ->  train 0..17, val 18..20, test 21..23
```

* **The encoder only ever sees training templates.**
* The probe is fit on in-range frames of the test templates and evaluated on
  out-of-range frames of the same templates.
* All CV is grouped by `(template, episode)` to prevent same-episode frame leakage.
* Validation templates are used only for checkpoint selection ($R^2$ or projected
  $R^2$).

## 5. Data quality

`sim-check` runs one episode for each setpoint × 2 force-plate offsets:

| Metric | Result |
|---|---|
| Mean relative force error | **< 0.2%** |
| Worst relative error | < 0.5% |
| Valid rate | 192/192 |
| SEA vs. contact-force agreement | Difference < 0.15 N |

## 6. Check that the visual cue is learnable

The fastest way to confirm that "force information is really present in the input" is
a supervised regression directly on the images (the `oracle` variant); its
$R^2_{\log}$ is the information ceiling of this dataset. Results are in
`docs/08_results.md`.
