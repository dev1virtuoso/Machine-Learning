# 08 · Experimental results and interpretation

> Results below were produced on the **Galbot-gripper + silicone-pad grasp** dataset
> (24 templates × 8 grip-force setpoints, 192/192 valid episodes) by the default
> protocol: `python scripts/run_experiments.py` — i.e. 5 main variants + 7 ablations,
> **24 epochs each**, batch 48. Machine-generated tables and figures:
> [`docs/RESULTS.md`](RESULTS.md) and `artifacts/results/`.

## 1. Experimental conditions

| Item | Value |
|---|---|
| Platform | OpenArm right arm + Galbot gripper + two silicone pads (12 mm, Shore 00-30) |
| Task | grasp a 60 × 30 × 160 mm block at 105 mm above the table, hold a grip-force setpoint, lift 40 mm, release |
| Grip-force setpoints | 4, 5.6, 8, 11, 16, 22, 31, 45 N |
| Dataset | 24 templates × 8 setpoints = 192 episodes, 5 760 frames, 128×128 |
| Splits | 18 train / 3 val / 3 test templates |
| Encoder | small CNN, 2 × 3 × 128 × 128 input, 64-d latent, trained from scratch |
| Training | 24 epochs, batch 48, AdamW; best checkpoint on val \(R^2\) |
| Probe | ridge on hold frames, splits grouped by episode, \(\alpha\) by grouped CV |
| Extrapolation | fit on \(F \le 22\) N, evaluate on \(F > 22\) N |

## 2. Main numbers (test templates, unseen)

| Variant | \(R^2_{\log}\) | \(R^2(u^\top z)\) | selectivity | \(\Delta_{ext}\) | onset acc. | val \(R^2\) |
|---|---|---|---|---|---|---|
| `task_only` | 0.827 | −0.258 | −0.312 | 0.745 | 0.644 | 0.763 |
| `pdl_posthoc` | 0.827 | −0.172 | −0.208 | 0.745 | 0.644 | −0.218 |
| `pdl_full` | 0.755 | −0.141 | −0.187 | 0.680 | 0.633 | −0.260 |
| `oracle` | 0.748 | −0.028 | −0.037 | 0.301 | 0.700 | 0.674 |
| `force_inject` | **0.999** | **0.205** | **0.205** | **0.027** | 0.700 | 0.769 |

Proprioceptive (joint-state) ceiling: \(R^2 = 0.20\).

## 3. Ablations (all 24 epochs)

| Variant | \(R^2_{\log}\) | \(R^2(u^\top z)\) | \(\Delta_{ext}\) | onset acc. | note |
|---|---|---|---|---|---|
| `pdl_beta_0.03` | 0.462 | −0.020 | 1.152 | 0.633 | DEL too weak → encoder under-trained |
| `pdl_beta_0.3` | 0.789 | −0.041 | 0.310 | 0.633 | |
| `pdl_beta_1.0` | 0.873 | −0.071 | 0.446 | 0.633 | best \(R^2_{\log}\) among vision-only PDL |
| `pdl_lam_0.1` | 0.670 | −0.162 | 0.781 | 0.656 | |
| `pdl_lam_10` | 0.720 | −0.104 | 0.603 | 0.667 | |
| `pdl_full_rank` | 0.708 | −0.267 | 0.610 | 0.633 | rank loss weaker than exact |
| `pdl_dim2` | **0.895** | −0.148 | 0.630 | 0.644 | best \(R^2_{\log}\) overall among vision-only |

What the sweep says:

* **β matters a lot**: β = 0.03 under-trains the encoder (\(R^2_{\log}=0.46\)) while
  β = 1.0 gives the best vision-only decodability (0.873); selectivity stays ≤ 0
  throughout.
* **λ (purity) has little effect** in 0.1–10 — all within 0.67–0.72.
* **rank loss** is worse than the exact ratio loss at the same budget.
* **dim2** (two dimensions) gives the highest full-latent score (0.895) but its
  single-coordinate projection is still non-transferable across templates.

## 4. Findings

### 4.1 The grip force is decodable from pixels; the single direction is not yet context-invariant

A full-latent ridge probe recovers \(\ln F\) with \(R^2_{\log}\approx0.75\)–0.83 on
unseen templates (0.895 for `pdl_dim2`), and `force_inject` reaches 0.999. The
visual cue (silicone pads compressing by 0.4–4.8 mm) is therefore sufficient for a
representation to carry grip force. However the *learned scalar coordinate*
\(u^\top z\) has negative test \(R^2\) for every vision-only variant and selectivity
\(R^2(u^\top z)/R^2_{\log}\) is negative: its zero point moves with the scene
context (template), and a single global probe fitted on unseen templates does not
absorb that shift.

### 4.2 Why this is harder than the previous SEA-probe dataset

In the previous task the compliant foam was large in the image (compression up to
~18 mm, bright yellow cylinder) and dominated the pixels. Here each silicone pad is
18 mm wide in a 128×128 frame and compresses by at most ~4.8 mm (≈2 px at 128 px),
so the image also changes with object width/position and scene nuisance. The model
can still read force with a full-latent probe, but the code's geometry is not
dominated by one direction across contexts.

### 4.3 `force_inject` remains the ceiling — and still needs a force sensor

The force-injected encoder reaches \(R^2_{\log}=0.999\) and zero-shot extrapolation
error 0.027 because the label is handed to it at inference. The task is solvable;
the open question is a vision-only representation whose force coordinate transfers.

### 4.4 Onset accuracy ≈ 0.63–0.70

Frames from `approach` (pre-contact) and `close` (partly pre-contact, partly
ramping) look similar while the pads are still a few millimetres from the block, so
the onset head over-predicts contact (recall 1.0, precision 0.55–0.59). In the
previous push task the gap between probe and plate was large and onset accuracy was
~1.0.

### 4.5 The silicone spring is a trustworthy transducer

In every hold phase the silicone-spring force \(k(x_L+x_R)\) agrees with the
pad–object contact wrench (the `force_n` label) to < 1 %, and the grip-force servo
holds all 8 setpoints to < 1 % error (sim-check mean relative error 0.23 %, 15/15
valid). The dataset is 192/192 valid.

## 5. In-context linearity vs cross-context generalisation

The demo's `R² in-scene` (calibration on hold frames of 3 *training* templates) is
≈ 1.0 for `pdl_full` and ≈ 0.90 for `task_only`, while the cross-template numbers
above are 0.75–0.83. The gap is the per-template offset of \(u^\top z\): inside the
scene that generated the training pairs the coordinate is almost perfectly linear in
\(\ln F\), but its zero point moves with context. The demo therefore replays each
template's exact collection-time scene (Tier-1 setting) and reports in-scene
numbers; it does **not** claim cross-context accuracy.

## 6. Conclusions and next steps

* The hardware change (Galbot gripper + silicone pads on the inner faces, grasping
  instead of pushing) is fully simulated and the full 24-epoch study + ablations run
  end to end: sim-check 15/15, collection 192/192, 12/12 checkpoints evaluated.
* Decodability is preserved (\(R^2_{\log}\approx0.83\)–0.90 for the best vision-only
  variants) but the PDL single direction does not transfer across templates on this
  dataset (negative projection \(R^2\) for all vision-only variants).
* The β sweep shows the method is sensitive to the DEL weight; β = 1.0 and 2
  dimensions give the best full-latent scores.
* Natural next steps: a closer camera or thicker/softer pads to enlarge the visual
  deformation (see `docs/SILICONE.md`), the context-calibrated probe of the report
  (per-template offset removal, which is label-free), and longer β sweeps.
