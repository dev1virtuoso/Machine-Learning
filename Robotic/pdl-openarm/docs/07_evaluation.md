# 07 · Evaluation

## 1. Dimensional Probing Benchmark (report Algorithm 2)

Procedure (`eval/benchmark.py`):

1. Take **hold-phase** frames from the test templates, $s=\ln F$, $F>1$ N;
2. `groups = template_id * 1000 + episode`;
3. Select the ridge $\alpha$ with grouped K-fold ($10^{-3}\ldots10^{2}$);
4. Report $R^2_{\log}$, $MAE_{\log}$, and the probe slope;
5. **Selectivity** $=R^2(u^\top z)/R^2_{\log}$ (does a single direction carry all the
   information?);
6. permutation test (100 runs) and episode bootstrap (500 runs);
7. For multiple directions, also a cross-prediction matrix and orthogonality score
   (`cross_prediction_matrix`, used by the $m=2$ ablation).

Metric meanings:

| Metric | Meaning | Ideal |
|---|---|---|
| $R^2_{\log}$ | Decodability of force magnitude | ↑ |
| $MAE_{\log}$ | Log error (0.2 ≈ 22% multiplicative error) | ↓ |
| selectivity | Is one direction enough (low-dimensional code)? | → 1 |
| slope | Probe slope (log-linear) | → 1 |
| p-value | Significantly better than shuffled labels? | < 0.05 |

## 2. Zero-shot extrapolation (report Algorithm 3)

* Fit the probe on $F\le 22$ N;
* Evaluate on $F\in\{31,45\}$ N;
* $\Delta_{ext}=MAE_{out}-MAE_{in}$;
* $\hat\beta_{out}$: regression slope of predicted values on true values (ideal 1);
* Piecewise linear fit (single breakpoint) to detect "saturation/collapse".

**Interpretation**: if the representation is log-linear, out-of-range error grows only
with "distance from the training range × slope deviation" (report Proposition 3). Only
a small $\Delta_{ext}$ plus $\hat\beta\approx1$ means the **geometry** is correct, not
merely that "the in-range fit looks good".

## 3. Other measurements

| Measurement | Location | Purpose |
|---|---|---|
| onset accuracy / precision / recall | `runner.onset_accuracy` | Confirm that $\beta$ does not sacrifice task ability |
| proprioceptive ceiling | `runner.proprioceptive_ceiling` | Linear ceiling on the force information in the robot's own state |
| deployment monitor | `monitor` in `runner.evaluate_checkpoint` | Correlation of $u^\top z$ with $\ln F$, calibration interval, out-of-range fraction (report §7.4) |
| Statistical test | `probe.permutation_pvalue` | Avoid small-sample false positives |

## 3b. Live in-scene scoring (demo)

The live demo scores itself on the fly, so the audience never has to trust a
precomputed table. Two numbers appear in the HUD:

| HUD field | Computed from | Comparable to |
|---|---|---|
| `R² in-scene` | 1-D ridge `ln F ~ u^T z` fitted on hold frames of 3 *training* templates, evaluated on the same set | "is the coordinate linear inside a context" (≈1.0 when PDL converges) |
| `R² val` | the trainer's per-epoch probe on 3 unseen val templates | cross-context decodability, i.e. the model-selection signal |
| `LIVE SCORE` | cumulative R² over every scored live estimate, `MAE` in newtons, onset accuracy | an online version of §1, on fresh MuJoCo pixels |

Live scoring is restricted to the phases the dataset actually stores frames for
(`approach`, `close`, `hold`); `settle`/`traverse`/`lift`/`lower`/`release`/`retract`
are shown but not scored, so the number stays comparable to the offline benchmark.
Grip force is scored only while in contact (`F > 1 N`). The `R² in-scene` and `R² val` columns are expected to
differ a lot (1.00 vs ~0.1-0.3): that gap *is* the cross-context offset discussed in
§08.4, not a bug.

## 4. Protocol fairness

* All variants use the **same** test templates, the same probe (ridge), and the same
  set of $\alpha$ values;
* The probe only sees **in-range** frames of the test templates;
* `force_inject` is fed the true force at evaluation time (that is its definition, and
  also why it cannot be deployed; the vision-only requirement of report §7.1);
* `oracle` is a ceiling, not an "opponent" — it requires absolute labels.

## 5. Interpretation guide

| Observation | Conclusion |
|---|---|
| High baseline $R^2$, low selectivity | Information is in the latent but spread out; PDL should raise selectivity and extrapolation |
| Low baseline $R^2$, high oracle | The representation has not learned the information; PDL should show a clear gain |
| Oracle is also low | Insufficient visual information (report §5.5 failure condition 1); change modality rather than tuning DEL |
| $\hat\beta_{out}\ll1$ with a piecewise breakpoint | Visual cue saturation (failure condition 2) |
| PDL's onset drops a lot | β is too large and interferes with the task (report §7.3 risk 3) |
