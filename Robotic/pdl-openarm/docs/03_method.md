# 03 · PDL method and the report mapping

This document maps every section of the research report (`20261129_01.md`) to its
implementation location and concrete choices in `src/pdl_openarm/pdl/`.

## 1. Assumptions and notation (report §3)

The report assumes a unit direction $u$ such that
$$z = z_c + s\,u + \epsilon,\qquad s=\ln q,\qquad u^\top z_c = 0,\qquad u^\top\epsilon = 0 .$$

Implementation mapping:

| Report | Code |
|---|---|
| $z = f_\theta(x)$ | `models.encoders.ImageEncoder.forward` (64-dimensional) |
| $u_i$ (unit, orthogonal) | `pdl.directions.DimensionalDecomposition.u` (`(m, D)`, projected as unit vectors every step) |
| $u_i^\top z$ | First return value of `DimensionalDecomposition.project()` |
| $(I-u u^\top)z$ | Second return value of `project()` (residual) |
| $s=\ln q$ | Probe label `np.log(force)` |

**Differences from the report (stated explicitly)**: the report's $f_\theta$ is a
pretrained VLM/VLA backbone; this project trains a small CNN (0.8 M parameters) from
scratch on MuJoCo data. Reason: the real backbone and datasets (RH20T etc.) cannot be
obtained offline on a local machine. PDL's only interface to the backbone is "output
$z$", so a small CNN is a legitimate substitute, and it makes "geometry" the only
variable (a test of the report §6.2 "architecture independence").

## 2. Direction initialization (report §4.2)

All three options are implemented in `pdl/directions.py`, selected by
`PDLConfig.init_kind`:

| Option | Implementation | Default in this study |
|---|---|---|
| random | `__init__`: Gaussian + QR | Used when `n_dimensions>1` |
| PCA | `initialize_from_differences()`: SVD of first/last frame differences within an episode | Optional ablation |
| probe | `initialize_from_probe()`: normalized ridge weights | **Default** (`init_kind="probe"`) |

Orthonormalization: re-orthonormalize with modified Gram–Schmidt every
`reorthonormalize_every = 50` steps (report Algorithm 1, line 19). We do not use QR
because the MPS backend does not support `linalg.qr` for that shape.

## 3. Dimensional Equivariance Loss (report §4.3)

```python
# pdl/loss.py
hinge   = (z' - z) @ u - log_alpha      # slope term
purity  = ‖(z' - z) - ((z' - z) @ u) u‖²  # purity term
L_DEL   = mean(hinge² + λ · purity)
```

| Report hyperparameter | This project | Notes |
|---|---|---|
| $\beta$ | 0.1 (ablation 0.03 / 0.3 / 1.0) | `PDLConfig.beta` |
| $\lambda$ | 1.0 (ablation 0.1 / 10) | `PDLConfig.lam` |
| $\gamma$ | 0.01 | Orthogonality regularization weight |
| Loss kind | `exact` (Tier-1) / `rank` (Tier-3) | `PDLConfig.loss_kind` |
| Total loss | $L_{task}+\beta L_{DEL}+\gamma L_{reg}$ | `pdl_objective()` |

**rank variant**: $\ell=\big(\tau-\hat s\,\mathrm{sign}(\ln\alpha)\big)_+^2$.
It trusts only "which one is larger", for data with order relations only (report §4.4
Tier 3).

**Regularization** (report §4.2 equation):
$\sum_i(\|u_i\|-1)^2+\sum_{i\ne j}(u_i^\top u_j)^2$. Implemented by
`orthonormality_loss()` with $\gamma=0.01$.

## 4. Paired data (report §4.4)

| Tier | Report | This project |
|---|---|---|
| 1 (exact) | Same trajectory, different force setpoints in the simulator | **Primary dataset**: same template, same phase, same phase progress; $\ln\alpha$ is computed from the **measured** force (not the setpoint) |
| 3 (order) | Relative magnitude only | `rank_pairs()`: random sign, absolute magnitudes, used for the `pdl_full_rank` ablation |

Why $\ln\alpha$ uses measured values: the actual hold force at a 22 N setpoint is
22.0±0.01 N, but if the controller has residual error, using the commanded value makes
DEL's slope term learn the wrong gain. Measured values guarantee that "the difference
between two episodes of the same template ≟ the true force ratio".

## 4b. Two additions beyond the report's minimal implementation

**(a) Equal-force cross-context pairs (`pdl_null`)**
The report requires $u^\top z_c = 0$ (the force direction is orthogonal to
semantics/context). But Tier-1 pairs (same template, different force) **cannot**
constrain this: the context is identical within a pair, so DEL has no gradient with
respect to $z_c$. We therefore add "equal-force cross-context pairs": two templates,
the same force setpoint, the same phase → $\ln\alpha = 0$. For these pairs only the
slope term $(u^\top\Delta z)^2$ is applied (`PDLConfig.beta_null`), not the purity term
(which would otherwise suppress context information as well).

**(b) Context-calibrated probe (`context_calibrated_probe`)**
At deployment time only one context is visible, so each template's additive offset is
a constant that can be calibrated away. This metric **does not use force labels**
(only the representation and the template id) to remove the offset first, then runs
the same probe. It separates "context offset" from "genuinely undecodable". Both the
report's pooled metric and this metric are reported (see `docs/RESULTS.md` §2b).

## 5. Training algorithm (report Algorithm 1)

`pdl/train.py::train_variant` maps line by line:

| Algorithm line | Implementation |
|---|---|
| 1 initialize $u$ | `_init_directions()` |
| 4–7 pair encoding | `PairDataset` → `z_a, z_b` (same encoder) |
| 8–11 projection/residual/$\ell_{eq}$ | `del_loss()` |
| 13–15 loss composition | `pdl_objective()` |
| 16–18 update | AdamW, encoder lr=3e-4, direction lr=1e-2 |
| 19 re-orthonormalize | Every 50 steps |
| termination/model selection | Compute $R^2$ on **val templates** every epoch, take the best checkpoint |

**Post-hoc variant with a frozen encoder**: the report §4.1 "post-hoc alignment" —
encoder parameters have `requires_grad=False` and only $u$ is trained. $L_{task}$ then
has no trainable parameters, so only $L_{DEL}+\gamma L_{reg}$ is optimized, and model
selection also uses the projected $R^2$.

## 6. Probing and extrapolation (report Algorithm 2 / 3)

| Step | Implementation |
|---|---|
| ridge probe | `eval/probe.py::RidgeProbe` (standardization + closed form, intercept not regularized) |
| $\alpha$ selection | `select_alpha()`: K-fold CV **grouped by episode** |
| Splits | `group_kfold_splits(groups)`, `groups = template_id*1000 + episode` |
| $R^2_{\log}$, $MAE_{\log}$ | `r2_score`, `mae` |
| Selectivity | $R^2(u^\top z)/R^2_{\log}$ (`dimensional_probing_benchmark`) |
| permutation test | 100 label shuffles, reports $p$ (`permutation_pvalue`) |
| bootstrap CI | 500 episode-level resamples |
| Extrapolation | `zero_shot_extrapolation`: fit on $F\le 22$ N, evaluate on $>22$ N |
| $\Delta_{ext}$ | $MAE_{out}-MAE_{in}$ |
| Piecewise linear | `piecewise_fit()`: single breakpoint, detects saturation |

## 6b. Deployment form of the same estimator (live demo)

Algorithm 2 is an offline procedure (encode a dataset, fit a ridge probe, report
$R^2$). The live demo runs the *same* quantity online — the gripper closes on the block, the
pads compress, and the reading is produced from camera frames only — which is the
closest thing to the deployment form of report §7.1:

$$\hat F = \exp\bigl(a\,(u^\top z) + b\bigr), \qquad z = E(2\times128^2\ \text{frames})$$

with $(a,b)$ fitted once on a fixed set of hold frames and **never** on live data.
For PDL variants the probe is the scalar $u^\top z$; for `task_only` / `oracle` /
`force_inject` the encoded direction is meaningless, so the probe is fitted on the
full latent — exactly the distinction `eval/runner.py` makes between "with direction"
and "full-latent" probes. Contact onset is a separate head, $\sigma(w^\top z)$.

The point of showing $u^\top z$ in the HUD is that it is *the* object PDL trains: a
single linear coordinate of $\ln F$ inside a context. Watching it move 1:1 with
$\ln F$ while the orthogonal residual carries the scene is the method, made visible.

## 7. Summary of implementation differences from the report

| Item | Report | This project | Impact |
|---|---|---|---|
| Backbone | Pretrained VLM/VLA | Small CNN trained from scratch | Purer geometry conclusions, but absolute R² cannot be compared directly with the report's numbers |
| Data | RH20T / ForceVLA-Data / TaF / EgoPhys | MuJoCo Tier-1 (controllable, pairable) | Yields **exact** $\ln\alpha$; lower external validity |
| Force sensing | Wrist F/T, tactile | Two silicone pads (k = 4.7 kN/m) on the gripper fingers: spring compression + contact wrench | Physically equivalent ($F=kx$), measured while grasping, cross-validated against the contact wrench |
| Deployment monitoring | Described in §7.4 | `runner.py::monitor` ($u^\top z$ correlation, calibration interval, out-of-range fraction) | Quantifiable |
