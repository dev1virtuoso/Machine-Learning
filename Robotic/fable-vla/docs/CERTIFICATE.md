# The certificate

A forgetting certificate is a small, serialisable, hashed object that says: *for every
task this robot has learned, here is the largest loss increase the next admitted
adapter update may cause, and here is the evidence that the number is true.*

It is not a heuristic score. It has three parts, and each part answers a different
objection.

---

## 1. The analytic part: exact, but only for the registered distribution

For one adapted linear layer (the action head's last linear map) and one registered
task `t`, with `D_t = W − W_ref_t` and frozen input features `h`:

```
L_t(W) − L_t(W_ref_t) = tr(D_t Σ_t D_tᵀ) + 2 tr(D_t G_tᵀ)
```

where `Σ_t = E[h hᵀ]`, `G_t = W_ref_t Σ_t − E[h yᵀ]`, and no stationarity assumption is
made. `W_ref_t`, `Σ_t` (as a rank-`k` spectral sketch) and `G_t` are frozen at
registration; the identity is then evaluable for any candidate `W`, with no stored
data. Proof and caveats: [`THEORY.md`](THEORY.md).

What is stored per task, at production geometry `d = 4096`, `m = 56`, `k = 64`, fp16:

| object | bytes | why |
|---|---|---|
| `W_ref` | 0.87 MiB | the skill being protected |
| `G_t` | 0.87 MiB | keeps the identity exact off-stationarity |
| sketch `U, λ` | 0.50 MiB + `k` | retained input covariance |
| exact `tr(Σ_t)` | 8 | makes the discarded mass boundable, not lost |
| total | ≈ 2.3 MiB/task | vs 128 MiB for an exact float64 covariance |

**The sketch gap is reported, never hidden.** The discarded spectral mass is charged
with `‖D‖₂² · (tr Σ − Σλ)`, which is a valid upper bound, and the certificate exposes
`gap = upper − pred` per task. A sketch does not turn the certificate into a heuristic;
it turns it into an interval whose width you can read off (`storage_report()`).

## 2. The empirical part: finite-sample coverage on the deployment stream

The identity is exact for the moments that were registered. Once the robot is deployed,
the action head's inputs drift (lighting, object placement, camera pose, a new
operator). The predicted number therefore has an error, and the deployment measures it:

```
residual_r = measured ΔL_t  −  predicted ΔL_t          (on labelled deployment samples)
```

`residual` is fed to an **adaptive conformal** update (ACI, Gibbs & Candès 2021):

```
q ← q + γ · (1{residual > q} − α)          q clipped to [0, max_quantile_frac · budget]
bound = pred + q
```

* `q` is a quantile of the *deployment's own* prediction error, not a theoretical
  constant. It widens automatically when the environment changes and narrows when it
  settles.
* The guarantee is long-run coverage: over a deployment stream, at least `1 − α` of the
  realised loss increases fall below `bound`. It is **not** a per-update guarantee, and
  it is not valid if residuals are adversarially non-exchangeable — ACI's own
  assumption, stated here rather than buried.
* `α` and the residual window are in the config (`certificate.conformal`), and the
  realised coverage is written to `decisions.jsonl` every update and audited in
  `REPORT.md`.

Before `min_residuals` measurements exist, the gate runs on the **analytic upper
bound** (`gate_mode: bound`) rather than pretending `q = 0` is calibrated. That is why
a fresh certificate admits updates at all: it over-approximates, it does not
over-claim.

## 3. The invalidation part: it is allowed to say "no"

A certificate has a status and the gate respects it:

| status | meaning | gate behaviour |
|---|---|---|
| `bound` | analytic upper bound only, no calibration yet | admits on `upper` |
| `conformal` | calibrated; `q` covers the residual | admits on `pred + q` |
| `stale` | no labelled sample for `staleness_ms` | conservative `q` inflation |
| `invalid` | drift alarm, or sustained coverage failure | **refuses every update** |

Invalidation is triggered by the drift monitor (mean shift, projected covariance shift,
principal-angle rotation, CUSUM) or by coverage falling more than 0.15 below target for
`max_violations` consecutive audits. Recovery is deliberate: recollect demonstrations,
re-register the task, get a new certificate id. The robot keeps running the last
accepted adapter in the meantime — the certificate governs *learning*, never motion.

## 4. The admission decision

`Certificate.decide(weights, rank, step_scale)` takes the **candidate effective
weights** `W = W_base + D` (one mapping, the same candidate for all tasks), computes
`D_t = W − W_ref_t` per task, and returns:

```json
{
  "accepted": true,
  "utilisation": 0.43,
  "worst_task": 2,
  "per_task": {
    "0": {"pred": 0.0021, "upper": 0.0098, "quantile": 0.0012,
          "bound": 0.0033, "budget": 0.0100, "utilisation": 0.33, "drift_inflated": false},
    "2": {"pred": 0.0039, "upper": 0.0152, "quantile": 0.0012,
          "bound": 0.0051, "budget": 0.0118, "utilisation": 0.43, "drift_inflated": false}
  },
  "rank": 8, "step_scale": 1.0, "reason": "accepted",
  "latency_ms": 4.82, "certificate_id": "3f9c…", "status": "conformal"
}
```

`utilisation = max_t bound_t / budget_t`. The gate walks projection → rank ladder →
step scales and accepts the first point with `utilisation ≤ 1`; otherwise it skips.
Every attempt is written to `decisions.jsonl`, so any refusal can be explained after
the fact.

## 5. Serialisation and integrity

`certificate.json` is self-describing and hash-addressed:

* `certificate_id` = SHA-256 over the task statistics, alpha, budget and mode;
* `verify()` recomputes the digest and fails if any stored matrix was altered;
* `Certificate` is immutable — `with_conformal`, `with_drift`, `invalidate` return a
  **new** certificate with a new id, so an audit log can tell exactly which evidence
  justified which update;
* `storage_report()` returns per-task and total bytes, including the compression ratio
  against the exact-covariance baseline.

Loaded with `Certificate.load(path)`; audited with `fable audit --run-dir …`.

## 6. What the certificate does not claim

* It bounds the **action-head regression objective**, not task success. Success is
  measured separately (`REPORT.md`, `success_matrix.csv`) and the two are never
  conflated. A certificate can be perfectly valid while the policy fails more often,
  because success compounds control error.
* It says nothing about safety. Joint limits, workspace, speed and e-stop live in
  `fable/robot/safety.py` and are enforced *after* the policy, independent of the
  certificate.
* It says nothing about tasks the robot has not registered. A new task is protected
  only once its demonstrations have been frozen into a `TaskCertificate`.
* It is a statement about *one adapted layer* (the theory-exact scope). Adapting two
  layers would need two certificates with their own feature statistics; the deployment
  rejects that configuration rather than approximating it.
