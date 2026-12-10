# notes-certify — integration contracts and needed changes outside `fable/certify`

This note records, for the deployment subsystems that consume the certificate stack,
the conventions that are easy to get wrong, and the (small) changes that are needed
**outside** `fable/certify/` but were not made here because they live in files owned
by other subsystems.

## Conventions the consumer must follow (already implemented here)

1. **Candidate weights, not deviations.**
   `Certificate.decide(weights, *, rank, step_scale, now_ns)` and
   `Certificate.bound_of(task_id, weights)` take
   `weights: Mapping[str, np.ndarray]` with `weights[layer] = W_base + D` `(m, d)` —
   the matrix that would actually be applied, the *same* candidate for every task.
   Per task the certificate forms `D_t = weights[layer] - task.stats.W_ref`
   internally, which is the only way one candidate can be checked against `T`
   different reference points. A layer missing from `weights` contributes zero for
   the tasks registered on it and those tasks are skipped from the utilisation
   maximum. `DeltaPredictor.predict/decide(deltas)` keeps the lower-level
   *shared-deviation* convention and is not used by the certificate.

2. **Conformal scores are magnitudes.**
   `AdaptiveConformal.update(score)` accepts either a one-sided shortfall
   `max(0, measured - pred)` or a **signed** residual `measured - pred`; signed
   values are converted to `|residual|` internally (two-sided coverage, which
   implies one-sided coverage of the certified upper bound).
   `SplitConformal.calibrate` does the same. `ConformalState.residuals` therefore
   holds magnitudes and `ConformalState.coverage == P(|residual| <= q)`.

3. **`status` gates admission.**
   `"invalid"` and `"stale"` always refuse. In `gate_mode="conformal"`, an
   `"uncalibrated"` state (`n < min_residuals`) refuses with reason
   `"conformal_uncalibrated"`: `q = 0` would silently over-claim. The worker's
   current workaround (start in `"bound"` mode, switch once calibrated) is the
   intended pattern.

4. **Staleness is certificate-level.** The certificate stores `staleness_ms`
   (default 60 s) and `inflate_per_stale`; `status_at(now_ns)` returns `"stale"`
   once `now_ns - conformal.updated_ns > 1e6 * staleness_ms`, and
   `ConformalState.q_effective(staleness_ms, now_ns, inflate_per_stale)` is the only
   place inflation is applied (so it is never double counted).

5. **Immutable revisions.** `Certificate` is a frozen dataclass; `with_conformal`,
   `with_drift` and `invalidate` return a new version with a new
   `certificate_id`. `to_dict`/`to_json`/`save` are lossless (float64 through JSON)
   and `load`/`from_dict`/`verify` reject a tampered task-statistics digest.
   `decide` is a pure function of `(certificate, weights, rank, step_scale, now_ns)`.

## Needed changes outside this subsystem

These are in `fable/deploy/adapt/worker.py` (owned by the `adapt`/lead workstream) and
were observed on a mock deployment run (`fable deploy --config
configs/deploy/mock.yaml --tasks 2 --episodes 1 --eval-episodes 1`).

**(a) `_audit_conformal` counts coverage violations while the state is still
`"uncalibrated"`.** On the run, `ConformalState` had `n = 4` (min is 30), `q` still
growing (`0.008 -> 0.032`) and `coverage = 0.0`; three such cycles set
`_violations >= max_violations` and invalidated the certificate with
`conformal_coverage_failure` before ACI could calibrate. Suggested guard:

```python
if state.status == "calibrated" and coverage + 0.15 < 1.0 - alpha:
    ...  # coverage shortfall is a real failure only once calibrated
```

**(b) Prefer counting coverage failures against the certified bound.**
`measured > pred + q_effective` (equivalently `residual > q_effective`) is the
miscoverage event the bound promises; the current `coverage` from the state is a
window statistic and its `+0.15` slack is arbitrary. If the raw residual is kept,
compare it to `state.q` (magnitudes), not to `0`.

**(c) Drift invalidation policy.** `_update_drift` invalidates the certificate on the
first `"alarm"`. In a task-incremental stream the next task's feature distribution
*is* expected to differ from the registered one, and `DriftConfig` already has a
`"warn"` level. A hard first-alarm invalidation therefore disables adaptation on the
first genuinely new task; consider requiring repeated alarms (or an explicit
`drift.invalidate_on_alarm` flag), and keep `Certificate.with_drift` (which records
the report and, in conformal mode, inflates by `trace_ratio`) as the non-fatal path.

**(d) Register/measure on the same monitor and the same `R`.** `FeatureMonitor`
stores the registered projection coordinates `R^T Sigma R`; registration and live
queries must use the same monitor (or a monitor with the same `seed`, `dim`,
`projection_rank`). The current per-task `_registered_monitors` mapping is the right
pattern; do not recreate the monitor between registration and report.

## Measured integration numbers (mock run, 2 tasks, 1 episode)

* gate decision latency: 0.4–2.9 ms (d = 128 toy head, 2 tasks);
* certificate size: one task summary = sketch + `W_ref` + `G`;
* at the production width (d = 4096, k = 64, fp16) one task's sketch is 524 424 B
  (512 KiB) versus 134 217 728 B (128 MiB) for a dense float64 covariance —
  a factor of 255.9 (see `Certificate.storage_report()`).
