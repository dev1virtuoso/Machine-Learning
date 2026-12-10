# Operations

How to run, watch, debug and roll back a FABLE deployment.

## 1. Run directory reference

Every `fable deploy` writes `runs/<name>/<name>-<timestamp>/`:

| file | contents |
|---|---|
| `config.json` | the fully-resolved deployment config (re-runnable, fingerprinted) |
| `preflight.json` | static checks and their outcome |
| `tasks.json` | the task stream: slot, name, instruction |
| `certificate.json` | the last sealed certificate (immutable, content-hashed) |
| `task_NN_<name>.json` | per-task result: episodes, success + CI, ref loss, budget, gate stats, audit |
| `summary.json` | ACC / forgetting / learn-ACC / composite / gate stats / certificate storage / adaptation status |
| `success_matrix.csv` | rows = model after task *i*, columns = task *j* evaluated |
| `REPORT.md` | human-readable report, including what it does not show |
| `ticks.jsonl` | one line per servo tick: timing, health, clamp/miss flags, adapter version |
| `events.jsonl` | loop events, task boundaries, drift alarms, certificate invalidation |
| `decisions.jsonl` | every gate decision with per-task predicted/upper/quantile/bound |
| `adapters.jsonl` | every published adapter version (fingerprint, rank, parent, certificate id) |
| `latency.json` | per-stage p50/p95/p99 (read, policy, supervisor, send, tick) |

All files are append-only JSONL or atomically-replaced JSON, so a crashed run leaves a
readable directory.

## 2. Normal sequence on a new cell

```bash
python -m fable preflight  --config configs/deploy/openarm_v2.yaml
python -m fable robot-check --config configs/deploy/openarm_v2.yaml
python -m fable robot-check --config configs/deploy/openarm_v2.yaml --execute --i-understand-the-robot-moves
python -m fable deploy     --config configs/deploy/openarm_v2.yaml --tasks 1 --episodes 1 \
       --set runtime.control_hz=2 --i-understand-the-robot-moves
python -m fable audit --run-dir runs/openarm-v2-deploy/<stamp>
```

Only after the audit on the 1-task run says PASS or WARN-with-explanation do you run the
full stream. The audit is the gate on *your* confidence, not on the robot's.

## 3. What to watch while it runs

| signal | where | healthy | action |
|---|---|---|---|
| `ticks_missed` / `missed` in ticks | `latency.json`, `ticks.jsonl` | 0 or a handful | raise `servo_hz` tolerance, lower policy rate, check host load |
| `p99 tick` vs servo period | `latency.json` | < 50% of period | lower `control_hz`, move gate work off-host |
| `policy_ms` | ticks | flat | investigate thermal throttling / competing processes |
| `clamped` fraction | ticks | small | action scale too large or envelope too tight |
| `accept_rate` | `decisions.jsonl`, `summary.json` | 0.4–1.0 | `skip_rate` 1.0 means the budget is exhausted or the certificate is stale |
| `utilisation` | decisions | < 1, not pinned at 1 | increase `budget_frac` or accept lower plasticity |
| `coverage` | decisions (`conformal_update` events) | ≥ 1 − α | if it stays below, the certificate is invalidated after `max_violations` |
| `drift.level` | events | `ok` | `warn` → more calibration soon; `alarm` twice → invalidated |
| `certificate_status` | summary | `active`/`calibrated` | `invalid` → recollect demos and re-register |
| `adapter version` | `adapters.jsonl` | advancing during adaptation | frozen → gate is skipping every update |

## 4. Stopping, pausing, rolling back

* **Stop** — `Ctrl-C` calls `shutdown()` (graceful stop, last command held), or
  `touch /tmp/fable.estop` for an immediate latched stop. The physical e-stop always
  wins; see `docs/SAFETY.md`.
* **Pause adaptation, keep controlling** — set `adaptation.enabled: false` and restart;
  the robot runs the current adapter with no further updates. There is no runtime toggle
  by design (no dangling thread mutating the adapter behind an operator's back).
* **Roll back the adapter** — `AdapterBank.rollback(version)` republishes the content of
  an earlier version as a new version (its `fingerprint` equals the target's, so it is
  bit-identical) and records `meta.rollback_from`. Use it after a bad audit; the
  certificate is *not* rolled back with it, so re-register before adapting again.
* **Invalidate the certificate** — the worker does it for you on drift or coverage
  failure; to do it manually, re-register the task (new demonstrations ⇒ new
  `TaskCertificate` ⇒ new certificate id).

## 5. Common failures

| symptom | likely cause | first check |
|---|---|---|
| `policy_failures>N` → FAULT | policy raised, returned wrong shape, or the observation had no images | `events.jsonl` reason, camera topics, `policy.act` in isolation |
| `SAFE_HOLD` immediately | stale `/joint_states`, watchdog trip, or supervisor clamp storm | `safety.state_freshness_ms`, `robot-check`, `clamped` counts |
| certificate `invalid` quickly | drift alarm twice, or coverage failure | worker log, `events.jsonl`, `drift.*` thresholds |
| `skip_rate` 1.0 | budget exhausted / ladder cannot find an admissible rank | `budget_frac`, `rank_ladder`, per-task `bound` vs `budget` in decisions |
| no `adapters.jsonl` growth | gate skipping, or `adaptation.enabled: false` | `decisions.jsonl`, `worker.status()` in summary |
| audit FAIL | predicted vs measured forgetting disagree beyond tolerance | real distribution shift; re-register or lower `budget_frac` |

## 6. Telemetry sink

`telemetry.jsonl: true` writes the JSONL files above. `telemetry.prometheus: true` serves
text metrics on `telemetry.prometheus_port` (stdlib HTTP server, gauges/counters:
ticks, misses, gate accept rate, last utilisation, adapter version, certificate status).
The writer is a bounded-queue background thread: when it falls behind, records are
dropped and counted (a late servo command is never acceptable). `JsonlTelemetry.stats`
reports `dropped`.

## 7. Reproducing a run

The run directory is self-describing:

```bash
python -m fable deploy --config runs/<name>/<stamp>/config.json
```

Config fingerprints are printed in `preflight.json`, `summary.json` and `REPORT.md`;
adapter fingerprints are in `adapters.jsonl`. If two of these disagree with a report,
the report was not produced by that config/adapter pair.
