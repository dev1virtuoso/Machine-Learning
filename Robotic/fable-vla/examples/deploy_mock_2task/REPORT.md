# Deployment report — mock-deploy

- run dir: `runs/mock-deploy/mock-deploy-20261208-220711`
- config fingerprint: `46232cff9e23d154`
- robot: `mock` (openarm_v2, eef_delta)
- policy: `sim` d=129 chunk=8
- adaptation: mode=`gated`, gate=`conformal`, budget_frac=1.0, sketch_rank=32

## Result

| metric | value |
|---|---|
| ACC (final) | 0.250 |
| forgetting | 0.000 |
| learn ACC | 0.250 |
| composite | 0.250 |
| gate accept rate | 0.500 |
| gate skip rate | 0.500 |
| gate mean latency | 2.22 ms |

## Per-task

| # | task | success (95% CI) | ref loss | budget | cert status | auditor |
|---|---|---|---|---|---|---|
| 0 | grasp_red_cube | 1.00 (0.34–1.00) | 32.64064 | 32.64064 | active | n/a |
| 1 | grasp_blue_ball | 0.00 (0.00–0.66) | 5.97458 | 5.97458 | active | WARN |

## Success matrix

Rows: model after learning task *i*. Columns: task *j* evaluated with the final instruction.

| after \ task | 0 | 1 |
|---|---|---|
| 0 | 0.50 | — |
| 1 | 0.50 | 0.00 |

## What this report does and does not show

* It *does* show measured closed-loop success, measured forgetting, and the certificate's
  predicted-vs-measured audit for exactly this run.
* It does *not* show that the same numbers hold on a different robot, camera setup, object set
  or VLA checkpoint. The certificate is re-calibrated per deployment; so must these numbers be.

*Elapsed: 44.2 s.*
