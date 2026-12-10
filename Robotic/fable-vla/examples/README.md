# Example artifacts (real, from this repository)

Two runs are checked in so you can inspect the artifacts without executing anything.
They are *not* tuned, *not* cherry-picked, and each `REPORT.md` states what it does not
show.

## `deploy_mock_2task/` — closed-loop deployment on the digital twin

Produced by:

```bash
python -m fable deploy --config configs/deploy/mock.yaml \
    --tasks 2 --episodes 2 --eval-episodes 2 \
    --set adaptation.calibration_episodes=2 adaptation.min_samples=32 \
          adaptation.warmup_passes=60 adaptation.lr=0.01
```

| metric | value |
|---|---|
| ACC (final) | 0.250 |
| forgetting | 0.000 |
| learn ACC | 0.250 (task 0: 1.00, task 1: 0.00) |
| gate accept / skip | 0.50 / 0.50 (68 accepted, 68 skipped of 136 proposals) |
| certificate | active at the end; audit task 0 PASS, task 1 WARN |
| wall time | ~4 min (CPU, 50 Hz servo, 10 Hz policy) |

Files worth reading: `REPORT.md` (summary + what it does not show), `decisions.jsonl`
(every gate decision with per-task predicted/upper/quantile/bound), `events.jsonl`
(task boundaries, drift, certificate state), `ticks.jsonl` (servo-tick timing),
`certificate.json` (the sealed certificate), `config_source.yaml` (the exact config).

The story in the numbers: the proxy learns task 0 to 1.00; the certificate then blocks
half of task 1's updates to protect task 0, so task 0 is still at 0.50 after the stream
(no measured forgetting) and task 1 is not learned. That is the stability/plasticity
trade-off with `budget_frac = 1.0` on a two-episode demo — the knob to move it is
`gate.budget_frac`.

## `bench_semantic_conflict/` — semantic-conflict benchmark (appearance subset)

Produced by a 35 s quick run (2 stream tasks + 3 heldout, 6 episodes/task, one seed,
tiny backbone, 8 epochs). `REPORT.md` contains the headline table, per-family CIs, the
gate-necessity verdict and the episode budget analysis; `comparisons.json` has the paired
statistics.

| method | ACC [95% CI] | forgetting | plasticity |
|---|---|---|---|
| sequential LoRA (`fixed_lora_16`) | 0.250 [0.083, 0.417] | 0.000 | 0.250 |
| FABLE (gated) | 0.083 [0.000, 0.250] | 0.000 | 0.083 |

Paired difference −0.167, 95% CI [−0.417, +0.000], Holm p = 0.236 → **inconclusive**, and
the report's verdict is `no_evidence_gate_pays`. That is the point of shipping it: at this
budget the tiny backbone forgets nothing anyway, so the gate only spends plasticity.
Resolving a difference of this size would need ~78 episodes per method; 12 were run.
