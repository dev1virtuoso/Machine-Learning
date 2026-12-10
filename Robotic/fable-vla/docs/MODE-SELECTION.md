# Mode selection: does the gate pay for itself?

The strongest objection to per-step admission control on a large VLA is not that it is
wrong — it is that it may be **unnecessary**. Large backbones have enough
representational redundancy that plain sequential LoRA fine-tuning is often stable;
recent continual-RL results on large VLAs suggest that simple sequential fine-tuning can
match or beat more elaborate CRL methods. If that holds for your deployment, FABLE's
certificate is complexity you should not pay for.

Rather than argue, the deployment **measures it on your task stream** and can run without
the gate.

## 1. The three modes

| `adaptation.mode` | behaviour | when to use |
|---|---|---|
| `plain` | sequential LoRA, no gate, no certificate constraint (the certificate may still be *recorded* for offline auditing) | when the evidence says the gate buys nothing |
| `gated` | full FABLE: projection → rank ladder → step scale → skip, with the certificate | when forgetting actually threatens earlier tasks |
| `auto` | runs both on a short probe of the deployment's own task order and selects | the default for a new cell |

`gate.mode` is orthogonal and controls *what* the gate compares against:
`conformal` (pred + calibrated quantile), `bound` (analytic upper bound),
`analytic` (point prediction only), `off`.

## 2. The decision procedure

`fable decide-gate` (research simulator) and `verify --mode auto` (deployment) run the
task stream twice under identical protocols, once ungated and once gated, and compare:

* **composite** `ACC·(1−F)` — the headline,
* **forgetting** `F` — the thing the gate exists to reduce,
* the paired accuracy difference with a 95% CI and the episode budget needed to resolve
  it (`fable/deploy/adapt/mode.py`).

The pre-registered rule:

```
if gated.composite − plain.composite > min_improvement and gated.forgetting < plain.forgetting:
        → gated
elif plain.forgetting ≤ max_plain_forgetting and the difference is not resolved:
        → inconclusive   (keep the safe default, report the episode budget needed)
elif plain.forgetting ≤ max_plain_forgetting:
        → plain          (the gate does not pay for itself here)
else:
        → gated          (plain forgets too much)
```

Defaults: `min_improvement = 0.05`, `max_plain_forgetting = 0.10` (both config,
`adaptation.auto_*`). They are *pre-registered thresholds*, not tuned per run — changing
them changes the verdict and the report records the values used.

## 3. Reading the verdict

`GateNecessityVerdict` (and its markdown rendering) contains the two outcomes with CIs,
the effect sizes, the thresholds, the rationale, and — crucially — the number of episodes
per task needed to resolve the observed difference. A verdict of `inconclusive` with
"needs 240 episodes" is an honest answer; a verdict of `plain` with zero forgetting is a
finding worth publishing, not a failure of the method.

## 4. Using `plain` safely

If the model is deployed in `plain` mode:

* the certificate is not enforced, so nothing bounds forgetting;
* keep the certificate **recording** it (`gate.mode: analytic` with `enabled: false` is
  not supported; instead leave `gate.enabled: true` but set `adaptation.mode: plain`,
  which the worker logs as ungated) so an offline audit can still detect drift;
* the safety supervisor, watchdog and adapter bank are unaffected — they never depended
  on the certificate;
* re-run the probe after a checkpoint, camera, object-set or cell change. The probe is
  about *this* deployment, not about VLAs in general.

## 5. Shipped evidence

The quick semantic benchmark (`fable bench --quick`) currently returns
`no_evidence_gate_pays` because its 3-episode protocol cannot resolve any difference —
this is the correct behaviour of an underpowered protocol and is printed as such. The
deployment demo (`configs/deploy/mock.yaml`, 2 tasks) shows the opposite regime: the
gate's accept rate drops to 50% on task 1 and task 0 is preserved exactly, i.e. the
certificate is *binding*. Both observations are real; neither is a general claim.
