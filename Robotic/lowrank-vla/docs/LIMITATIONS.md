# Limitations and threats to validity

This is a theory-and-simulation study. The following are the places where the
conclusions could break, stated as plainly as possible.

## 1. The embodiment operator is linear *by construction*

In the simulator the action gap is exactly `J†(q)`, a state-dependent **linear**
map. Real cross-embodiment gaps include:

- contact, friction and compliance (the proposal's main risk);
- joint limits, velocity limits and non-holonomic bases;
- different end-effectors with different grasp affordances;
- latency and control-rate differences.

A low-rank linear projection is therefore being tested in the most favourable
possible setting. A positive result is *necessary but not sufficient* for a real
robot. A negative result (no low-rank region) would have been strong evidence
against the hypothesis; the reverse is weaker.

**What would strengthen it:** a contact-rich task (pushing, inserting), a
sim-to-real transfer on a real 6/7-DoF arm, or a learned nonlinear embodiment
operator from real trajectories.

## 2. The canonical action is hand-designed

The canonical action is a 6-D end-effector twist, chosen because it has a
physical meaning for every arm. A real VLA's "general action representation" is
learned and may not admit such a clean interpretation. If the pretrained action
space is entangled with the source embodiment, the projection `P` would have to
absorb more than the kinematic map and the low-rank structure could disappear.

This is arguably the most important open question: *is the action space of a
real VLA linearly re-parameterisable across embodiments?* Our experiment says
"yes for a kinematic map", not "yes for OpenVLA".

## 3. Tiny model, tiny data

The trunk has ~200k parameters and is trained on 700 episodes. Absolute success
rates are not comparable to a 7B VLA. What transfers is the *shape* of the
frontier and the rank-budget mechanism, not the numbers.

## 4. Success saturates because closed-loop feedback is forgiving

A half-gain analytic projection still converges to the goal (verified in
`docs/METHOD.md`). Consequently the success heat map can saturate even when the
action error varies substantially. The report therefore always shows the
held-out **action RMSE** next to success; the theory bounds the latter.

## 5. i.i.d. assumption is violated

Theorem 5 assumes i.i.d. samples. Consecutive steps of a demonstration are
strongly correlated (the expert's motion is smooth), so the effective sample
size is much smaller than the number of rows and the bound is optimistic. We use
it for *relative* comparisons across the grid, never as an absolute guarantee.

## 6. Head-only LoRA is the theory; block LoRA is an extension

The exact rank-budget statements concern the additive residual `BA φ`. LoRA
inside the trunk changes `φ` itself, which is outside the linear class. Block
LoRA is reported separately and should be read as a practical baseline, not as a
test of Theorem 1.

## 7. One seed per cell

The sweep uses one adaptation seed per cell (chosen deterministically from
`r_p, r_l`). With 48–100 evaluation episodes, the binomial standard error on a
success rate near 0.8 is ≈ 5 points. Differences smaller than that should not be
interpreted. Running `--set seed=<s>` for several seeds and averaging is the
obvious robustness check; it is not part of the default pipeline because it
multiplies the runtime.

## 8. The ideal map `M` is estimated, not known

`M` is a ridge regression from frozen features to expert actions. Misspecification
(if the true map is nonlinear in `φ`) shows up as residual variance not explained
by the theory. The report includes the fit residual so this is visible, but the
bounds are conditional on the linear model being adequate.

## 9. No real 8 GB GPU run

`configs/gpu8gb.yaml` is provided and dimensioned for an 8 GB card (batch 8,
gradient accumulation, block LoRA, 128×128 input), but the numbers in the README
were produced on an Apple M2 CPU/MPS. The configuration is a recipe, not a
validated measurement.

## 10. What is *not* claimed

- Not claimed: "LoRA can always be replaced by a projection."
- Not claimed: "rank `r_l` can be driven to zero at no cost."
- Not claimed: the measured minimal ranks transfer to other robots or VLAs.
- Claimed: within this controlled kinematic setting, the action gap decomposes
  into a low-rank projection-representable part and a state-dependent residual;
  the residual's rank sets a floor on the LoRA rank, and the floor is measurable
  from the frozen features before any adaptation.
