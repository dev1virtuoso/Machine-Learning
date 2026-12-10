# Limitations

Ordered by how much they should worry you. Each item says what is missing, why it
matters, and what would close it. This file is the authoritative list; if a document
elsewhere reads as a stronger claim than this list allows, this list wins.

## 1. No real VLA, no real arm (highest)

No OpenVLA-7B, π0-3B or SmolVLA checkpoint was run. No OpenArm was commanded. The
`hf`, `openvla` and `lerobot` policy adapters are exercised against injected backbones
and fake policies; the OpenArm backend is exercised against an in-memory ROS 2 double
and the transcribed kinematics.

*Why it matters:* the two numbers the design most needs — the certificate's error under
real feature drift, and the gate's latency on the deployment GPU — are exactly the ones
that were not measured.

*What closes it:* `fable robot-check --execute` (acceptance), then
`fable audit --run-dir` on a real run with a real checkpoint. The commands and expected
artifacts exist; the run does not.

## 2. The closed-loop deployment demo uses a proxy policy

`fable deploy --config configs/deploy/mock.yaml` runs a 0.5 M-parameter MiniVLA on the
NumPy tabletop twin. The run demonstrates wiring (certificate → gate → worker →
adapter swap → supervisor → telemetry → audit); it does **not** demonstrate manipulation
competence. In the shipped 2-task demo the proxy learns task 0 (1.00), then the
certificate blocks about half of task 1's updates and task 1's audit is WARN. That is an
honest picture of a tight budget, not a result about VLA quality.

## 3. Conformal coverage is long-run, not per-update

ACI gives long-run coverage `→ 1 − α` under approximately exchangeable residuals. Under
adversarial or abrupt drift the guarantee degrades to "the quantile chases the error
with a lag". The certificate's answer to that is the drift monitor and invalidation, not
a stronger theorem. `α`, the window, the staleness budget and `max_violations` are
config, and a user can set them to values that make the certificate meaningless; the
audit makes that visible but cannot prevent it.

## 4. The theory is exact for one linear layer

The identity holds for the action head's final linear map with frozen input features.
Multi-layer adaptation (`adapter_scope: head`) is rejected by the deployment rather than
approximated: two adapted layers would need two independent certificates with their own
feature statistics, and the code says so explicitly (`_primary_layer` raises).

The identity is also a *regression* statement. It bounds `L_t`, not success. Every run
reports both, and `REPORT.md` keeps them separate — but a reader who skims `ACC` and
`forgetting` will not see the certificate at all.

## 5. Soft real-time only

The control loop is Python. It measures deadline misses, degrades to hold, and stops on
a watchdog, but a scheduler hiccup can delay a servo command. `runtime.nice` and
`runtime.cpu_affinity` are config fields that the loop does not apply. A hard real-time
servo path (compiled, no allocations) is roadmap item 4. Do not describe this system as
real-time-safe; describe it as fail-closed and instrumented.

## 6. Sketch gap

The `k=64` spectral sketch is not exact. The discarded covariance mass is charged with a
valid upper bound (exact trace retained), so admissions stay sound, but the bound is
looser than the exact identity. The gap is reported per task (`Certificate.storage_report`,
`gap` in each decision) — it is visible, not hidden, and `sketch_rank` trades memory for
tightness.

## 7. Drift monitoring is a monitor

Mean shift, projected covariance shift, principal angles and CUSUM detect *some* kinds of
input drift. They do not detect label drift (the demonstrator's intent changing), which
is unobservable without new labels, and they can miss drift that lives outside the random
projection. The conformal layer compensates empirically; the invalidation rule is a
safety net, not a detector with a guarantee.

## 8. Evaluation protocol and power

The quick benchmark protocol (3 episodes/task) has a ±0.80 half-width at p=0.5. It is a
pipeline check, and its report says so. Any comparative claim needs tens to hundreds of
episodes per task (`fable/bench/protocol.py` computes the requirement); the repository
currently ships no claim that requires more than the quick protocol, and the semantic
benchmark's *design* is what is being contributed, not a measured ranking.

## 9. External baselines are contracts, not runs

CLARE-, DMPEL- and SkillsCrafter-style systems are represented by manifests with
`status: external-not-run` and an interface (`fable/bench/external.py`). No numbers are
imported or invented. A real comparison requires running them on a common benchmark.

## 10. Hardware-specific unknowns in the OpenArm path

* `eef_frame: arm_end_link` vs the last URDF child `link7`: a zero fixed transform is
  assumed, with a load warning. Verify against TF.
* The shipped workspace AABB does not contain the nominal FK pose (`FK(nominal).z ≈
  −0.278 m` vs `workspace.min[2] = −0.05 m`), so the supervisor enforces the AABB on
  Cartesian commands only; joint commands are governed by joint limits/steps/velocity.
  Reconcile the envelope with the real cell before deployment.
* Gripper open/closed direction is a config convention, not measured.
* Cameras: no compressed/depth streams, no calibration, no timestamp alignment; the
  backend uses FK rather than TF.
* `JointTrajectory` commands carry a single point with 10 ms `time_from_start`, assuming a
  streaming position controller.

## 11. Retention and privacy of adaptation data

The worker keeps `(h, y)` pairs — action-head features and action targets, not images —
in a ring buffer with a TTL (default 900 s) and capacity bound. Features are far less
sensitive than video but are not anonymous; the certificate itself stores per-task
`W_ref`, `G_t` and a covariance sketch, which are derived from demonstrations. If your
deployment is subject to data-protection rules, treat the certificate file and the
buffer as personal data processors and set `buffer_ttl_s` accordingly.

## 12. Unused/untested corners

`runtime.spin_thread`, `safety.allow_gripper_while_moving`,
`certificate.rollback_on_violation` (the *flag* is read, the automatic rollback to the
last-known-good adapter is manual via the adapter bank), `telemetry.prometheus` (tested
by rendering, not served in CI), `policy.attn_implementation`. These are declared and
documented but not exercised end to end; they are listed here rather than silently
counted as done.
