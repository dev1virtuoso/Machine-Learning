# Limitations and threats to validity

This repository now evaluates a cross-embodiment VLA adaptation method on the
**OpenArm v2 MuJoCo digital twin**, not on a real robot. That changes the nature
of the claim relative to an abstract-kinematics study, and it does not remove
the sim-to-real gap. This document states the boundaries as plainly as possible.

## 1. Scope of the claims: digital twin, not hardware

**Positive claim that the evidence supports:** on the official OpenArm v2 MJCF
(real joint limits, inertias, collision meshes, actuator force limits and the
official OpenArm Cell camera/lighting), the bottleneck diagnostic `rho`, the
analystic projection baseline, the rank frontier and the vision-only path can be
measured end-to-end, closed-loop, with the same code that is exported for
deployment.

**Claim that the evidence does NOT support:** success on a physical OpenArm.
No hardware was available. The numbers in `results/REPORT.md` are sim/twin
numbers. `deploy-selftest` proves the deployment software runs; it does not
prove sim-to-real transfer.

The distinction matters for interpreting the result: the project has moved from
"abstract kinematics" to "the real arm's description data", but not to "the
real arm". A reader should treat the twin results as *necessary but not
sufficient* evidence for hardware.

## 2. The sim-to-real gap is still present

The OpenArm MJCF is a high-fidelity description, but a MuJoCo rollout is not a
hardware rollout. Known gaps that are **not** modelled here:

| Gap | Why it matters | Status |
|---|---|---|
| Actuator latency and CAN round-trip | the real MIT loop runs over CAN-FD; commands arrive late and jitter | not modelled |
| Motor compliance / friction / backlash | Damiao motors are not ideal PD joints | not modelled |
| Camera exposure, motion blur, colour response | the policy was trained on renders | not modelled |
| Calibration error | camera extrinsics, joint offsets, gripper geometry | not modelled |
| Contact and grasp physics | the task stops at a pre-grasp hover; no real grasp is attempted | out of scope |
| Link-vs-link self collision | the digital twin disables arm self-collision for tractability (table/object collisions stay on) | documented simplification |
| Thermal derating | motors heat up and derate | temperature check only |

The deployment runner is designed to make these gaps *visible* (inference
latency, tracking error, saturation, temperature) rather than to claim they are
absent.

## 3. Only one real embodiment, one arm

The cross-embodiment direction is **analytic 6-DoF `S6` → OpenArm v2 7-DoF
right arm**. There is no second real arm, no left-arm experiment in the main
results, and no bimanual result. The bimanual MJCF is supported by the loader but
the second arm is held at its home keyframe. Claims about "cross-embodiment"
should be read as "one analytic source → one real-description target".

## 4. The embodiment operator is still linear by construction

The action gap is `J†(q)` (or the MuJoCo site Jacobian inverse). Real gaps also
contain contact, compliance, velocity limits and grasp affordances. The
low-rank linear projection is therefore tested in a favourable setting. A
negative result is strong; a positive result is weaker evidence for real robots.

## 5. The canonical action is hand-designed

The canonical action is a 6-D end-effector twist. A real VLA's action space is
learned and may not admit such a clean interpretation. The experiment says "a
6-D twist is/is not enough for this embodiment", not "a 7B VLA's latent action
space is linearly reparameterisable".

## 6. Model capacity and data scale

The trunk has roughly 186k parameters and is trained on 300 source episodes. The
absolute success rates are not comparable to a 7B VLA, and the vision experiment
in particular is capacity-limited. What is claimed is the *shape* of the
response to `rho` and the mechanism, not state-of-the-art performance.

## 7. Vision path: environment or method?

The vision-only path does **not** converge at this model scale: the vision-only
source policy reaches 4.2 % on its own task, and the adapted twin policy 3.1 %
(head LoRA) / 4.2 % (full-trunk ablation). The failure must be attributed before
drawing a conclusion. Three causes are separated by the protocol:

1. **Visual domain gap** — the source images are NumPy renders, the target is
   the Cell camera. This is tested with the `--scope full` ablation, which
   unfreezes the visual trunk. If full fine-tuning works while head-only LoRA
   does not, the failure is visual-domain adaptation, not the rank budget.
2. **Perception under occlusion** — the ceiling camera looks down at the arm, so
   the gripper can occlude the target near contact. This is documented and
   visible in the failure logs; it is a task/camera choice, not a property of the
   projection.
3. **Action interface** — if the pose-conditioned path (where the target is
   given) also fails at the same ranks, the bottleneck is the action interface,
   which is the object of the theory.

The report shows pose and vision paths side by side for this reason; the
measured outcome is perceptual/capacity-limited, so the shipped deployment
bundle uses the pose-conditioned policy with a calibrated colour perception
front-end instead.

## 8. Position actuators in training vs MIT mode on hardware

Training and twin evaluation use the official `<position>` actuators. The real
arm uses MIT-mode position control over CAN. `openarm.control_mode=effort`
provides a torque-controlled twin check, but it is not the default and is not a
hardware validation.

## 9. Task simplicity: reach, not grasp

The task is reach-to-pre-grasp (success = 2 cm from a point 5 cm above the
object, gripper command closed). It does not test contact-rich manipulation,
pushing, insertion or grasping. The 5 cm hover is deliberate: at 2.5 cm the
fingers collided with the object and the task degenerated into pushing. The
deployment path can run the same reach task; it is not a grasping demonstration.

## 10. Estimated ideal map `M`

`M` is a ridge regression from frozen features to expert actions. If the true
map is nonlinear in `phi`, the residual shows up as unexplained variance; the
report includes the held-out `R^2` (`theory.json: fit_r2`) so the reader can see
how adequate the linear model is. The bounds are conditional on that model.

## 11. Head LoRA is the theory; block LoRA and full fine-tuning are extensions

The exact rank-budget statements concern the additive head residual `BA phi`.
Block LoRA and full-trunk fine-tuning change `phi` itself and are outside the
linear class; they are reported separately and are not evidence for or against
Theorems 1–4.

## 12. Seeds and sample size

The default frontier uses one adaptation seed per cell; the standard error on a
50-episode success rate near 0.5 is about 7 points. `sweep.seeds` accepts a list
for averaging; the default keeps the runtime manageable. Differences smaller than
the standard error are not interpreted.

## 13. Render backend

Native MuJoCo rendering is used when an OpenGL context is available; otherwise a
NumPy projector fallback renders the same geometry with the same camera
matrices. Run metadata records `render_backend` (`native` or `numpy`). Results
from the two backends must not be silently mixed; the fallback exists so CI and
headless servers can run the pipeline, not to claim photorealistic parity.

## 14. What is *not* claimed

- Not claimed: sim-to-real transfer to a physical OpenArm.
- Not claimed: "LoRA can always be replaced by a projection".
- Not claimed: "rank `r_l` can be driven to zero at no cost".
- Not claimed: the measured minimal ranks transfer to other robots or VLAs.
- Not claimed: the vision path is deployable as-is; it requires camera
  calibration to the Cell viewpoint and a vision-only checkpoint.
- Claimed: within the OpenArm digital twin, the action gap decomposes into a
  projection-representable part and a state-dependent residual; `rho` measures
  the residual before adaptation, predicts the LoRA floor, and is computable
  from frozen features.
- Claimed: a complete, tested deployment path exists from checkpoint to
  TorchScript bundle to the official CAN driver, with a safety layer, and it
  runs end-to-end without hardware (`deploy-selftest`).
