# 10 · API and CLI reference

## 1. CLI

```
pdl-openarm scene      --dump PATH --preview PATH [--camera NAME] [--config YAML]
pdl-openarm sim-check  --out PATH [--force-points 4 8 16 31 45]
pdl-openarm collect    --out DIR [--n-templates N] [--render-size N] [--camera NAME] [--seed N]
pdl-openarm train      --variant {task_only,pdl_full,pdl_posthoc,oracle,force_inject}
                       --data DIR --out DIR [--tag NAME] [--init-from CKPT]
                       [--epochs N] [--batch-size N] [--beta B] [--lam L] [--gamma G]
                       [--n-dimensions M] [--n-frames K] [--latent-dim D] [--width W]
                       [--init-kind {random,pca,probe}] [--loss-kind {exact,rank}]
                       [--device auto|cpu|mps|cuda]
pdl-openarm eval       [--checkpoints CKPT...] [--runs DIR] --data DIR --out DIR
pdl-openarm synthetic  --out PATH [--sigma S] [--sweep] [--steps N]
pdl-openarm report     --results DIR --out MD [--figures DIR]
pdl-openarm demo       [--mode {auto,train,trained}] [--variant V] [--checkpoint CKPT]
                       [--episodes N] [--speed X] [--headless] [--record PATH.gif]
                       [--epochs N] [--max-steps-per-epoch N] [--setpoints N...]
                       [--camera NAME] [--display-camera NAME] [--out PATH.json]
```

`demo` runs the live MuJoCo demo (see [docs/DEMO.md](DEMO.md)).  `./demo.sh` is
the same command with the virtualenv handled for you.

## 2. Main classes

### `pdl_openarm.sim.env.GraspEnv`

| Method | Description |
|---|---|
| `__init__(cfg: EnvConfig, scene=None, render=True, camera=None)` | Build the model and low-level controller |
| `reset(object_offset=(dx,dy), yaw=0, variation=None, radius=None)` | Reset to home, place the block (`radius` = half-width), apply scene variation |
| `run_episode(force_sp, record_frames=True, camera=None, template=0) -> Episode` | Run one grasp episode (grip-force setpoint) |
| `grip_force()`, `spring_force()`, `pad_compression()`, `compression()`, `grip_angle()`, `grip_opening()`, `object_z()` | Sensing |
| `render(camera=None) -> uint8[H,W,3]` | Rendering |
| `step_callback` | Debug hook `fn(env, phase)` |

### `pdl_openarm.sim.kinematics.ArmKinematics`

`joint_positions()`, `pose()`, `jacobian()`, `jacobian_at(q)`, `forward(q)`,
`ik(q0, p, R, iters, damping, max_step)`, `ik_global(p, R)`, `ik_error(...)`,
`press_axis()`, `set_command(q)`.

### `pdl_openarm.pdl.directions.DimensionalDecomposition`

`u (m,D)`, `project(z, i)`, `projections(z)`, `unit_vector(i)`,
`reorthonormalize()`, `initialize_from_differences(deltas)`,
`initialize_from_probe(weights)`, `numpy_directions()`.

### `pdl_openarm.pdl.loss`

`del_loss(delta_z, u, log_alpha, lam, kind, margin)`,
`orthonormality_loss(u)`, `pdl_objective(task, del, reg, beta, gamma)`,
`squared_hinge(x, target, margin)`.

### `pdl_openarm.pdl.train`

`train_variant(cfg, root, variant, ...)` also accepts `on_epoch(entry, live)`
and `max_steps_per_epoch` (the demo uses both): `live` carries CPU clones of
`encoder`/`head` plus the raw `directions` tensor, so a consumer in another
thread can rebuild the model without touching autograd state.


`train_variant(cfg, root, variant, out_dir, device, init_from, tag) -> dict`,
`load_checkpoint(path, device) -> (encoder, head, u, ckpt)`,
`template_split(n, n_train, n_val)`.

### `pdl_openarm.demo`

`ForceEstimator(model_cfg, device)` wraps an encoder + onset head + calibrated
probe; `apply(ModelState)` swaps weights between inferences and
`predict(images)` takes `(n_frames, H, W, 3)` uint8 and returns a `Prediction`
(`onset_prob`, `force_n`, `projection`).  `fit_calibration(...)` fits the scalar
ridge `ln F ~ u^T z` on a fixed frame set.  `state_from_checkpoint(path, device,
calib_root, calib_templates)` builds a `ModelState` from a saved run.
`DemoSession` drives `GraspEnv` with a step callback (inference cadence,
display cadence, wall-clock pacing, live scoring); `LiveTrainer` runs
`train_variant` in a daemon thread and publishes `ModelState`s through the new
`on_epoch` hook; `HudCanvas` renders the composited frame, `LiveWindow` shows
it, `Recorder` writes a gif.

### `pdl_openarm.eval`

`dimensional_probing_benchmark(z, s, groups, u, ...)`,
`zero_shot_extrapolation(z, s, groups, u, in_range_max)`,
`piecewise_fit(x, y)`, `RidgeProbe`, `fit_probe`, `permutation_pvalue`,
`bootstrap_ci`, `context_calibrated_probe(...)`,
`evaluate_checkpoint(ckpt, root, cfg)`, `evaluate_many(...)`.

### `pdl_openarm.data`

`EpisodeStore.open(root)`, `build_pairs(template, frame_kind)`,
`rank_pairs(...)`, `build_null_pairs(template_a, template_b)`, `PairDataset`
(`null_pair_fraction`), `ProbeDataset`, `FrameDataset`,
`collect_dataset(cfg, env_cfg, out_dir)`.

## 3. Configuration (`RunConfig`)

| Section | Key fields |
|---|---|
| `env` | `render_size`, `control_dt`, `record_hz`, phase durations, `grasp_offset`, `lift_height`, `grip_servo_gain`, `grip_servo_max_rate`, `free_close_rate`, `preclose_rate`, `preclose_margin`, `stiffness_scale`, `damping_ratio`; nested `scene` = `gripper` / `silicone` / `object` / `cameras` |
| `data` | `force_setpoints`, `n_templates`, frame counts (`n_approach_frames`, `n_close_frames`, `n_hold_frames`), `object_xy_jitter`, `object_width_jitter`, `camera_jitter_*`, `light_jitter`, `seed` |
| `pdl` | `n_dimensions`, `beta`, `lam`, `gamma`, `loss_kind`, `init_kind`, `beta_null`, `null_pair_fraction`, `reorthonormalize_every` |
| `model` | `latent_dim`, `n_frames`, `width`, `force_input` |
| `train` | `epochs`, `batch_size`, `lr_encoder`, `lr_direction`, `seed`, `out_dir` |
| `eval` | `ridge_alphas`, `n_permutations`, `n_bootstrap`, `in_range_max`, `n_train_templates`, `n_val_templates` |

## 4. Artifacts

| Path | Contents |
|---|---|
| `artifacts/scene/scene.xml`, `preview.png` | Composed scene and preview |
| `artifacts/sim/sim_check.json` | Force-tracking validation |
| `artifacts/data/tier1/` | Dataset (manifest + templates) |
| `artifacts/runs/<tag>/` | `checkpoint.pt`, `metrics.json`, `train_log.jsonl`, `config.json` |
| `artifacts/results/results.json` | Evaluation results for all variants |
| `artifacts/figures/*.png` | Report figures |
| `docs/RESULTS.md` | Auto-generated results report |
