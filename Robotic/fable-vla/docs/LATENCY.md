# Latency: why the gate is not on the control path

This document contains the measurements behind the architecture decision in
[`ARCHITECTURE.md`](ARCHITECTURE.md) §1. Everything below was measured with
`fable latency-bench` on the development machine (Apple M-series, arm64, Python
3.13, torch 2.5 CPU); **no robot was involved and no VLA was loaded.** Numbers on your
edge device will differ — the point is the *shape* of the result, and the command to
reproduce it is one line.

```bash
python -m fable latency-bench --dim 4096 --rank 64 --n-tasks 5 --control-hz 20 --gate-ms 25
```

## 1. Gate cost at production geometry

`d = 4096` (3B-VLA action-head input), `m = 56` (chunk 8 × 7 DoF), sketch rank
`k = 64`, five registered tasks, `float64` certificate math, CPU.

| percentile | gate latency |
|---|---|
| p50 | **52.3 ms** |
| p95 | 56.0 ms |
| p99 | **57.8 ms** |
| max | 58.2 ms |

That is one `decide()` call at the first accepted ladder point. It is dominated by
`T` products of an `m × d` candidate against each task's `d × k` sketch:

```
cost ≈ T · m · k · d  =  5 · 56 · 64 · 4096  ≈  73 MFLOP  (+ svd of an m×d delta)
```

**Consequence.** At 10–50 Hz the servo period is 20–100 ms. A 52 ms decision inside a
50 Hz tick cannot be hidden, and even at 10 Hz it would consume the whole budget. This
is exactly the objection in the critique, and it is correct — *for a synchronous gate*.
So FABLE does not run one.

Mitigations that are implemented (all visible in `gate.py` / `budget.py`):

* the ladder stops at the first admissible point, so the worst case is rare;
* the `LatencyGovernor` shrinks the ladder, then the step scales, then the sketch rank,
  then defers the decision, with hysteresis (`max_gate_ms`);
* the decision runs in the adaptation worker, where a 50 ms latency costs nothing.

## 2. Synchronous vs deferred gating (the actual experiment)

Same control loop, same policy, same injected gate cost (25 ms per decision), 20 Hz
policy over a 100 Hz servo, 40 ticks:

| architecture | ticks | deadline misses | p99 tick |
|---|---|---|---|
| gate in the servo tick (`sync_gate: true`) | 40 | **39 / 40** | 38.0 ms |
| gate in the background worker (default) | 40 | **0 / 40** | 3.1 ms |

Verdict printed by the tool: *"deferred gating keeps the servo deadline; synchronous
gating misses it at this cost."* This is the empirical answer to "is the gate latency a
deployment bottleneck?": **only if you put it in the loop**, which the architecture
does not.

## 3. Control-loop cost without the gate

Measured with the fake-policy benchmark inside the runtime test suite (10,000 ticks,
fake clock, fake robot):

| quantity | value |
|---|---|
| compute throughput | ~19,900 `step_group()`/s (50 µs/tick mean) |
| p99 tick overhead | 98 µs (fake dependencies) |
| real clock, 500 Hz servo / 50 Hz policy | 502 ticks/s, 0 misses, p99 212 µs, wake-up lateness p99 245 µs |
| real `SafetySupervisor` added latency | ~180–500 µs p99 (measured on this machine) |

The Python loop is *soft* real-time; a compiled servo path is future work
(`docs/LIMITATIONS.md`). The safety-relevant point is that the watchdog and supervisor
degrade gracefully rather than blocking.

## 4. Memory per registered task

At `d = 4096`, `m = 56`, `k = 64`, measured with `Certificate.storage_report()`:

| object | bytes | note |
|---|---|---|
| sketch `U, λ` | 0.50 MiB | fp16 storage, exact trace scalar |
| `W_ref` + `G_t` | 3.67 MiB | float64, for exact certificate arithmetic |
| **total per task** | **4.0 MiB** | vs 128 MiB for an exact float64 covariance (**~32× smaller**) |
| five tasks | 20 MiB | plus one live drift monitor (~2 MiB) |

The two `m × d` matrices dominate. A float16 variant of `W_ref`/`G_t` would bring the
total to ≈2.4 MiB/task at a small, *reportable* widening of the bound; it is not the
default because the certificate is an equality and precision is cheap relative to the
frozen backbone. What matters for the memory objection is the scaling: the exact
covariance is `O(d²)` per task and unusable at `d = 4096`; the sketch is `O(kd)`.

## 5. What is *not* measured here

* No 3B VLA inference latency: `ToyVLAPolicy` forward is 0.5 ms on CPU, but that is
  plumbing, not the model. `policy_ms` in a real run is whatever your checkpoint costs
  (documented range 20–200 ms in `docs/OPENARM.md`).
* No CUDA numbers. The gate is vectorised numpy; a GPU implementation would cut the
  52 ms substantially, but claiming a number without measuring it is exactly the sin
  this repository is trying to avoid. `fable latency-bench` prints the device it used.
* No real-time kernel. `sched_setscheduler`/affinity (`runtime.nice`,
  `runtime.cpu_affinity`) are config fields, not applied by the loop (documented).
