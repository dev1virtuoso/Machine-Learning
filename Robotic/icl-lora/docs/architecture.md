# Architecture

The system is deliberately small: a frozen feature extractor, a frozen linear
action head, and an analytic translation layer. Everything that is expensive
(pretraining, vision) happens offline; everything that runs per instruction is
a handful of matrix operations.

## 1. Data flow

```mermaid
flowchart LR
    I[instruction] --> R[instruction router]
    D[few demos] --> E[frozen vision encoder]
    O[current observation] --> E
    E --> F[features h]
    R --> B[demo buffer / adapter slot]
    D --> B
    B --> S[sufficient statistics<br/>G = R^T H, S = H^T H + λI]
    F --> P[policy head W0]
    S --> T[ICL -> LoRA translator<br/>RRR projection]
    T --> L[LoRA factors A, B]
    L --> M[merge: W_eff = W0 + BA]
    M --> A[action]
    P --> A
```

The translator itself never sees pixels, language, or the robot. It sees only
`(H, A, W0)` and returns `(A_lora, B_lora)`. That is the interface that makes
the primitive portable.

## 2. Sequence of one adaptation

```mermaid
sequenceDiagram
    participant U as User
    participant R as Router
    participant V as Frozen encoder
    participant T as Translator
    participant H as Action head
    participant Robot
    U->>R: instruction + K demos
    R->>R: select demo buffer / adapter slot
    R->>V: encode demo observations
    V-->>T: H (N x d)
    R->>T: A (N x p)
    T->>T: G = R^T H, S = H^T H + λI
    T->>T: M = G S^{-1/2}, SVD_r(M)
    T-->>H: A_lora, B_lora (rank r)
    H->>H: W_eff = W0 + B A
    loop control rate
        Robot->>V: observation
        V-->>H: h
        H-->>Robot: a = W_eff h
    end
```

## 3. Modules

| module | responsibility |
|---|---|
| `linear_attention.py` | linear attention, sufficient statistics, ridge/one-step readers, small ICL transformer |
| `icl_pretrain.py` | offline meta-training and evaluation of the ICL backbone |
| `lora.py` | LoRA factors, SVD factorisation, merge/unmerge, adapter bank |
| `translation.py` | the analytic ICL -> LoRA solver (RRR, spectral, one-step, full) |
| `vision.py` | 2-link renderer + frozen CNN coordinate encoder |
| `arm_sim.py` | planar arm kinematics, tasks, oracle demos, batched rollouts, path ADE |
| `sandbox.py` | base-head fitting, task evaluation, rank-identification problem |
| `baselines.py` | zero-shot, long-context ICL, gradient-descent LoRA |
| `benchmark.py` | end-to-end experiment runner and result serialisation |
| `plotting.py` | headless figures for the README |
| `cli.py` | `verify`, `pretrain`, `demo`, `benchmark`, `profile` |

## 4. The translation API

```python
from icl_lora import LinearActionHead, ICLToLoRATranslator

head = LinearActionHead(d_in=3, d_out=2, weight=w0)
translator = ICLToLoRATranslator(head, rank=2, ridge=1e-6, method="rrr")

result = translator.adapt(H, A)          # no backward pass
print(result.diagnostics)                # MSE, rank, latency, bytes
action = translator.predict(h_query, result)
```

`H` is `(N, d_in)`, `A` is `(N, d_out)`. The head's weight is the prior. The
translator is stateless; you can keep one per head and call `adapt` for every
new instruction.

### Projection modes

| mode | what it computes | when to use |
|---|---|---|
| `rrr` | reduced-rank regression, `M = G S^{-1/2}` then SVD | default; statistically correct projection |
| `spectral` | SVD of the full ridge solution | ablation; ignores the demo metric |
| `full` | unconstrained ridge | upper bound, no LoRA rank limit |
| `one_step` | `eta G`, rank-truncated | the raw ICL primitive |
| `preconditioned` | `eta G S^{-1}`, rank-truncated | preconditioned one-step |
| `none` | zero delta | zero-shot baseline |

### Diagnostics

Every adaptation returns:

- `train_mse_before` / `train_mse_after`;
- `delta_fro`, `delta_stable_rank`, `captured_energy`;
- `condition_number` of `S`;
- `factorization_error` (`||B A - Delta_r||_F`);
- `solve_ms`, `project_ms`, `factorize_ms`, `total_ms`;
- `adapter_bytes`.

The CLI prints the same fields in a human-readable block.

## 5. Extending to a real VLA

The reference implementation keeps the head linear so the mathematics is
auditable. A real VLA integration would:

1. **Replace the encoder.** Use the frozen vision-language backbone and take
   the last hidden state before the action head.
2. **Keep the last layer linear.** Most action heads end in a linear projection
   (or a small MLP); apply the translator to that projection.
3. **Replace the router.** Use the instruction embedding to retrieve the demo
   buffer or to select an adapter slot. The translator only needs the demo
   features and actions, not the language tokens.
4. **Merge once per instruction.** `W_eff = W0 + B A` can be copied into a
   preallocated buffer; the adapter bank's `activate` is an `O(p d)` add.
5. **Measure the same metrics.** Held-out action MSE, adaptation latency,
   resident bytes, and closed-loop tracking error. The `BenchmarkConfig` and
   `Sandbox` are intentionally small so these can be swapped for a real robot
   without changing the translation layer.

## 6. Design decisions

- **Bias-free head + constant feature.** Keeps the algebra exact and makes the
  LoRA update a pure matrix problem.
- **float64 solve, float32 inference.** The linear algebra is tiny and
  numerically sensitive; the factors are cast back to the head dtype.
- **Balanced factorisation.** `A = sqrt(Sigma) V^T`, `B = U sqrt(Sigma)` avoids
  the scale asymmetry of random init and makes `B A` reproduce `Delta_r` to
  machine precision.
- **No mutation by default.** `translator.predict` uses `W0 + delta` without
  touching the head. `LoRABank` is the only mutating path and it unmerges
  exactly.
- **State and vision modes.** State mode isolates the adaptation primitive;
  vision mode exercises the frozen encoder. Both use the same translator.
