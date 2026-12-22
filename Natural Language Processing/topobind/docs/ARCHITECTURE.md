# Architecture

TopoBind is a layered system. The invariant is simple: **the layer that decides
is exact, and the layer that is not exact is checked against it.**

```
                        ┌──────────────────────────────────────────────┐
  natural language ───▶ │  Semantic compiler (LLM)                     │
                        │  Qwen via Ollama / HF / OpenAI-compatible    │
                        │  or the deterministic RuleBackend (offline)  │
                        └───────────────┬──────────────────────────────┘
                                        │  statement DSL (JSON)
                                        ▼
                        ┌──────────────────────────────────────────────┐
                        │  Verifier                                    │
                        │  schema · references · definedness · repair  │
                        └───────────────┬──────────────────────────────┘
                                        │  Program (IR)
                                        ▼
   ┌────────────────────────────────────────────────────────────────────┐
   │  Braided Gauge Register VM  (exact, integer arithmetic)            │
   │                                                                    │
   │  Program ──▶ Executor ──▶ answer + Certificate                     │
   │                 │                                                  │
   │                 ├─ GaugeRegister: word of finite-group charges      │
   │                 ├─ BraidAction: (a,b) -> (b, b^-1 a b)              │
   │                 └─ Ledger: exact closed-system accounting          │
   └───────────────────────────────┬────────────────────────────────────┘
                                   │
        ┌──────────────────────────┼──────────────────────────┐
        ▼                          ▼                          ▼
  Python API                 HTTP API (/v1/...)          CLI (topobind)
```

Everything above the VM boundary is *semantic* and may be wrong. Everything below
it is *algebraic* and is verified. The certificate is the contract between them.

---

## 1. Package map

| Package | Responsibility | Key types |
|---|---|---|
| `topobind.groups` | exact finite-group algebra | `FiniteGroup`, `CharacterTable`, `QuantumDouble`, `BraidAction` |
| `topobind.vm` | instruction set, interpreter, proofs | `Program`, `Op`, `GaugeRegister`, `execute`, `Certificate` |
| `topobind.tasks` | benchmark task families and noise | `BindingInstance`, `ProtectedInstance`, `NoiseConfig` |
| `topobind.llm` | NL → statement DSL with repair | `LLMBackend`, `SemanticCompiler`, `Verifier` |
| `topobind.models` | trained neural baselines | `TransformerLM`, `LSTMLM`, `train_model` |
| `topobind.bench` | measurement harness | `BenchConfig`, `BenchReport`, `run_benchmark` |
| `topobind.server` | HTTP API | `create_app` |
| `topobind.cli` | command line | `topobind` console script |

Dependency direction is strictly downward: `vm` imports `groups`; `tasks` imports
`groups`; `llm` imports `vm` and `tasks`; `bench` imports everything except
`server`; `server` imports `llm`. `models` imports nothing from TopoBind except
`errors`, so it can be replaced or removed without touching the engine.

---

## 2. The instruction set

A `Program` is a header plus a tuple of `Op`s.

```python
Program(
    group_name="S3",
    n_sites=8,
    ops=(Op(OpKind.SET, (0, 3)), Op(OpKind.ALIAS, (1, 0)), Op(OpKind.BRAID, (0,))),
    answer_site=1,
    initial_charges=(),
    metadata={"task": "binding", "seed": 0},
)
```

| Opcode | Args | Meaning | Conserves total charge |
|---|---|---|---|
| `set` | site, element index | materialise a binding at a site | no (ledgered) |
| `alias` | dst, src | semantic copy `dst <- src` | no (ledgered) |
| `reset` | site | set site to identity | no (ledgered) |
| `braid` | i | physical braid $\sigma_i$ | **exactly** |
| `braid_inv` | i | inverse braid | **exactly** |
| `move` | dst, src | adjacent-braid transport word | **exactly** |

Group elements are stored as **indices** into `FiniteGroup.elements`, so an IR is
pure integers: portable, diffable, hashable, and safe to parse from an untrusted
source. `Program.canonical()` expands `move`/`reset` into primitives so two
equivalent programs hash identically.

### Validation layers

1. `Program.validate(group)` — arity, index ranges, `n_sites`, `answer_site`,
   initial charges, group-name match.
2. `Program.require_valid(group)` — raises `ProgramError` on the first problem.
3. `analyze_definedness(program, group)` — dry run tracking which sites hold a
   value; flags `alias` reads of unbound sites (the classic LLM omission).
4. `execute(program)` — returns `ExecutionResult` with `ok=False` and a typed
   error instead of raising for invalid programs.

---

## 3. Execution and the certificate

```
execute(program, collect_ledger=True, verify_reversible=True)
   │
   ├─ initialise register  (word = initial charges or identity^n, reservoir = e)
   ├─ for each op: apply, snapshot total charge, record ledger row
   ├─ answer = word[answer_site]
   ├─ certificate = {initial_total, final_total, program digest, violations, ledger}
   ├─ seal digest (sha256 of the canonical body)
   └─ if verify_reversible:
          derive concrete inverse ops by replay
          replay inverse from final state
          require exact return to initial state
```

Properties:

* **Streaming.** `collect_trace`/`collect_ledger` are opt-in, so a million-step
  program runs in `O(n)` memory.
* **Tamper-evident.** The digest covers the program digest and both total charges;
  `Certificate.verify(program)` recomputes everything.
* **Failing closed.** Any conservation violation on a physical operation sets
  `valid=False`; the HTTP API returns it as a 200 with `valid: false` plus
  problems, never as a silent success.

---

## 4. Semantic compiler pipeline

```
compile(text)
  │
  ├─ prompt = SYSTEM_PROMPT + universe(variables, values, group) + text + 2 shots
  ├─ raw = backend.generate(prompt, temperature=...)
  ├─ payload = verifier.parse_statement_json(raw)          # tolerant JSON extraction
  ├─ instance = verifier.to_instance(payload, universe)     # schema + reference checks
  ├─ program = compile_binding(instance)                    # deterministic
  ├─ problems = program.validate + analyze_definedness
  ├─ result = execute(program); certificate.verify(program)
  ├─ if not valid and attempts <= max_repairs:
  │      prompt = build_repair_messages(..., error=problems)
  │      goto generate
  └─ if n_samples > 1:
         answer, agreement = majority_answer(all sampled answers)
```

Backends:

| Backend | Transport | Use |
|---|---|---|
| `OllamaBackend` | local HTTP `/api/chat` | laptop / edge deployment with Qwen |
| `HFBackend` | `transformers` | GPU workstation, Qwen2.5/Qwen3 instruct checkpoints |
| `OpenAICompatBackend` | HTTP `/v1/chat/completions` | vLLM, DashScope, any compatible gateway |
| `RuleBackend` | in-process parser | offline default, CI, deterministic tests |
| `MockBackend` | canned queue | unit tests |

`default_backend()` auto-detects: if Ollama answers `/api/tags` it is used,
otherwise the pipeline falls back to `RuleBackend` so that the system is always
operational. The fallback is explicit in `/health` (`"backend": "rule"`), never
silent.

---

## 5. Deployment topology

Single process, no queue, no external database:

```
┌────────────┐    HTTP    ┌─────────────────────┐   local HTTP   ┌────────────┐
│ client /   │ ─────────▶ │ topobind (uvicorn)  │ ─────────────▶ │  Ollama    │
│ notebook   │            │ FastAPI + engine    │                │  + Qwen    │
└────────────┘            │ no model in-process │                └────────────┘
                          └─────────────────────┘
```

* The engine is CPU-only and has no state between requests.
* The model lives outside the process when using Ollama; with `HFBackend` it lives
  in the process (single worker recommended).
* `docker-compose.yml` provides a `qwen` profile that starts Ollama next to
  TopoBind.

Footprint: the wheel is a few hundred KB (numpy only). Engine memory is
`O(n_sites)`; a million-instruction program needs a few hundred MB transiently for
the Python instruction objects, but the executor itself is constant-memory.

---

## 6. Extension points

* **New group.** Add a constructor in `groups/families.py` and register the name
  in `_registered`. Character tables and the quantum double are computed
  automatically; no other layer changes.
* **New task.** Implement a dataclass with `task`, `to_json`, `render_tokens`, and
  a reference solver; add a `compile_<task>` function; register in
  `vm/compiler.compile_instance`. The benchmark runner is task-agnostic.
* **New opcode.** Add to `OpKind`, `Op.arity`, `Program.validate`,
  `executor.apply_op`, and `executor.invert_ops` (must be invertible for the
  reversibility proof). Add a conservation note if it is physical.
* **New backend.** Implement the three-method `LLMBackend` protocol and add it to
  `default_backend()`.
* **New metric/plot.** `bench/metrics.py` and `bench/plots.py` are independent of
  the runner.

---

## 7. Design decisions and trade-offs

| Decision | Rationale | Cost |
|---|---|---|
| Charge word, not a Hilbert space | exactness and CPU scale; no complex arithmetic | no interference/phases beyond conjugation |
| Fixed-length sites with a reservoir | simple IR, constant memory, easy certificates | `SET` needs an `O(n)` suffix product |
| LLM emits statements, not opcodes | fewer failure modes; the deterministic compiler is auditable | the DSL is task-specific |
| Certificate proves execution, not semantics | avoids the "LLM said so" failure mode honestly | semantic errors need grounding/self-consistency |
| Neural baselines in the same repo | the comparison is measured, not asserted | training cost in CI (kept to a small overfit test) |
| No `torch` in the core | deployable on a bare Python + numpy | baselines are an optional extra |
