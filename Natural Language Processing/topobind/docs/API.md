# API Reference

Three interfaces: the Python library, the HTTP service, and the CLI. All examples
assume the package is installed (`pip install -e .`).

---

## 1. Python API

### 1.1 Finite groups

```python
from topobind.groups import S3, A4, Q8, get_group

g = get_group("S3")          # "S4", "A4", "A5", "Q8", "Z6", "D4", "S3xS3"
len(g)                       # 6
g.is_abelian()               # False
g.verify()                   # True  (associativity audit)
g.mul(a, b); g.inv(a); g.power(a, 5)
g.conjugate(h, a)            # h a h^-1
g.conjugacy_classes()        # tuple of frozensets
g.centralizer(a)             # frozenset
g.subgroup([a, b])           # FiniteGroup
```

Character theory and the quantum double:

```python
from topobind.groups import CharacterTable, QuantumDouble, BraidAction

table = CharacterTable.compute(S3)
table.dims                   # (1, 1, 2)
table.verify()               # orthogonality + sum of squares

qd = QuantumDouble(S3)
len(qd.anyons)               # 8
qd.quantum_dimension         # 6.0  (sqrt(36))
qd.verify()                  # sum d^2 == |G|^2, S-matrix unitary
qd.s_matrix()                # numpy complex array
qd.vacuum.label

action = BraidAction(S3, n=5)
action.satisfies_braid_relations()
state = action.random_state()
action.apply(state, 0)
```

### 1.2 Programs and execution

```python
from topobind.groups import get_group
from topobind.vm import Op, OpKind, program_from_ops, execute, read_binding_answer

g = get_group("S3")
program = program_from_ops(
    g,
    [Op(OpKind.SET, (0, 1)),       # site 0 <- element #1
     Op(OpKind.ALIAS, (1, 0)),     # site 1 <- site 0
     Op(OpKind.BRAID, (0,)),       # physical braid sigma_0
     Op(OpKind.MOVE, (1, 2))],
    n_sites=4,
    answer_site=1,
)
result = execute(program, collect_ledger=True, verify_reversible=True)
result.answer                    # element tuple
result.ok                        # True
result.certificate.verify(program)
result.certificate.summary()
result.to_json(g)                # fully JSON-serialisable
```

JSON round-trip:

```python
from topobind.vm import Program

payload = program.to_json()
clone = Program.from_json(payload)
assert clone.digest() == program.digest()
```

### 1.3 Tasks

```python
from topobind.tasks import BindingGenerator, apply_token_noise
from topobind.vm import compile_binding, execute, read_binding_answer

gen = BindingGenerator("S3", n_vars=8, chain_depth=3, n_distractors=64, seed=0)
instance = gen.sample()
instance.render_text()
instance.answer

program = compile_binding(instance)
result = execute(program)
read_binding_answer(result, instance) == instance.answer   # True

noisy = apply_token_noise(instance, p=0.05, rng=__import__("random").Random(0))
```

Braid-invariant family:

```python
from topobind.tasks import ProtectedGenerator, invariant_label
from topobind.groups import S3

inst = ProtectedGenerator("S3", n_sites=6, length=10, seed=0).sample()
inst.answer                              # e.g. "c0x2|c1x3|c2x1"
longer = inst.with_tokens(inst.tokens + (1, 2, 3))
longer.answer == inst.answer             # True (braid invariance)
```

### 1.4 Semantic compilation with Qwen

```python
from topobind.llm import SemanticCompiler, default_backend

compiler = SemanticCompiler(backend=default_backend(), group_name="S3", n_samples=3)
result = compiler.answer("x0 = a\nx1 = x0\nx2 = x1\nQuery: x2")
result.answer_name      # "a"
result.valid            # True
result.agreement        # 1.0
result.certificate      # verifiable proof object
```

Explicit backends:

```python
from topobind.llm import OllamaBackend, HFBackend, OpenAICompatBackend, RuleBackend

OllamaBackend(url="http://127.0.0.1:11434", model="qwen3.5:9b")
HFBackend(model_name="Qwen/Qwen2.5-1.5B-Instruct")
OpenAICompatBackend(base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
                    model="qwen-plus", api_key="...")
RuleBackend()          # offline, deterministic
```

### 1.5 Benchmarks

```python
from topobind.bench import BenchConfig, run_benchmark

cfg = BenchConfig.quick()
report = run_benchmark(cfg)
print(report.to_markdown())
report.save(stem="bench_quick")
```

---

## 2. HTTP API

Start the server:

```bash
topobind serve --host 127.0.0.1 --port 8000
# or: uvicorn topobind.server.app:app --port 8000
# or: docker compose up topobind
```

### `GET /health`

```json
{"status": "ok", "version": "1.0.0", "backend": "ollama"}
```

### `GET /v1/groups`

Returns `FiniteGroup.describe()` for every built-in group.

### `POST /v1/execute`

```bash
curl -s localhost:8000/v1/execute -H 'content-type: application/json' -d '{
  "program": {
    "topobind_ir": 1, "group": "S3", "n_sites": 3,
    "answer_site": 1,
    "ops": [{"op": "set", "args": [0, 1]}, {"op": "alias", "args": [1, 0]}]
  }
}'
```

Returns `ExecutionResult.to_json()`: `ok`, `answer`, `final_word`, `certificate`.

### `POST /v1/verify`

```json
{"program": {...}}
→ {"valid": true, "problems": [], "certificate": {...}}
```

### `POST /v1/compile`

```json
{"text": "x0 = a\nx1 = x0\nQuery: x1", "group": "S3", "n_samples": 1}
→ {"valid": true, "answer": [1, 0, 2], "answer_name": "a",
   "program": {...}, "certificate": {...}, "problems": [], "latency_ms": 42.0}
```

### `POST /v1/reason`

```json
{"text": "Let x0 be a. Then x1 copies x0. Query: x1"}
→ {"answer": "a", "valid": true, "certificate": {...}, "program": {...}}
```

Errors: `422` for malformed requests, `400` for a statement DSL that cannot be
compiled, `503` if the configured model backend is unreachable.

---

## 3. CLI

```
topobind groups [--json]
topobind braid --group S3 --n 5 --length 12 [--seed 0]
topobind demo [--group S3]
topobind compile --text "x0 = a\nx1 = x0\nQuery: x1" [--backend rule|ollama|hf]
topobind ask --text "..."           # compile + execute + certificate verdict
topobind verify --program p.json
topobind bench --quick|--full [--no-neural]
topobind serve --host 127.0.0.1 --port 8000
topobind selfcheck                  # exit code 0 iff all invariants hold
```

`selfcheck` is the recommended first command after installation: it audits every
group table, runs the engine against the reference semantics on random instances,
checks certificates and reversibility, and verifies IR round-trips.
