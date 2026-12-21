# API reference

Two interfaces expose the same engine: an HTTP service and a CLI. Both are thin
wrappers over `mtg.app.GroundingSystem`, so they behave identically.

## HTTP service

```bash
mtg serve --host 0.0.0.0 --port 8000
# or
uvicorn mtg.api.main:app --host 0.0.0.0 --port 8000
```

Interactive OpenAPI docs are served at `/docs`, the schema at `/openapi.json`.

### Environment variables

| variable | default | meaning |
| --- | --- | --- |
| `MTG_CONFIG` | – | path to a YAML config file |
| `MTG_BACKEND` | `auto` | `qwen`, `hash` or `auto` (Qwen with hash fallback) |
| `MTG_MODEL_ID` | `Qwen/Qwen2.5-0.5B-Instruct` | Hugging Face model id |
| `MTG_DEVICE` | `auto` | `mps`, `cuda`, `cpu` |
| `MTG_CACHE_DIR` | `.cache/hf` | model cache directory |

The service starts in *degraded* mode (HTTP 503 on grounding routes, `/healthz`
reports `degraded`) if the encoder cannot be loaded. `MTG_BACKEND=hash` never
needs a download and is the right choice for CI, air-gapped machines and smoke
tests.

### Endpoints

| method | path | purpose |
| --- | --- | --- |
| `GET` | `/healthz` | liveness plus backend/probe status |
| `GET` | `/v1/info` | lexicon, backend, probes, dataset summary |
| `POST` | `/v1/parse` | sentences to derivations and logical forms |
| `POST` | `/v1/ground` | claim + world to verdict |
| `POST` | `/v1/verify` | claim + facts to verdict (model induced from facts) |
| `POST` | `/v1/generate` | generate with the frozen model and ground every sentence |
| `GET` | `/v1/worlds` | list worlds |
| `GET` | `/v1/worlds/{id}` | one world, including its textual description |
| `POST` | `/v1/worlds` | create a random or explicitly specified world |

### `GET /healthz`

```json
{
  "status": "ok",
  "version": "0.1.0",
  "backend": "qwen:Qwen2.5-0.5B-Instruct",
  "probes": true,
  "worlds": 60
}
```

### `POST /v1/ground`

Request:

```json
{"text": "Every teacher runs.", "world_id": "w0007", "use_probes": true}
```

Response (abridged):

```json
{
  "text": "Every teacher runs.",
  "world_id": "w0007",
  "status": "contradicted",
  "reason": "symbolic_probe_disagreement",
  "confidence": 0.55,
  "lf": "forall x:e. teacher(x) -> run(x)",
  "symbolic": {"status": "false", "value": false, "reason": "", "lf": "..."},
  "probe": {"label": "true", "probs": {"true": 0.61, "false": 0.22, "undefined": 0.17}, "p_true": 0.61},
  "scores": {"symbolic_error": 1.0, "neural_error": 0.39, "combined_error": 0.805, "p_true": 0.61},
  "spans": [
    {"text": "Every teacher", "type": "(e -> t) -> t", "type_class": "(e>t)>t",
     "predicted_class": "(e>t)>t", "type_confidence": 0.71, "type_compatible": true,
     "denotation": []},
    {"text": "teacher", "type": "e -> t", "type_class": "e>t", "predicted_class": "e>t",
     "type_confidence": 0.83, "type_compatible": true,
     "denotation": [{"symbol": "teacher", "score": 0.44}, {"symbol": "woman", "score": 0.21}]}
  ],
  "n_parses": 1,
  "explanation": ["selected parse 1/1 ...", "logical form: ...", "model check: false", "..."],
  "config": {"max_parses": 8, "use_probes": true, "verity_threshold": 0.5}
}
```

`status` is one of `supported`, `contradicted`, `unverifiable`. `symbolic.status`
is one of `true`, `false`, `undefined`, `unsupported`, `ill_typed`. Both are
always present; `scores` are in `[0, 1]` and are what the evaluation harness
consumes.

### `POST /v1/verify`

Builds a model from atomic facts and checks the claim against it. Facts that the
fragment cannot interpret are skipped and reported in
`probe.induction.skipped`, never silently dropped.

```json
{
  "claim": "Anna likes Ben.",
  "facts": ["Anna likes Ben.", "Ben is tall.", "Cara does not like Ben."]
}
```

### `POST /v1/generate`

```json
{"prompt": "Write a claim about the world.", "world_id": "w0007", "max_new_tokens": 48}
```

Response:

```json
{
  "prompt": "...",
  "completion": "Every teacher runs.",
  "claims": [
    {"text": "Every teacher runs.", "status": "contradicted", "reason": "symbolic_probe_disagreement",
     "lf": "forall x:e. teacher(x) -> run(x)", "scores": {"combined_error": 0.8}}
  ]
}
```

Requires a backend with generation support (Qwen). Returns HTTP 400 on the hash
backend.

### `POST /v1/worlds`

```json
{"seed": 7, "n_entities": 3, "n_nouns": 2, "n_attributes": 2, "n_transitive": 2}
```

Creates a random world, stores it, and returns it with its textual description
in `context`. Pass `model` instead to install an explicit structure (the JSON
shape returned by `GET /v1/worlds/{id}`).

### Error codes

| code | meaning |
| --- | --- |
| 400 | generation requested from a non-generative backend |
| 404 | unknown world id |
| 422 | request schema violation |
| 503 | the grounding system is still unavailable (model failed to load) |

## Python client

```python
import httpx

response = httpx.post(
    "http://127.0.0.1:8000/v1/ground",
    json={"text": "Every teacher runs.", "world_id": "w0007"},
    timeout=60,
)
print(response.json()["status"], response.json()["lf"])
```

## Command line

| command | purpose |
| --- | --- |
| `mtg version` | version |
| `mtg info [--no-model]` | active config, backend, probes, worlds |
| `mtg lexicon-check` | type-check every lexical entry |
| `mtg parse TEXT [--tree]` | derivations, logical forms, constituents, proof tree |
| `mtg world new --seed N --out F` | generate a finite world |
| `mtg world show ID --data DIR` | print one world |
| `mtg world from-facts F` | induce a model from atomic facts |
| `mtg ground TEXT --world-id ID` | ground a claim |
| `mtg verify --claim TEXT --facts F` | verify against induced facts |
| `mtg generate --prompt P --world-id ID` | generate and ground |
| `mtg data build --n-worlds N --out DIR` | build a labelled dataset |
| `mtg data stats --data DIR` | dataset statistics |
| `mtg extract --data DIR --features DIR` | cache probe features |
| `mtg train --features DIR --out DIR` | train the probes |
| `mtg evaluate --data DIR --features DIR --probes DIR` | write `reports/eval.md` |
| `mtg pipeline --backend qwen` | the whole recipe in one command |
| `mtg serve --port 8000` | start the HTTP service |
| `mtg demo` | fully offline end-to-end demo |
| `mtg selftest` | grammar and semantics invariants |

Machine-readable output is available on most commands with `--json`.

### Examples

```bash
mtg parse --tree "Every man who runs sleeps."
mtg ground "No teacher runs." --world-id w0007 --json
mtg verify --claim "Cara likes Anna." --facts facts.txt
mtg pipeline --config configs/qwen-0.5b.yaml --n-worlds 80
```

## Response stability

The JSON payloads are additive: new fields may appear in minor versions, existing
fields keep their names and types. `status`, `symbolic.status`, `lf`, `spans`,
`scores` and `explanation` are the stable core.
