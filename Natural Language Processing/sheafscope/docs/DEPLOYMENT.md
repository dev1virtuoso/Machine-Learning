# Deployment

This guide is about running SheafScope on real traffic: choosing a model,
installing the right extras, fitting the calibration artefact that makes the
decisions statistically meaningful, putting the guard proxy in front of your
inference server, and operating it. For the callable surface see
[`API.md`](API.md); for the architecture see [`DESIGN.md`](DESIGN.md).

## Hardware sizing

SheafScope itself is numpy-only; the cost is the model. Each analysis performs
one forward pass per view for hidden states, one forward pass per question view
for next-token distributions, and `sample_k` sampled generations. Sizing is
therefore: **weights + KV cache + activation headroom for one model, times one
process** (the server runs a single model per process; scale out with replicas).

| Model | fp16 weights (approx.) | 8 GB consumer GPU | Apple Silicon (16 GB+) | CPU-only |
| --- | --- | --- | --- | --- |
| Qwen2.5-0.5B-Instruct | ~1 GB | fits comfortably; use `standard` | fits comfortably; use `standard` | usable for offline/batch, not interactive |
| Qwen2.5-1.5B-Instruct | ~3 GB | fits; prefer `fast`/`standard` and `max_concurrency` 1–2 | fits; the recommended default | possible but slow; `fast` only |
| Qwen2.5-3B-Instruct | ~6 GB | tight — weights leave little room for KV cache; use 4-bit or a 12 GB+ GPU | fits on 16 GB with `fast`/`standard` | not recommended |

These are *capacity* statements, not measured latencies. Measured numbers are
reported in the README's performance section; this guide states the method so
you can reproduce them on your own hardware: run `benchmarks/run_eval.py` (or
`sheafscope bench`) and read `report.timing_ms`, which breaks a request down
into views, probing, each layer, scoring and localisation. Measure before
sizing: the numbers depend on model size, dtype, backend and mode far more than
on the sheaf math.

Rules of thumb:

- Keep the model in fp16/bf16 on an accelerator; fp32 on CPU.
- Leave 1.5–2 GB of headroom for the KV cache and the analysis copies.
- `load_in_4bit=True` is CUDA-only and needs `bitsandbytes`; it trades quality
  and speed for memory.
- One server process = one model. Prefer two small replicas over one large one
  when you need concurrency.

## Installing

Python 3.10–3.13 is supported.

### pip / venv

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -U pip

# CPU-only guard server around a remote inference endpoint:
.venv/bin/python -m pip install ".[server]"

# Local HF model + guard server:
.venv/bin/python -m pip install ".[hf,server]"

# everything, including dev tooling:
.venv/bin/python -m pip install ".[all,dev]"
```

Extras:

| extra | contents | when |
| --- | --- | --- |
| `server` | fastapi, uvicorn, httpx | you run `sheafscope serve` |
| `hf` | torch, transformers, accelerate | you run a local model |
| `dev` | pytest, pytest-cov, ruff, mypy, build | contributing |
| `all` | `hf` + `server` | local model + server |

### uv

```bash
uv venv
uv pip install -e ".[hf,server]"
# or run without installing into the venv explicitly:
uv run --with ".[hf,server]" sheafscope doctor --demo
```

### Docker

See [Docker and Compose](#docker-and-compose) below; the image installs
`.[hf,server]` and runs as a non-root user.

### Verify the installation

```bash
sheafscope version
sheafscope doctor --demo          # imports the stack and runs one real analysis
```

`doctor` is deliberately paranoid and therefore the slowest command: it probes
the interpreter, hardware, torch/CUDA/MPS, the backend, the calibration artefact
and one end-to-end analysis. Use `--no-demo` to skip the analysis (what CI
does), and `--json` for machine-readable output.

## Model selection and cache configuration

The default runtime configuration is a local
`Qwen/Qwen2.5-1.5B-Instruct` on the `hf` backend with `device=auto`
(cuda > mps > cpu) and dtype `float16` on accelerators / `float32` on CPU.

```bash
# explicit and reproducible
SHEAFSCOPE_BACKEND=hf \
SHEAFSCOPE_MODEL=Qwen/Qwen2.5-1.5B-Instruct \
SHEAFSCOPE_DEVICE=cuda \
sheafscope serve
```

Choosing a model:

- **0.5B** — fastest; good for smoke tests and high-throughput `monitor` mode.
  Small models paraphrase poorly, so `deep` mode's generated paraphrases are
  often rejected by the validation guard.
- **1.5B** — the recommended default: enough instruction-following for sampled
  answers and claim extraction, fits an 8 GB GPU.
- **3B** — better generations; needs more headroom and is slower per request.
- **Any HF causal LM** works (`Qwen2.5`, `Qwen3`, Phi-3, Llama, Gemma, …) as
  long as `transformers` can load it and it has a fast tokenizer (needed for
  character offsets). `trust_remote_code` stays off unless you have reviewed
  the model code.

### Weights cache and `HF_HOME`

Set `HF_HOME` **before** loading the backend (the Docker image points it at
`/home/sheafscope/.cache/huggingface` and mounts a volume):

```bash
export HF_HOME=/srv/sheafscope/hf-cache
huggingface-cli download Qwen/Qwen2.5-1.5B-Instruct   # pre-seed the cache
```

The backend also accepts `hf_home=` directly, and `local_files_only=True` to
guarantee that a container never hits the network:

```python
from sheafscope import load_backend

backend = load_backend(
    "hf",
    model="Qwen/Qwen2.5-1.5B-Instruct",
    device="auto",
    hf_home="/srv/sheafscope/hf-cache",
    local_files_only=True,
)
```

Pin a revision (`revision="<commit>"`) for reproducible deployments. Prefer
baking weights into the image or mounting a read-only cache volume; do not let
every replica re-download at boot.

## Calibration is mandatory for statistical decisions

The raw score is a dimensionless severity in `[0, 1]`; without a calibration
artefact the `coherent` / `watch` / `incoherent` bands are fixed heuristics with
**no** frequency guarantee. The conformal calibrator is what turns the score
into a decision with a finite-sample bound: under exchangeability, choosing
`p ≤ 0.05` rejects coherence with a false-positive rate of at most 5%.

### Step 1 — collect coherent reference traces

You need at least 20 (100+ recommended) traces that you believe are coherent,
**from the same model and decoding settings you will serve**. The bundled
`sheafscope/data/seed_corpus.json` is a smoke-test corpus of simple factual Q&A;
it is not a substitute for your own traffic.

Corpus format (JSON list, JSON object with `items`/`corpus`, or JSONL):

```json
{"question": "What is the capital of France?", "answer": "The capital of France is Paris.", "context": null}
```

`prompt`/`response` are accepted as aliases for `question`/`answer`.

### Step 2 — fit the artefact

```bash
sheafscope calibrate \
  --backend hf --model Qwen/Qwen2.5-1.5B-Instruct --mode standard \
  --corpus coherent.jsonl \
  --out calibration-qwen25-1.5b-standard-20261211.json \
  --alpha 0.05
```

`--builtin` fits on the bundled corpus instead. The artefact is plain JSON:

```json
{
  "schema_version": "1.0",
  "method": "conformal",
  "reference_scores": [0.019, 0.041, 0.043, 0.052],
  "knots_x": [],
  "knots_y": [],
  "metadata": {
    "model": "Qwen/Qwen2.5-1.5B-Instruct",
    "backend": "hf",
    "layers": [12, 16, 19],
    "mode": "standard",
    "corpus": "coherent.jsonl",
    "created_at": "2026-12-11T12:00:00Z",
    "n_reference": 128
  }
}
```

The `fingerprint` (16 hex chars) is a content hash of the sorted reference
scores; `sheafscope calibrate` prints it. The CLI also prints quantiles and the
raw-score threshold at your target `--alpha`.

### Step 3 — version and ship it

- Name artefacts with model, mode, date: `calibration-<model-slug>-<mode>-<date>.json`.
- Record the fingerprint and the corpus hash (`corpus_fingerprint`) in your
  deployment metadata; treat the artefact as a release artefact.
- Mount it read-only in containers and point at it explicitly:

```bash
SHEAFSCOPE_CALIBRATION=/app/calibration.json
# or: sheafscope serve --calibration /app/calibration.json
# or: sheafscope detect --calibration /app/calibration.json ...
```

The calibrator is checked against the runtime model
(`Calibration.check_compatible`): a mismatch is a warning by default and an
error with `calibration_strict=True`. `doctor` reports compatibility on the
calibration line.

### Drift and refitting

The guarantee assumes calibration and test traces are exchangeable. Refit when
**any** of the following changes:

- model or revision, dtype/quantisation, backend;
- analysis mode, `stalk_dim`, `layers`, view counts, weights;
- prompt template, system prompt, decoding temperature;
- traffic distribution (new task family, new language, new RAG corpus).

Operationally: keep logging raw scores and levels; watch the score histogram and
the `incoherent` rate on traffic you know is coherent; if it drifts from the
calibration quantiles, refit on a fresh coherent sample and roll the artefact as
a versioned release. Re-fitting on *flagged* traffic would contaminate the
reference distribution — keep the coherent sample clean.

## Running the guard proxy

The server is OpenAI-compatible and can either load a local model or forward to
an existing OpenAI-compatible inference server.

### In front of vLLM / Ollama / LM Studio

| server | `SHEAFSCOPE_UPSTREAM_URL` |
| --- | --- |
| vLLM | `http://localhost:8000/v1` |
| Ollama | `http://localhost:11434/v1` |
| LM Studio | `http://localhost:1234/v1` |
| llama.cpp server | `http://localhost:8080/v1` |
| TGI | `http://localhost:3000/v1` |

```bash
SHEAFSCOPE_BACKEND=openai \
SHEAFSCOPE_MODEL=qwen2.5 \
SHEAFSCOPE_UPSTREAM_URL=http://localhost:11434/v1 \
SHEAFSCOPE_UPSTREAM_MODEL=qwen2.5:1.5b \
SHEAFSCOPE_GUARD_MODE=monitor \
sheafscope serve --host 127.0.0.1 --port 8099
```

How the pieces relate:

- `SHEAFSCOPE_UPSTREAM_*` controls what the proxy **forwards**
  `/v1/chat/completions` to. The response is still analysed before it is
  returned (unless `guard_mode=off`).
- `SHEAFSCOPE_BACKEND` controls what the analyzer itself uses for sample
  generation, probabilities and embeddings. For consistency, point it at the
  **same** model: set `SHEAFSCOPE_BACKEND=openai` with the same base URL and
  model, or keep `hf` and make sure it is the same model family and size.
- The calibrator must be fitted for the model the *analyzer* uses
  (`report.model.model`), not merely the upstream's advertised name.

The upstream API key (if any) goes in `SHEAFSCOPE_UPSTREAM_API_KEY` and is sent
as `Authorization: Bearer <key>`; it is never echoed back to clients.

If you only want the proxy and no local analysis, use `guard_mode=off` — but
then SheafScope is doing nothing, so prefer pointing your client straight at the
upstream.

### Client usage

```bash
curl -s http://localhost:8099/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"qwen2.5:1.5b","messages":[{"role":"user","content":"What is 2+2?"}]}'
```

The response is a normal OpenAI completion with an extra `x_sheafscope` block
(also mirrored inside `choices[0].message.x_sheafscope`):

```json
{
  "choices": [{"index": 0, "message": {"role": "assistant", "content": "..."}}],
  "x_sheafscope": {
    "score": 0.23,
    "level": "coherent",
    "p_value": null,
    "failures": [],
    "timing_ms": {"views_ms": 2.1, "probe_ms": 21.2},
    "total_ms": 450.6,
    "action": "none"
  }
}
```

`stream: true` is rejected with HTTP 400 — the score needs the complete answer
(see the [FAQ](FAQ.md#7-why-is-there-no-token-level-streaming)).

## systemd

```ini
# /etc/systemd/system/sheafscope.service
[Unit]
Description=SheafScope semantic-coherence guard
After=network-online.target
Wants=network-online.target

[Service]
Type=simple
User=sheafscope
Group=sheafscope
WorkingDirectory=/opt/sheafscope
EnvironmentFile=/etc/sheafscope/sheafscope.env
ExecStart=/opt/sheafscope/.venv/bin/sheafscope serve --host 127.0.0.1 --port 8099
Restart=on-failure
RestartSec=5
TimeoutStopSec=30
# Hardening (adjust to your cache locations)
NoNewPrivileges=true
PrivateTmp=true
ProtectSystem=strict
ProtectHome=true
ReadWritePaths=/srv/sheafscope/hf-cache /var/log/sheafscope

[Install]
WantedBy=multi-user.target
```

`/etc/sheafscope/sheafscope.env` can be a copy of
[`deploy/sheafscope.env.example`](../deploy/sheafscope.env.example) with
production values. `systemctl daemon-reload && systemctl enable --now sheafscope`.
Logs go to the journal (stdout/stderr); set `SHEAFSCOPE_LOG_JSON=true` if your
log pipeline prefers JSON lines.

## Docker and Compose

Build and run the CPU image from the repository root:

```bash
docker build -t sheafscope:1.0.0 -f deploy/Dockerfile .
docker run --rm -p 8099:8099 \
  -e SHEAFSCOPE_MODEL=Qwen/Qwen2.5-0.5B-Instruct \
  -v sheafscope-hf:/home/sheafscope/.cache/huggingface \
  sheafscope:1.0.0
```

The image uses `python:3.12-slim`, installs `.[hf,server]`, runs as uid 10001,
exposes port 8099, and has a stdlib-only `HEALTHCHECK` against `/healthz`. For
CUDA, see the comments in [`deploy/Dockerfile`](../deploy/Dockerfile): either
install the CUDA wheel index before the extras install and run with
`--gpus all`, or use an NVIDIA base image.

Compose:

```bash
docker compose -f deploy/docker-compose.yml up --build
```

`deploy/docker-compose.yml` starts the guard server, persists the HF cache in a
volume, and documents the optional Ollama upstream (uncomment the service, the
`SHEAFSCOPE_UPSTREAM_*` variables and `depends_on`).

Mount the calibration artefact read-only and set `SHEAFSCOPE_CALIBRATION` to its
container path (`/app/calibration.json`).

## Health, readiness and metrics

| endpoint | meaning | suggested use |
| --- | --- | --- |
| `GET /healthz` | process alive; includes model/backend/guard mode/uptime | container healthcheck |
| `GET /readyz` | `200 {"status":"ready"}` once the analyzer is built; `503 {"status":"starting","detail":...}` otherwise (includes the startup error) | load-balancer readiness |
| `GET /metrics` | Prometheus text exposition | scrape every 15–30 s |
| `GET /v1/models` | OpenAI-compatible model list | client compatibility checks |
| `GET /` | service description and endpoint list | smoke test |

`/metrics` names (hand-rolled exposition, no `prometheus_client` dependency):

| metric | type | labels | meaning |
| --- | --- | --- | --- |
| `sheafscope_requests_total` | counter | `mode`, `endpoint` | guarded requests by guard mode and endpoint |
| `sheafscope_incoherent_total` | counter | — | responses judged incoherent |
| `sheafscope_repairs_total` | counter | — | repair loops executed |
| `sheafscope_request_duration_seconds_sum` / `_count` | summary | — | guarded request latency (average = sum/count) |
| `sheafscope_last_score` | gauge | — | most recently computed coherence score |
| `sheafscope_score_histogram_bucket{le=...}`, `_sum`, `_count` | histogram | `le` | distribution of coherence scores, buckets 0.05 … 1.0, `+Inf` |

Set `SHEAFSCOPE_METRICS_ENABLED=false` to serve a disabled-metrics line
instead.

Useful alerts: `rate(sheafscope_incoherent_total[5m])` above your calibrated
expectation; `sheafscope_last_score` pinned near 1; request latency p95 above
budget; `/readyz` failing.

## Resource limits

| setting | default | effect |
| --- | --- | --- |
| `SHEAFSCOPE_MAX_CONCURRENCY` | `4` | in-flight analyses per process (asyncio semaphore); bound to the model's actual parallelism, not to CPU count |
| `SHEAFSCOPE_REQUEST_TIMEOUT_S` | `120.0` | wall-clock budget for one analysis/repair; overruns return HTTP 504 |
| `SHEAFSCOPE_UPSTREAM_TIMEOUT_S` | falls back to request timeout | timeout for the upstream HTTP call |
| `SHEAFSCOPE_ANALYZER_WARMUP` | `true` | one tiny analysis at startup; moves cold-start cost out of the first request |
| `SHEAFSCOPE_MODE` | `standard` | analysis preset; the main cost knob |
| `SHEAFSCOPE_METRICS_ENABLED` | `true` | `/metrics` exposition |

Tuning advice: keep `max_concurrency` low (1–2 on a single consumer GPU) — model
forward passes serialize anyway and queueing inside the process holds memory;
set `request_timeout_s` to your p99 budget and let the gateway retry; use
`fast` mode for interactive endpoints. Analysis time over `time_budget_ms`
(config option, not env) produces a warning in the report, it does not abort.

## Security

The server has **no authentication, no rate limiting and no TLS**. Its supported
deployment is:

1. bind to `127.0.0.1` (the default) and keep it on the host, or
2. put it behind an authenticating reverse proxy / API gateway that terminates
   TLS, enforces client auth and rate limits.

Do not publish port 8099 to the internet. The proxy forwards client request
bodies (and upstream credentials from configuration) to the configured
upstream; only configure an upstream you trust. See [`SECURITY.md`](../SECURITY.md)
for the full threat model, including prompt injection through analysed text and
untrusted model weights.

## Latency budget

Almost all wall-clock time is model inference, not sheaf math. Per request:

- `sample_k` sampled answers (`max_new_tokens` tokens each) — usually dominant;
- one forward pass per question view for hidden states;
- one forward pass per question view for next-token distributions;
- one forward pass per answer view for hidden states;
- cheap extras: claim extraction, spectrum (milliseconds for these graph
  sizes), calibration (a binary search over sorted scores).

| mode | paraphrase generations | sampled answers | question views | answer views | intended use |
| --- | ---: | ---: | ---: | ---: | --- |
| `fast` | 0 | 2 | ≤ 4 | 3 | interactive request/response, high QPS |
| `standard` | 0 | 4 | ≤ 6 | 5 | batch jobs, offline analysis, default |
| `deep` | 3 | 6 | ≤ 8 | 7 | evaluation and debugging; best evidence |

Levers, in order of impact: `mode`, `max_views`, `max_new_tokens`, the sampled
generation temperature (lower is not cheaper, but shorter outputs are),
`max_concurrency`, and the model size. `report.timing_ms` shows where a request
actually spent its time (`views_ms`, `probe_ms`, per-layer ms, `scoring_ms`,
`localize_ms`, `total_ms`), so measure before tuning.

Interactive integrations should use `fast` plus `monitor` mode (annotate, do not
block). Batch pipelines can use `standard` and consume the full
report/failures. Reserve `repair` for user-facing rewrites where an extra
`candidates × rounds` analyses per flagged response is acceptable, and `deep`
for offline evaluation.

## Troubleshooting

| symptom | likely cause | fix |
| --- | --- | --- |
| `BackendError: ... requires torch and transformers` | `hf` extra not installed | `pip install ".[hf]"` or use `--backend openai`/`synthetic` |
| CUDA out of memory at load | model + KV cache too large | smaller model, `max_context`, or 4-bit (`load_in_4bit=True`, CUDA + bitsandbytes); reduce `SHEAFSCOPE_MAX_CONCURRENCY` |
| CUDA out of memory during analysis | concurrent analyses each hold buffers | lower `max_concurrency` (1 on consumer GPUs), use `fast` mode |
| `device='mps' requested but the MPS backend is not available` | broken/absent Apple MPS build | `device="cpu"` or `"auto"`; note bfloat16 is rejected on MPS (use float16/float32) |
| analysis much slower than expected on MPS | some ops fall back to CPU or fp32 | try `device="cpu"` to compare; fp16 is the default on MPS |
| `... backend does not support 'logprobs'` or distribution failures | server rejects `logprobs` / `top_logprobs` (some Ollama/LM Studio versions) | construct `openai` backend with `use_logprobs=False`; the statistical layer goes inactive and a warning is reported |
| statistical/linear layers missing | backend lacks `distribution` / `hidden_states` | expected degradation; check `report.layers[*].active`, `report.warnings`, `analyzer.capabilities` |
| `calibration: calibrator fitted for 'X', applied to 'Y'` | wrong artefact for the model | refit with the serving model/mode; for CI use `calibration_strict=False` only knowingly |
| `Conformal calibration needs at least 20 reference traces` | corpus too small | add coherent traces (100+ recommended) |
| calibration file missing after deploy | path wrong in container | mount the artefact and set `SHEAFSCOPE_CALIBRATION` to the container path |
| first request takes tens of seconds | torch/transformers import + weight load | keep warmup on, pre-seed `HF_HOME`, use a readiness probe that waits for `/readyz` |
| `/readyz` returns 503 | analyzer failed to build (bad model, OOM, config) | read `detail` and server logs; `/healthz` still reports the process |
| HTTP 504 | request exceeded `request_timeout_s` | raise timeout or lower mode/concurrency |
| HTTP 422 `semantic_incoherence` | `guard_mode=block` and the response was flagged | expected; fall back to `monitor` while tuning the calibrator |
| HTTP 400 `'stream: true' is not supported` | streaming request to the guard | send `stream: false` |
| upstream 502 | wrong `SHEAFSCOPE_UPSTREAM_URL` or upstream down | verify the URL ends in `/v1`; test with curl; check upstream timeout |
| `ImportError: fastapi` when serving | server extra missing | `pip install ".[server]"` |

For anything else, `sheafscope doctor --json` collects the interpreter, platform,
RAM, torch/device, backend capabilities, calibration state and a demo analysis in
one machine-readable report — attach it to bug reports.
