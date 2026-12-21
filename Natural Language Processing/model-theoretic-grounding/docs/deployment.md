# Deployment

This page covers installing and running MTG locally, in Docker, and behind the
HTTP API. The system is offline-capable: `MTG_BACKEND=hash` runs the full
pipeline with no model download.

## Requirements

- Python 3.10 or newer.
- About 2 GB of RAM for the default 0.5B model in float32, or well under 1 GB
  with the hash backend.
- PyTorch. For a CPU-only machine install the CPU wheel (see below). Apple
  Silicon (MPS) and CUDA GPUs are used automatically when available.

## Local Installation

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[all]"
```

`all` pulls in the Hugging Face stack, the FastAPI service, and the development
tools. For an offline-only installation the core package is enough:

```bash
pip install -e "."
export MTG_BACKEND=hash
mtg demo
```

The `serve` extra (`pip install -e ".[serve]"`) is required for `mtg serve`.

### CPU-only PyTorch

Install the CPU wheel first so pip does not select a CUDA build:

```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -e ".[all]"
```

## Environment Variables

| Variable         | Default                        | Values                    | Notes |
| ---------------- | ------------------------------ | ------------------------- | ----- |
| `MTG_CONFIG`     | unset                          | path to a YAML file       | Default config for the API and for CLI commands; `--config` overrides it. |
| `MTG_BACKEND`    | `auto`                         | `auto`, `qwen`, `hash`    | `auto` tries Qwen, falls back to the hash backend. |
| `MTG_MODEL_ID`   | `Qwen/Qwen2.5-0.5B-Instruct`   | Hugging Face model id     | Any compatible causal LM; probes must be retrained if the hidden size changes. |
| `MTG_DEVICE`     | `auto`                         | `auto`, `mps`, `cuda`, `cpu` | Device for the Qwen backend and probe inference. |
| `MTG_CACHE_DIR`  | `.cache/hf`                    | directory                 | Model cache. `HF_HOME` is also honoured. |

Environment variables override the YAML file, and the YAML file overrides the
in-code defaults in `src/mtg/config.py`. All settings except the five variables
above (for example `backend.dtype`, `probe.layers`, `paths.*`) are changed
through the config file.

## Running the API

```bash
mtg serve --host 0.0.0.0 --port 8000
# equivalent:
uvicorn mtg.api.main:app --host 0.0.0.0 --port 8000
```

The service builds the lexicon, backend, probes, and dataset once at startup.
By default it reads the lexicon and worlds from the configured `paths.*`
entries, so run it from the repository root (or set `MTG_CONFIG` to an absolute
config file). Interactive OpenAPI documentation is served at `/docs`.

| Endpoint                | Method | Purpose |
| ----------------------- | ------ | ------- |
| `/healthz`              | GET    | Liveness plus `status`, `backend`, `probes`, `worlds`. |
| `/v1/info`              | GET    | Full system status (503 until the system is ready). |
| `/v1/parse`             | POST   | Parse a sentence into typed logical forms. |
| `/v1/ground`            | POST   | Ground a claim against a world. |
| `/v1/verify`            | POST   | Induce a model from atomic facts and verify a claim. |
| `/v1/worlds`            | GET    | List the loaded worlds. |
| `/v1/worlds/{world_id}` | GET    | One world with its textual context. |
| `/v1/worlds`            | POST   | Generate or add a world to the running process. |
| `/v1/generate`          | POST   | Generate text with the model and ground each sentence. |

## Docker

Build the image:

```bash
docker build -t mtg:0.1.0 .
```

Run it with a persistent model cache and data directory:

```bash
docker run --rm -p 8000:8000 \
  -e MTG_BACKEND=auto \
  -e MTG_CACHE_DIR=/models \
  -v "$PWD/.cache/hf:/models" \
  -v "$PWD/data:/data" \
  mtg:0.1.0
```

The image:

- installs the CPU PyTorch wheel before the project dependencies,
- runs as the non-root user `mtg` (uid/gid 10001),
- sets `HF_HOME=/models` and `MTG_CACHE_DIR=/models`,
- declares `/models` and `/data` as volumes,
- serves on port 8000 with `uvicorn mtg.api.main:app --host 0.0.0.0 --port 8000`,
- defines a `HEALTHCHECK` that calls `/healthz` with Python (curl is not
  installed in the image).

The `/data` directory is a conventional mount point, not a default path: the
in-code paths are relative to `/app`. To use it, mount a config that sets
`paths.data`, `paths.features`, `paths.probes`, and `paths.reports` to absolute
paths under `/data`, and point `MTG_CONFIG` at it:

```bash
docker run --rm -p 8000:8000 \
  -e MTG_CONFIG=/data/mtg.yaml \
  -v "$PWD/data:/data" mtg:0.1.0
```

On Linux, a bind-mounted cache directory must be writable by uid 10001:

```bash
mkdir -p .cache/hf && sudo chown -R 10001:10001 .cache/hf
```

Alternatively use a named volume for `/models`. On Docker Desktop for macOS and
Windows the bind mount works because permissions are virtualised.

## Docker Compose

```bash
docker compose up --build
```

`docker-compose.yml` runs one `api` service with `MTG_BACKEND=auto`,
`MTG_CACHE_DIR=/models`, the cache and data bind mounts, the same healthcheck,
and `restart: unless-stopped`.

## Health Check and Readiness

`GET /healthz` always returns HTTP 200 so that it can be used as a liveness
probe. The body reports `status: ok` when the grounding system was built, and
`status: degraded` when startup failed. `backend`, `probes`, and `worlds` show
what is actually available.

The Docker healthcheck treats a non-`ok` body as unhealthy, which means a
container that started without a usable model is reported as unhealthy rather
than silently accepting traffic. For a readiness probe, check the `status`
field (or call `/v1/info`) instead of the status code alone.

When the model cannot be loaded, startup logs the traceback and the process
still starts. `/healthz` then reports `degraded`, and every `/v1/*` endpoint
returns **503** with a detail message such as
`grounding system unavailable: ...`. Set `MTG_BACKEND=hash` to guarantee a
working service without model weights, or fix the model id, cache path, or
network access.

## Model Cache Volume

The container mounts `/models` and sets `HF_HOME`/`MTG_CACHE_DIR` to it. Keep
that directory across container restarts so the model is downloaded once. To
warm the cache, run the container once with network access; the Qwen weights
land under `/models`. In air-gapped environments, populate the same directory
from a machine that has network access, or set `MTG_BACKEND=hash`.

## Offline Mode

```bash
export MTG_BACKEND=hash
mtg demo
mtg pipeline --backend hash --n-worlds 4 --items-per-world 8
```

The hash backend is deterministic, needs no network and no model weights, and
is what CI uses. Grounding, parsing, dataset generation, probe training, and
evaluation all work. Generation does not: `/v1/generate` returns **400** because
the hash backend cannot produce text.

## Memory and Latency

Approximate figures from a development laptop; not a benchmark, and they vary
with hardware, world description length, and the number of parses per claim.

| Configuration | RAM | Model load | Latency per 300-token claim |
| ------------- | --- | ---------- | --------------------------- |
| `hash` (no model weights) | ~0.5 GB Python + PyTorch runtime | none | a few milliseconds |
| Qwen2.5-0.5B-Instruct, float32, Apple MPS | ~2 GB | ~20 s | ~50 ms |
| Qwen2.5-0.5B-Instruct, float32, CPU | ~2 GB | ~20-60 s | hundreds of milliseconds |

## Scaling Notes

- Requests are handled independently; the grounding system is built once per
  process. There is no per-request model loading.
- Worlds created with `POST /v1/worlds` live in that process's memory only.
  With multiple replicas, creation is not shared; load worlds from the
  configured dataset if you need them on every replica.
- Each process keeps its own hidden-state cache (512 entries). This makes
  repeated claims against the same world cheap, but the cache is per process.
- One process per GPU is the practical limit: the model is loaded into that
  process's memory. `mtg serve` starts a single worker; for more workers run
  `uvicorn mtg.api.main:app --workers N` and budget N model copies, or run
  several containers behind a load balancer.
- Put an authenticating reverse proxy in front of the service. The bundled API
  has no authentication and accepts arbitrary world JSON.

## Logging

The API logs through the `mtg.api` logger, and uvicorn writes startup and access
logs to the container's stdout/stderr. Startup failures are logged with a full
traceback. Adjust verbosity with uvicorn's `--log-level` flag when launching
directly. In containers:

```bash
docker compose logs -f api
```
