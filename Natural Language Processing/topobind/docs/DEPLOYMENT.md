# Deployment Guide

TopoBind is designed to run on a laptop, an edge box, or a small server. The
engine needs only Python 3.10+ and numpy. An LLM backend is optional: without one
the deterministic `RuleBackend` keeps the full API operational.

---

## 1. Install

### From source (recommended during evaluation)

```bash
git clone https://github.com/topobind/topobind.git
cd topobind
python -m venv .venv
source .venv/bin/activate
pip install -e ".[server,dev]"
python -m topobind selfcheck
python -m topobind demo
```

With [uv](https://github.com/astral-sh/uv):

```bash
uv venv && source .venv/bin/activate
uv pip install -e ".[server,dev]"
```

### Optional extras

| Extra | Adds | Needed for |
|---|---|---|
| `server` | fastapi, uvicorn, httpx | HTTP API |
| `hf` | torch, transformers, accelerate | in-process Qwen via Hugging Face |
| `dev` | pytest, ruff, mypy, build | development |
| `all` | server + hf + matplotlib | benchmarks with plots |

`pip install topobind` installs only numpy.

---

## 2. Verify the installation

```bash
python -m topobind selfcheck     # audits groups, engine, certificates; exit 0 = healthy
python -m topobind demo          # end-to-end binding example with a certificate
python -m topobind groups        # list the built-in finite groups
python scripts/check_env.py      # python/torch/MPS/Ollama diagnostics
```

`selfcheck` is the fast acceptance test: it verifies every group's Cayley table,
runs the engine against the Python reference interpreter on random instances,
checks certificate and reversibility invariants, and round-trips the IR.

---

## 3. Using Qwen as the semantic compiler

### 3.1 Ollama (easiest, recommended for laptops and edge)

```bash
# macOS / Linux
brew install ollama            # or https://ollama.com/download
ollama serve &                 # starts on 127.0.0.1:11434
ollama pull qwen2.5:7b-instruct   # or any Qwen chat model you prefer

export TOPOBIND_LLM_BACKEND=ollama
export TOPOBIND_OLLAMA_MODEL=qwen2.5:7b-instruct
python -m topobind ask --text "$(printf 'x0 = a\nx1 = x0\nx2 = x1\nQuery: x2')"
```

The compiler sends `format: "json"` and `temperature: 0`, strips reasoning tags,
and validates the returned JSON before executing anything.

### 3.2 Hugging Face transformers (in-process, GPU workstations)

```bash
pip install -e ".[hf]"
export TOPOBIND_LLM_BACKEND=hf
export TOPOBIND_HF_MODEL=Qwen/Qwen2.5-1.5B-Instruct
export TOPOBIND_DEVICE=mps        # or cuda / cpu
python -m topobind ask --text "..."
```

The model is loaded lazily on first use and kept in memory. Run the HTTP server
with a single worker if you use this backend.

### 3.3 Any OpenAI-compatible endpoint (vLLM, DashScope, gateways)

```bash
export TOPOBIND_LLM_BACKEND=openai
export TOPOBIND_OPENAI_BASE=https://dashscope.aliyuncs.com/compatible-mode/v1
export TOPOBIND_OPENAI_MODEL=qwen-plus
export TOPOBIND_OPENAI_KEY=sk-...
python -m topobind ask --text "..."
```

### 3.4 Offline / air-gapped

Nothing to configure. `default_backend()` falls back to `RuleBackend`, a
deterministic parser for the formal binding language, so the engine, verifier,
HTTP API and tests all work with no model at all:

```bash
TOPOBIND_LLM_BACKEND=rule python -m topobind ask --text "$(printf 'x0 = a\nQuery: x0')"
```

`/health` always reports which backend is active; there is no silent fallback that
could make you believe a model is answering when it is not.

---

## 4. HTTP service

```bash
python -m topobind serve --host 127.0.0.1 --port 8000
# equivalent:
uvicorn topobind.server.app:app --host 127.0.0.1 --port 8000 --workers 1
```

```bash
curl -s localhost:8000/health
curl -s localhost:8000/v1/reason -H 'content-type: application/json' \
     -d '{"text": "x0 = a\nx1 = x0\nQuery: x1"}'
```

Production notes:

- **Bind to localhost** and terminate TLS at a reverse proxy. The service has no
  built-in authentication.
- **One worker** with `HFBackend` (the model is in-process). Multiple workers are
  fine with Ollama or an OpenAI-compatible gateway.
- Put a request-body limit at the proxy; a very long program is linear-time to
  execute but the JSON itself is the dominant cost.
- Monitor `GET /health` (it is also the Docker healthcheck).
- Logs are structured by request id when uvicorn's access log is enabled.

---

## 5. Containers

```bash
docker build -t topobind:1.0.0 .
docker run --rm -p 8000:8000 topobind:1.0.0

# with a local Qwen served by Ollama
docker compose --profile qwen up --build
```

The image runs as a non-root user, installs only `.[server]`, exposes port 8000 and
ships a `HEALTHCHECK` against `/health`.

---

## 6. Resource footprint

| Component | Memory | CPU |
|---|---|---|
| engine (n_sites = 8) | < 5 MB | ~1 µs per instruction |
| 10^6-instruction program | ~300–400 MB transient (Python objects) | a few seconds |
| Transformer baseline (d=96, 2 layers) | ~1.3 MB weights | 1 core / MPS |
| Qwen 7B (Ollama, 4-bit) | ~5 GB | GPU/MPS recommended |
| HTTP service (no HF model) | < 100 MB RSS | idle ≈ 0 |

The certificate and IR are small: a 10^6-op program serialises to a few tens of MB
of JSON; the executor itself never stores per-step state unless asked.

---

## 7. Troubleshooting

| Symptom | Cause | Fix |
|---|---|---|
| `BackendError: cannot reach Ollama` | daemon not running / wrong URL | `ollama serve`, check `TOPOBIND_OLLAMA_URL` |
| `503` from `/v1/reason` | backend unreachable | check `/health`, switch to `rule` |
| Qwen output fails to parse | model added prose / wrong schema | increase `TOPOBIND_MAX_REPAIRS`; the repair loop feeds the exact error back |
| `ProgramError: element index out of range` | DSL used a value outside the codebook | pass the correct `values` universe; the verifier rejects it earlier |
| Certificate invalid | tampered or inconsistent program | re-execute; never trust an unsealed certificate |
| `module 'torch' has no attribute ...` | stale torch | `pip install -U ".[hf]"` |
| Slow first call with `HFBackend` | model download/load | pre-warm with one request, or use Ollama |
| `matplotlib` cache warning | home directory not writable | `export MPLCONFIGDIR=$PWD/.mplcache` |

---

## 8. Versioning and upgrades

- IR version is explicit (`"topobind_ir": 1`); `Program.from_json` refuses unknown
  versions rather than guessing.
- Certificates carry a digest over the program digest, so persisted certificates
  from an older incompatible engine fail verification instead of silently passing.
- Pin the version in production (`topobind==1.0.0`) and re-run `selfcheck` after
  every upgrade.
