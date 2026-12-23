# Deployment

This document covers installing FRAD as a service, fitting a state offline, running the HTTP
API directly, in Docker, or under systemd, and the operational limits of the service. The
scientific content is in [theory.md](theory.md) and [experiment1.md](experiment1.md); the
endpoint reference is in [api.md](api.md).

The intended production shape is:

1. **Fit offline** — calibrate the temperature and build concept anchors on labelled clips,
   then persist a small `.npz` state.
2. **Serve** — load the backend + state once and run the FastAPI app as a single process.
3. **Proxy** — terminate TLS and authentication in front of the service, which has no auth of
   its own.

---

## 1. Install

Core install (NumPy/SciPy/soundfile/pydantic/PyYAML):

```bash
python -m venv .venv
. .venv/bin/activate
pip install -e .
```

Choose extras according to the backend and the serving mode:

```bash
pip install -e ".[clap,serve]"   # CLAP + HTTP API (this is what the Dockerfile installs)
pip install -e ".[qwen,serve]"   # Qwen2-Audio + HTTP API
pip install -e ".[dev]"          # tests, httpx, ruff
```

`serve` includes `python-multipart`, which FastAPI needs to register the upload endpoints. If
the app fails at import with "Form data requires python-multipart", the extra was not
installed. Model weights are not part of the package; `transformers` downloads them on first
use (CLAP ≈ 0.6 GB; Qwen2-Audio 7B ≈ 14–16 GB in bf16).

A non-editable wheel (`python -m build` or `uv build`) bundles the default concept vocabulary
and the YAML presets, so `frad demo`, `frad info` and the API work outside the repository
checkout: `AppConfig.resolve_path` resolves `data/…` and `configs/…` from the package `_data`
directory when they are not present in the working tree. A working-directory override always
wins, which is how a deployment pins its own vocabulary without rebuilding the image.

`frad doctor` checks the interpreter, dependencies, concept file and backend availability
without downloading weights; use it as a first diagnostic (`frad info` prints the same
availability table with JSON output).

---

## 2. Fit the state offline

The geometry needs a calibrated head and concept anchors. Fit them once on labelled audio:

```bash
# manifest: JSONL with {"id", "audio_path", "concept_id", ...} lines whose concept ids
# exist in the configured vocabulary (data/concepts/core50.yaml by default)
frad fit --config configs/clap.yaml \
    --manifest labelled.jsonl \
    --state state/clap.npz

# optional: cap the number of clips, machine-readable summary
frad fit --config configs/clap.yaml --manifest labelled.jsonl --limit 500 \
    --state state/clap.npz --json
```

`frad fit` fits one temperature by NLL, builds anchors according to
`geometry.anchor_mode` (`prototype` by default), estimates the concept prior and writes a
compressed `.npz` containing `anchors`, `prior` and metadata (temperature, anchor mode, concept
ids, concept fingerprint, calibration report). It does **not** copy model weights. Calibration
needs at least 10 clips and 2 distinct classes (`CalibrationError` otherwise).

Serve that state:

```bash
frad serve --config configs/clap.yaml --state state/clap.npz --host 127.0.0.1 --port 8000
```

Without a state, the service still starts: anchors fall back to text/one-hot prompts and the
backend's native temperature is used. Calibration is then `null` and geometry is uncalibrated.

If the concept vocabulary changes, the state is rejected on load (concept ids must match) —
refit rather than reuse.

---

## 3. Run the API

```bash
# entry point (uses --config/--state)
frad serve --config configs/clap.yaml --state state/clap.npz --host 127.0.0.1 --port 8000

# uvicorn factory (uses FRAD_CONFIG / FRAD_STATE)
FRAD_CONFIG=configs/clap.yaml FRAD_STATE=state/clap.npz \
  uvicorn "frad.api.app:app_factory" --factory --host 127.0.0.1 --port 8000
```

OpenAPI UI at `/docs`, schema at `/openapi.json`. Every response carries
`X-Process-Time-Ms`. The health check is `GET /health`; readiness means the model and anchors
are loaded. For process supervision, prefer a bind to `127.0.0.1` behind a proxy.

Run **one model per process**. Each uvicorn worker loads its own copy of the model; with a 7B
Qwen backend that multiplies memory. Scale by running replicas of the single-worker container
behind a load balancer, not by increasing `--workers` on one host.

---

## 4. Docker

The repository provides a CPU-only image (`Dockerfile`, `docker-compose.yml`,
`.dockerignore`):

```bash
docker build -t frad:latest .

docker run --rm -p 8000:8000 \
    -v frad-state:/app/state \
    frad:latest

# from the repository root
docker compose up --build
```

The image:

- is based on `python:3.12-slim`, installs `libsndfile1`, `curl` and build tooling;
- installs the package with `pip install ".[clap,serve]"` (CLAP + API; **not** the Qwen extra);
- runs as a non-root user (`uid 10001`), exposes port 8000, and has a `HEALTHCHECK` on
  `/health`;
- starts `uvicorn frad.api.app:app_factory --factory --host 0.0.0.0 --port 8000`;
- sets `FRAD_CONFIG=/app/configs/default.yaml`, so the default container uses the synthetic
  backend and needs no weights at all.

The compose file maps `8000:8000`, persists the fitted state in the `frad-state` volume, bind
mounts `./results` for generated reports, and restarts unless stopped.

**GPU caveat.** The provided image is CPU-only. It does not provide CUDA or MPS acceleration.
Apple MPS is not available inside Linux containers. For CUDA, derive an image from
`nvidia/cuda`, install the matching CUDA `torch` wheel *before* `pip install ".[clap,serve]"`,
and run the container with the NVIDIA runtime. For Qwen, build a custom image installing
`.[qwen,serve]` and give the container enough memory for the 7B weights.

To use a real backend, point the container at a config and mount/persist the model cache:

```bash
docker run --rm -p 8000:8000 \
    -e FRAD_CONFIG=/app/configs/clap.yaml \
    -v frad-state:/app/state \
    -v hf-cache:/home/frad/.cache/huggingface \
    frad:latest
```

The first request after start pays the model download/load cost; `/health` becomes ready only
after loading. Pre-populate the cache volume for offline deployments, or bake the weights into
an internal image.

---

## 5. systemd

Example for a venv install under `/opt/frad` (adjust user, paths, config and state):

```ini
# /etc/systemd/system/frad.service
[Unit]
Description=FRAD Fisher–Rao association service
After=network-online.target
Wants=network-online.target

[Service]
Type=simple
User=frad
Group=frad
WorkingDirectory=/opt/frad
Environment=FRAD_LOG_LEVEL=INFO
Environment=HF_HOME=/opt/frad/cache/huggingface
ExecStart=/opt/frad/.venv/bin/frad serve \
    --config /opt/frad/configs/clap.yaml \
    --state /opt/frad/state/clap.npz \
    --host 127.0.0.1 --port 8000
Restart=on-failure
RestartSec=5
# Model cache and state need write access; tighten to your layout.
ReadWritePaths=/opt/frad/state /opt/frad/results /opt/frad/cache

[Install]
WantedBy=multi-user.target
```

```bash
sudo systemctl daemon-reload
sudo systemctl enable --now frad
sudo systemctl status frad
journalctl -u frad -f
```

Check readiness with `curl -fsS http://127.0.0.1:8000/health`. The service has no
authentication, so keep `--host 127.0.0.1` and put a proxy in front.

---

## 6. Reverse proxy and TLS

Terminate TLS and authentication at a reverse proxy; the app speaks plain HTTP and has no
auth. Minimal nginx example:

```nginx
server {
    listen 443 ssl;
    server_name frad.example.com;

    ssl_certificate     /etc/ssl/certs/frad.crt;
    ssl_certificate_key /etc/ssl/private/frad.key;

    client_max_body_size 64m;   # audio uploads

    location / {
        proxy_pass http://127.0.0.1:8000;
        proxy_set_header Host $host;
        proxy_set_header X-Forwarded-For $proxy_add_x_forwarded_for;
        proxy_set_header X-Forwarded-Proto $scheme;
        proxy_read_timeout 300s;
    }
}
```

Keep `proxy_read_timeout` generous for Qwen2-Audio (seconds per clip) and for large uploads.
For CORS, set `FRAD_CORS_ORIGINS` to the comma-separated allow-list instead of the default
`*`.

---

## 7. Monitoring

| Signal | Where |
|---|---|
| liveness/readiness | `GET /health` (`status`, `ready`, `backend`, `device`, `concepts`, `load_seconds`, `uptime_seconds`) |
| request counters and latency | `GET /metrics` (`requests`, `errors`, latency p50/p95/max over the last 2000 requests, `uptime_seconds`) |
| configuration and model identity | `GET /info` (backend info, concepts, geometry, service load time) |
| per-response latency | `X-Process-Time-Ms` header on every response |
| process logs | structured text logs; `FRAD_LOG_LEVEL` / `--log-level` |

`/metrics` is an in-process JSON snapshot, **not** a Prometheus exposition endpoint; scrape it
with a small exporter or query it ad hoc. Use the container `HEALTHCHECK`/orchestrator probe on
`/health`, and alert on the error counter and p95 latency. The geometry-vs-inference split is
reported by `frad benchmark --json` and by the `latency` block of experiment artifacts.

---

## 8. Hardware guidance

The reference development environment is an Apple Silicon Mac (M2 Max, 64 GB unified memory),
but any machine that runs PyTorch can run the software; **the latency numbers must be measured
on the deployment hardware and recorded in [results.md](results.md#latency)**. Relative
expectations:

| Backend | Weights | Memory | Latency | Suitable for |
|---|---|---|---|---|
| `synthetic` | none | negligible | sub-millisecond | CI, demos, pipeline checks; no semantics |
| `clap` | ≈ 0.6 GB | ≈ 2–4 GB with torch | tens of ms/clip after load (MPS/CPU) | interactive serving |
| `qwen_audio` | ≈ 14–16 GB (bf16) | ≈ 20 GB+ with activations | seconds/clip (MPS/CUDA); much slower on CPU | offline analysis, batch experiments |

- **CLAP** is the real-time backend: 512-d embeddings, one forward pass per clip, cached by
  content fingerprint. CPU-only Docker is viable for CLAP if latency targets are modest.
- **Qwen2-Audio** is a 7B model in bf16; give it a machine with enough unified/GPU memory
  (≥ 32 GB is a sensible floor, 64 GB comfortable) and expect seconds per clip. On
  memory-constrained devices keep `backend.batch_size: 1`.
- **Geometry** (distances, geodesics, holonomy) is closed-form NumPy and is expected to fit a
  50 ms interactive budget once `q(a)` exists; the natural-gradient relaxation is the slowest
  primitive. `benchmark_geometry` reports the budget flags.

---

## 9. Security notes

- **No built-in authentication or authorisation.** Any client that can reach the service can
  call every endpoint. Bind to `127.0.0.1` or put it behind an authenticating proxy.
- **Server-side audio paths.** `POST /analyze`, `/associate` and `/geometry/geodesic` accept a
  server-local `audio_path` and decode whatever the process can read. Do not expose these
  endpoints to untrusted clients; prefer the upload variants, which decode request bytes.
- **Uploads.** `/analyze/upload` and `/associate/upload` accept arbitrary bytes and hand them
  to libsndfile. Enforce a body-size limit at the proxy (`client_max_body_size`), and treat
  decoder vulnerabilities as part of your attack surface.
- **CORS.** The default `FRAD_CORS_ORIGINS=*` is permissive; set an explicit allow-list.
- **State and model files.** The state `.npz` is loaded with `allow_pickle=False`, but the
  model weights are loaded by `transformers` from the local cache/registry — treat them as
  trusted artefacts.
- **No rate limiting.** Add it at the proxy if the service is public.
- **Network exposure.** The service does not download weights at request time when the cache
  is pre-populated; in air-gapped deployments pre-stage the model cache.

---

## 10. Troubleshooting

| Symptom | Likely cause |
|---|---|
| app fails at import with a `python-multipart` error | install the `serve` extra (`pip install -e ".[serve]"`) |
| `/health` never becomes ready, logs show model download | first load needs network/weights; pre-populate the cache |
| `state file was fitted on a different concept vocabulary` | the `.npz` was fitted with another concept set; refit |
| `embedding metric is unavailable` | the backend has no shared audio–text space (Qwen2-Audio); use `euclidean`/`chordal` |
| `calibration needs at least 10 samples` | `frad fit` requires enough labelled clips (and ≥ 2 classes) |
| Qwen token-collision error | two concepts share a first token; add unique `token:` values in the concept YAML |
| Docker: OOM with Qwen | the provided image installs CLAP, not Qwen; build a Qwen image with more memory |
| high p95 latency | model inference dominates; check `/metrics`, run `frad benchmark`, or move to CLAP |
