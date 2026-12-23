# HTTP API reference

The HTTP service exposes the same `AssociationSpace` engine as the CLI. It is a FastAPI
application built by `frad.api.app.create_app`, served either by `frad serve` or by uvicorn's
factory mode. One process loads one model; inference is serialised by a lock and geometry runs
on the cached distribution.

- Interactive OpenAPI UI: `http://<host>:<port>/docs`
- Raw schema: `http://<host>:<port>/openapi.json`
- ReDoc is disabled.
- Every response carries an `X-Process-Time-Ms` header.
- Base URL in examples: `http://127.0.0.1:8000`.

---

## 1. Running the service

```bash
# installed entry point
frad serve --config configs/clap.yaml --state state/clap.npz --host 127.0.0.1 --port 8000

# uvicorn factory (reads FRAD_CONFIG and FRAD_STATE from the environment)
FRAD_CONFIG=configs/clap.yaml FRAD_STATE=state/clap.npz \
  uvicorn "frad.api.app:app_factory" --factory --host 127.0.0.1 --port 8000
```

`--host/--port` default to `127.0.0.1:8000`. The service requires the `serve` extra
(`fastapi`, `uvicorn[standard]`, `python-multipart`); without `python-multipart` FastAPI
refuses to register the upload endpoints and the app fails to start. See
[deployment.md](deployment.md) for production notes and [backends.md](backends.md) for model
loading.

Environment variables read by the API layer:

| Variable | Used by | Meaning |
|---|---|---|
| `FRAD_CONFIG` | `app_factory` | config YAML path (ignored by `frad serve`, which takes `--config`) |
| `FRAD_STATE` | `app_factory` | fitted `.npz` state path (ignored by `frad serve`, which takes `--state`) |
| `FRAD_CORS_ORIGINS` | `create_app` | comma-separated allowed origins; default `*` |

Without a state file the service calls `prepare_for_inference()`: anchors are built from text
prompts (or one-hot) and the backend's native temperature is used. For calibrated geometry,
fit a state first with `frad fit`.

---

## 2. Endpoint summary

| Method | Path | Purpose |
|---|---|---|
| GET | `/health` | liveness/readiness and backend identity |
| GET | `/info` | model, concept, geometry and service information |
| GET | `/concepts` | the concept vocabulary |
| GET | `/metrics` | in-process request counters and latency percentiles |
| POST | `/analyze` | concept distribution and ranked associations for a file path |
| POST | `/analyze/upload` | same, for an uploaded audio file (multipart) |
| POST | `/associate` | ranking plus an optional traced association path |
| POST | `/associate/upload` | same, for an uploaded audio file (multipart) |
| POST | `/geometry/geodesic` | one association path between a clip and a concept anchor |
| POST | `/geometry/holonomy` | holonomy, Gauss–Bonnet consistency and curvature of a concept triple |

Metric enums differ slightly between the CLI and the API: the API accepts
`fisher | chordal | embedding` for `metric` (there is no `euclidean` on the wire) and
`geodesic | chordal | relaxation` for `method` (no `euclidean` path). The CLI additionally
offers `euclidean` for both. Requests outside the wire enums are rejected with HTTP 422.

Response examples below use short illustrative values; field names and nesting are exact.

---

## 3. Meta endpoints

### `GET /health`

```bash
curl -s http://127.0.0.1:8000/health
```

```json
{
  "status": "ok",
  "ready": true,
  "backend": "clap",
  "device": "mps",
  "concepts": 50,
  "load_seconds": 2.41,
  "uptime_seconds": 12.7
}
```

### `GET /info`

Returns the backend info, concept summary, model geometry settings and the
`AssociationSpace.geometry_report` under `space`, plus service counters under `service`.

```json
{
  "backend": {
    "name": "clap",
    "model_id": "laion/clap-htsat-unfused",
    "device": "mps",
    "dtype": "float32",
    "embedding_dim": 512,
    "n_concepts": 50,
    "loaded": true,
    "native_temperature": 0.0536
  },
  "concepts": {
    "name": "core50",
    "n_concepts": 50,
    "fingerprint": "b3f9c1d2e4a5b6c7",
    "categories": ["animals", "human", "music", "nature", "signals", "urban"]
  },
  "geometry": {
    "temperature": 0.0536,
    "anchor_mode": "prototype",
    "floor": 1e-08,
    "calibrated": false,
    "anchors_ready": true
  },
  "space": {
    "metric": "fisher_rao",
    "manifold": "probability simplex over concepts",
    "n_concepts": 50,
    "dimension": 49,
    "curvature": 0.25,
    "curvature_note": "constant positive curvature K=1/4 (radius-2 sphere); a prediction, not a parameter",
    "temperature": 0.0536,
    "anchor_mode": "prototype",
    "mean_anchor_entropy_bits": 0.41,
    "prior_entropy_bits": 5.61,
    "calibration": null
  },
  "service": {"load_seconds": 2.41, "requests": 3, "errors": 0}
}
```

### `GET /concepts`

```json
{
  "concepts": [
    {
      "id": "barking",
      "label": "dog barking",
      "category": "animals",
      "description": null,
      "token": "bark",
      "aliases": [],
      "metadata": {}
    }
  ],
  "n_concepts": 50
}
```

### `GET /metrics`

In-process counters over the lifetime of the process (not a Prometheus endpoint). Latency
statistics cover the last 2000 requests.

```json
{
  "requests": 128,
  "errors": 1,
  "latency_ms": {"p50": 18.4, "p95": 41.2, "max": 220.7},
  "uptime_seconds": 3600.0
}
```

---

## 4. Association endpoints

### `POST /analyze`

Request body (`AnalyzeRequest`):

| Field | Type | Default | Description |
|---|---|---|---|
| `audio_path` | string | required | path readable by libsndfile on the server |
| `top_k` | int 1–200 | 10 | number of ranked concepts |
| `metric` | `fisher` \| `chordal` \| `embedding` | `fisher` | ranking distance |

```bash
curl -s -X POST http://127.0.0.1:8000/analyze \
  -H 'Content-Type: application/json' \
  -d '{"audio_path": "clip.wav", "top_k": 3, "metric": "fisher"}'
```

```json
{
  "clip": {
    "id": "clip",
    "label": null,
    "sample_rate": 48000,
    "duration": 5.0,
    "path": "clip.wav",
    "metadata": {}
  },
  "backend": "clap",
  "entropy_bits": 4.93,
  "temperature": 0.0536,
  "top_concepts": [
    {
      "concept_id": "barking",
      "label": "dog barking",
      "probability": 0.28,
      "distance": 0.91,
      "strength": 0.026,
      "rank": 0,
      "metadata": {"category": "animals", "prior": 0.021, "metric": "fisher"}
    }
  ]
}
```

`top_concepts[*].rank` is zero-based. `strength = exp(-distance / strength_temperature)`.
The `probability` field is the calibrated `q(a)` entry for that concept; ranking within
`top_concepts` is by distance.

### `POST /analyze/upload`

`multipart/form-data` with fields `file` (audio), `top_k` (int, default 10) and `metric`
(string, default `fisher`). Returns the same payload as `/analyze`.

```bash
curl -s -X POST http://127.0.0.1:8000/analyze/upload \
  -F "file=@clip.wav" -F "top_k=3" -F "metric=fisher"
```

The file is decoded in memory with libsndfile, then resampled and trimmed to
`backend.max_audio_seconds`.

### `POST /associate`

Extends `AnalyzeRequest` with:

| Field | Type | Default | Description |
|---|---|---|---|
| `target_concept` | string or null | null | concept whose association path is traced |
| `method` | `geodesic` \| `chordal` \| `relaxation` | `geodesic` | path type (only used with `target_concept`) |

```bash
curl -s -X POST http://127.0.0.1:8000/associate \
  -H 'Content-Type: application/json' \
  -d '{"audio_path": "clip.wav", "top_k": 3, "target_concept": "barking", "method": "geodesic"}'
```

```json
{
  "clip": {"id": "clip", "label": null, "sample_rate": 48000, "duration": 5.0, "path": "clip.wav", "metadata": {}},
  "metric": "fisher",
  "top_concepts": [ ],
  "path": {
    "source_id": "clip",
    "target": "barking",
    "method": "geodesic",
    "length": 1.15,
    "baseline_length": 0.57,
    "n_points": 17,
    "metadata": {
      "curvature": 0.25,
      "baseline": "chordal",
      "concept_label": "dog barking",
      "temperature": 0.0536,
      "anchor_mode": "prototype"
    },
    "points": [[0.02, 0.01, 0.97]]
  },
  "directionality": {
    "value": -0.037,
    "potential_source": 3.86,
    "potential_target": 3.90,
    "distance": 1.15,
    "interpretation": "uphill (towards surprising concepts)"
  },
  "drift_angle": {"angle_rad": 0.404, "cosine": 0.919, "flow_norm": 1.0}
}
```

`path.points` has shape `(n_points, C)`. For `method=relaxation`, `path.metadata` additionally
contains `hit_time`, `converged`, `final_kl` and `drift_angle`.

### `POST /associate/upload`

`multipart/form-data` with `file`, `top_k`, `metric`, `target_concept` (optional) and `method`.

---

## 5. Geometry endpoints

### `POST /geometry/geodesic`

Request body (`GeodesicRequest`):

| Field | Type | Default | Constraints |
|---|---|---|---|
| `audio_path` | string | required | server-local path |
| `concept_id` | string | required | must exist in the vocabulary |
| `method` | `geodesic` \| `chordal` \| `relaxation` | `geodesic` | |
| `num_points` | int | 17 | 3–256 |

```json
{
  "clip_id": "clip",
  "concept_id": "barking",
  "method": "geodesic",
  "length": 1.15,
  "baseline_length": 0.57,
  "points": [[0.02, 0.01, 0.97]],
  "directionality": {"value": -0.037, "potential_source": 3.86, "potential_target": 3.90, "distance": 1.15, "interpretation": "uphill (towards surprising concepts)"},
  "metadata": {"curvature": 0.25, "baseline": "chordal", "concept_label": "dog barking", "temperature": 0.0536, "anchor_mode": "prototype"}
}
```

Semantics of the two lengths:

- `method=geodesic`: `length` is the Fisher–Rao geodesic distance, `baseline_length` is the
  chordal (sqrt-probability) distance;
- `method=chordal`: `length` is the chordal arc length of the path, `baseline_length` is the
  Fisher–Rao geodesic distance;
- `method=relaxation`: `length` is the Fisher–Rao arc length of the natural-gradient flow path,
  `baseline_length` is the Fisher–Rao geodesic distance (the flow is generally longer).

### `POST /geometry/holonomy`

Request body (`HolonomyRequest`):

| Field | Type | Default | Constraints |
|---|---|---|---|
| `concepts` | list of 3 strings | required | exactly 3 |
| `stability_samples` | int | 0 | 0–1024; 0 disables the stability block |

```bash
curl -s -X POST http://127.0.0.1:8000/geometry/holonomy \
  -H 'Content-Type: application/json' \
  -d '{"concepts": ["barking", "meowing", "chirping"], "stability_samples": 64}'
```

```json
{
  "holonomy": {
    "concepts": ["barking", "meowing", "chirping"],
    "transport_angle_rad": 0.4245,
    "transport_angle_deg": 24.32,
    "spherical_excess_rad": 0.4245,
    "area": 1.6979,
    "orientation": 1,
    "gauss_bonnet_error": 5.55e-17,
    "gauss_bonnet_relative_error": 1.31e-16,
    "metadata": {
      "transport_angle_deg": 24.32,
      "curvature_estimate": 0.25,
      "theory_curvature": 0.25,
      "temperature": 0.0536,
      "anchor_mode": "prototype"
    }
  },
  "gauss_bonnet_consistent": true,
  "geometry": { "curvature": 0.25, "n_concepts": 50, "dimension": 49, "...": "..." },
  "stability": {
    "n_samples": 64,
    "concentration": 500.0,
    "angle_mean": 0.42,
    "angle_std": 0.01,
    "curvature_ratio_mean": 0.25,
    "curvature_ratio_std": 0.002,
    "theory_curvature": 0.25,
    "anomaly": 0.002
  }
}
```

`gauss_bonnet_consistent` is `gauss_bonnet_relative_error < 1e-6`. The `stability` key appears
only when `stability_samples > 0`. `curvature_estimate = spherical_excess / area` and should be
`0.25` up to floating point; `area = 4·E` for the radius-2 sphere.

---

## 6. Error model

Library errors (`FradError` subclasses) return HTTP **400**:

```json
{"error": "DataError", "detail": "audio file not found: nope.wav"}
```

Typical cases:

| Situation | Status | Body |
|---|---|---|
| unknown concept id (`/associate`, `/geometry/*`) | 400 | `{"error": "ConfigError", "detail": "unknown concept 'x'"}` |
| audio path missing / undecodable | 400 | `{"error": "DataError", ...}` |
| `embedding` metric on a backend without a shared text space | 400 | `{"error": "GeometryError", ...}` |
| request-schema violations (bad enum, `top_k` out of range, a holonomy list with ≠3 concepts) | 422 | FastAPI validation detail list |
| malformed JSON | 422 | FastAPI validation detail list |

The service sets `X-Process-Time-Ms` on every response, including errors. The in-process
`/metrics` counters increment once per request, with the `errors` counter incremented on
exceptions.

---

## 7. Operational notes

- **Concurrency.** One `AssociationSpace` per process; a `threading.Lock` serialises the
  inference+geometry critical section. Geometry itself is cheap; model inference dominates.
  Run one worker per model instance, and scale with replicas behind a load balancer if needed.
- **Memory.** A CLAP process needs roughly the model size plus audio buffers; Qwen2-Audio 7B
  needs ~14 GB in bf16 plus overhead. See [deployment.md](deployment.md#8-hardware-guidance).
- **No authentication.** The API has no built-in authN/authZ. Bind to `127.0.0.1` or place it
  behind an authenticating, TLS-terminating reverse proxy.
- **CORS.** `FRAD_CORS_ORIGINS` defaults to `*`; set it to a comma-separated allow-list in
  production.
- **Readiness.** `/health` returns `status: "ok"` only after the model and anchors are loaded;
  use it as the container/orchestrator health check.
