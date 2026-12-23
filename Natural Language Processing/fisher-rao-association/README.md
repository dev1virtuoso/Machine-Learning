# FRAD — Fisher–Rao Association Dynamics

A computable information-geometric framework for **audio-to-concept association**.

A frozen audio–text model maps a clip to a predictive distribution `q(a)` over a fixed
concept vocabulary. FRAD treats that distribution as a point on the statistical
manifold of probability vectors, equips the manifold with the Fisher–Rao metric, and
defines association as geodesic dynamics on it. Length, strength, directionality,
curvature and holonomy become *measurable* quantities rather than metaphors, and
Experiment 1 asks whether the resulting geodesic ranking is better than a flat,
non-geometric baseline on held-out labels.

The repository is research code, not a product. It is explicit about what is derived,
what is assumed, and what would count as evidence against the framework:

- **Derived (mathematics):** the metric, closed-form geodesics, exponential/logarithm
  maps, parallel transport, constant curvature `K = 1/4`, and the Gauss–Bonnet
  relation between holonomy and spherical excess.
- **Assumed (modelling):** that the model's calibrated predictive distribution is the
  right state variable, and that the concept vocabulary is the right coordinate system.
- **Tested (empirically):** that geodesic association beats a flat baseline on held-out
  data; that association is directional (typicality drift); that the natural-gradient
  relaxation is not the geodesic. See [falsifiable predictions](docs/theory.md#11-falsifiable-predictions).

Documentation: [technical report](docs/technical-report.md) · [theory](docs/theory.md) ·
[architecture](docs/architecture.md) · [experiment 1](docs/experiment1.md) · [API](docs/api.md) ·
[deployment](docs/deployment.md) · [backends](docs/backends.md) · [limitations](docs/limitations.md) ·
[results](docs/results.md).

---

## Theory in six equations

All equations below are the ones implemented in `src/frad/geometry/simplex.py`,
`src/frad/manifold/observables.py` and `src/frad/dynamics.py`; the full derivation and
testable predictions are in [docs/theory.md](docs/theory.md).

**1. State.** For audio `a`, the model's temperature-calibrated predictive distribution
over `C` concepts is a point of the open simplex

```math
q(a) = \operatorname{softmax}\!\left(\frac{f(a)}{T}\right) \in \Delta^{C-1},
\qquad \sum_{c=1}^{C} q_c = 1,\; q_c > 0 .
```

**2. Geometry.** The Fisher–Rao metric on the simplex is

```math
g_q(u, v) = \sum_{c=1}^{C} \frac{u_c v_c}{q_c},
\qquad u, v \in T_q\Delta,\;\; \sum_c u_c = \sum_c v_c = 0 .
```

**3. Isometry.** The square-root map `ψ(q) = 2√q` is an isometry onto the round sphere
of radius 2. Hence the geodesic distance is the Bhattacharyya angle,

```math
d_{FR}(q, r) = 2\arccos\!\left(\sum_{c=1}^{C}\sqrt{q_c r_c}\right) = 2\arccos \mathrm{BC}(q,r).
```

**4. Geodesic.** With `u = √q`, `v = √r`, `W = arccos⟨u, v⟩`, the unique geodesic is
available in closed form,

```math
q(t) = \frac{\left(\sin((1-t)W)\,u + \sin(tW)\,v\right)^{2}}{\sin^{2} W},
\qquad q(0)=q,\;\; q(1)=r .
```

**5. Curvature and holonomy.** The simplex is a space of **constant sectional curvature
`K = 1/4`** (radius `2`). This is a *prediction* of the Fisher–Rao modelling choice, not a
fitted parameter. Parallel transport around a geodesic triangle rotates a tangent vector by
exactly the spherical excess `E` (Gauss–Bonnet):

```math
K = \frac{1}{R^{2}} = \frac{1}{4},
\qquad
\text{holonomy} = E,
\qquad
\text{area} = R^{2} E = 4E
\;\;\Longrightarrow\;\;
\text{holonomy} = \frac{\text{area}}{4}.
```

**6. Association observables and dynamics.** With a concept prior `π` and a strength
temperature `τ`,

```math
S(a,c) = e^{-d_{FR}(q(a),\,q_c)/\tau}, \qquad
\Phi(q) = -\log\langle \pi, q\rangle, \qquad
D(a,c) = \frac{\Phi(q(a)) - \Phi(q_c)}{d_{FR}(q(a), q_c)},
```

and association itself follows the Fisher–Rao natural-gradient (replicator) flow

```math
\dot q = q \odot \bigl(\mathrm{KL}(q\,\|\,q_c) - \log q + \log q_c\bigr).
```

The geodesic is the zero-acceleration limit of this flow; the angle between the two is the
**drift angle**, a directional observable that the symmetric metric alone cannot provide.

---

## Architecture

```mermaid
flowchart LR
    A[audio file / upload] --> B[Backend<br/>synthetic · CLAP · Qwen2-Audio]
    B -->|raw concept logits f a| C[ConceptModel<br/>temperature + calibration]
    C -->|q a in simplex| D[Fisher–Rao geometry<br/>SimplexGeometry]
    D --> E[AssociationSpace<br/>distance · ranking · paths]
    E --> F[Observables<br/>strength · potential · directionality · holonomy]
    E --> G[Experiment 1<br/>McNemar · bootstrap · ranking · latency]
    E --> H[CLI frad ...]
    E --> I[FastAPI service]
    C -. anchors q_c + prior pi .-> E
```

The same `AssociationSpace` object backs the CLI, the HTTP service and Experiment 1, so
all three report identical numbers for the same configuration and state. See
[docs/architecture.md](docs/architecture.md) for the layer and module reference.

---

## Install

Python ≥ 3.10. Core install needs only NumPy, SciPy, soundfile, pydantic and PyYAML:

```bash
python -m venv .venv
. .venv/bin/activate
pip install -e .
```

Optional extras:

| Extra | Adds | Needed for |
|---|---|---|
| `clap` | `torch`, `transformers` | CLAP audio–text backend |
| `qwen` | `torch`, `transformers`, `accelerate` | Qwen2-Audio 7B backend |
| `serve` | `fastapi`, `uvicorn[standard]`, `python-multipart` | HTTP API, including upload endpoints |
| `data` | `requests` | optional dataset helpers |
| `dev` | `pytest`, `pytest-cov`, `httpx`, `ruff` | tests and lint |

```bash
pip install -e ".[clap,serve]"
pip install -e ".[qwen,serve]"
```

The upload endpoints require the `serve` extra; without `python-multipart` FastAPI refuses to
build the app. Model weights are **not** bundled: CLAP is downloaded by `transformers` on first
use (~0.6 GB), and Qwen2-Audio (~7B parameters, roughly 14 GB in bf16) must be downloaded
separately. See [docs/backends.md](docs/backends.md).

---

## Quickstart

### Offline demo (no downloads, ~1 s)

```bash
frad demo
```

This builds a 50-concept synthetic manifold, generates 400 one-second noise clips whose
concept labels are known to the simulator, runs Experiment 1 end-to-end and prints the
verdict, accuracy comparison, calibration status, the measured holonomy/area ratio and a few
example associations. It is a **pipeline fixture, not a semantic demonstration**: the synthetic
backend does not listen to the audio.

```bash
frad info       # configuration + backend availability
frad doctor     # environment, concept file and backend checks; exit code 0/1
frad concepts   # concept vocabulary table
```

To also write the demo artifacts:

```bash
frad demo --out results/
# -> results/demo.json, results/demo.md, results/demo_trials.csv
```

Running without `--config` uses the **built-in defaults** from `src/frad/config.py`, not the
YAML files in `configs/` (the two differ slightly: for example `configs/default.yaml` pins the
synthetic backend to `device: cpu` at 16 kHz). Always pass `--config` when you mean a YAML file:

```bash
frad info --config configs/default.yaml
```

### Real audio with CLAP

```bash
pip install -e ".[clap,serve]"          # adds torch + transformers
frad analyze --config configs/clap.yaml \
    --audio path/to/clip.wav --top 10
```

`frad analyze` works without a fitted state: concept anchors then fall back to text-prompt
anchors and the backend's native temperature. For calibrated, stateful serving, fit the
temperature and anchors on labelled clips first (see below) or run the full experiment:

```bash
# one-time download of ESC-50 (several hundred MB); explicit, network-using call
PYTHONPATH=src .venv/bin/python -c \
  "from frad.data.loaders import ensure_esc50; ensure_esc50('data/esc50')"

# CLAP on ESC-50, 25 clips per class, protocol (1 distractor) + hard (5 distractors)
PYTHONPATH=src .venv/bin/python scripts/run_real_experiment.py \
    --backend clap --per-class 25 --out results/
```

### Qwen2-Audio

```bash
pip install -e ".[qwen,serve]"
# offline backend: ~7B parameters, seconds per forward pass on MPS/CUDA
PYTHONPATH=src .venv/bin/python scripts/run_real_experiment.py \
    --backend qwen --per-class 6 --out results/
```

Qwen uses the model's *own* next-concept-token distribution (first token per concept),
rather than a cosine similarity in a shared embedding space; see
[docs/backends.md](docs/backends.md#4-qwen2-audio-qwen_audio).

### Twelve-concept pipeline fixture

`data/demo/` contains a deterministic 12-concept fixture (`data/demo/manifest.jsonl` plus
generated WAVs, gitignored). It is a fixture for tests and end-to-end plumbing:

```bash
PYTHONPATH=src .venv/bin/python scripts/make_demo_assets.py   # regenerate deterministically
```

The fixture's concept vocabulary lives in code (`frad.data.demo.demo_concept_set()`), so it is
loaded programmatically rather than through a config file:

```python
from frad.config import load_config
from frad.data.demo import load_demo_manifest
from frad.data.loaders import materialize_clips
from frad.experiment.exp1 import run_experiment1
from frad.manifold.space import AssociationSpace

config = load_config("configs/default.yaml")
concepts, items = load_demo_manifest()
space = AssociationSpace.from_parts(config, concepts, prepare=True)
clips = materialize_clips(items)
results = run_experiment1(
    space, clips, [clip.label for clip in clips],
    config=config.experiment, dataset_name="demo", run_latency=False,
)
```

---

## CLI

Every command accepts `--config PATH`. `info`, `doctor`, `concepts`, `analyze`, `associate`,
`geometry`, `exp1`, `fit` and `benchmark` accept `--json`; the commands that use a fitted
manifold (`analyze`, `associate`, `geometry`, `benchmark`) also accept `--state PATH` (a
`.npz` saved by `frad fit`). `info`/`doctor`/`concepts`/`exp1` accept `--state` for parser
uniformity but do not load it — `exp1` always refits on its own train split (see
[experiment1.md](docs/experiment1.md)). `--version` prints the version.

| Command | Purpose | Key options |
|---|---|---|
| `frad info` | Configuration and backend availability | `--config`, `--json` |
| `frad doctor` | Environment/concept/backend checks; exit 0 or 1 | `--config`, `--json` |
| `frad concepts` | List the concept vocabulary | `--config`, `--json` |
| `frad analyze` | Predictive concept distribution and ranked associations for one clip | `--audio`, `--top`, `--metric {fisher,chordal,euclidean,embedding}`, `--max-seconds` |
| `frad associate` | Ranking plus an optional traced association path | `--audio`, `--top`, `--metric`, `--target`, `--method {geodesic,chordal,euclidean,relaxation}`, `--max-seconds` |
| `frad geometry` | Holonomy, curvature ratio and stability of a concept triple | `--concepts A B C`, `--audio` (optional), `--stability-samples` |
| `frad exp1` | Experiment 1 (geodesic vs flat baseline) | `--dataset {manifest,esc50,speech_commands}`, `--manifest`, `--data-root`, `--limit`, `--name`, `--baseline {euclidean,embedding,chordal}`, `--out`, `--backend {synthetic,clap,qwen_audio}`, `--train-fraction`, `--human-labels`, `--no-latency` |
| `frad fit` | Fit temperature/anchors and persist a serving state | `--manifest`, `--limit`, `--state` |
| `frad benchmark` | Geometry and model-inference latency | `--audio`, `--target`, `--repeats`, `--max-seconds` |
| `frad demo` | Self-contained synthetic demonstration, no downloads | `--config`, `--out` |
| `frad serve` | Start the HTTP service | `--config`, `--state`, `--host`, `--port`, `--log-level` |

Examples:

```bash
frad analyze --config configs/clap.yaml --audio clip.wav --top 5 --json
frad associate --config configs/clap.yaml --audio clip.wav --target barking --method relaxation
frad geometry --config configs/clap.yaml --concepts barking meowing chirping --stability-samples 64
```

`frad exp1 --dataset manifest` requires every `concept_id` in the manifest to exist in the
configured concept vocabulary. The 12-concept demo fixture is not in
`data/concepts/core50.yaml`, so it is run programmatically as shown above.

---

## HTTP API

```bash
frad serve --config configs/default.yaml --host 127.0.0.1 --port 8000
# interactive docs: http://127.0.0.1:8000/docs
```

```bash
curl -s http://127.0.0.1:8000/health

curl -s -X POST http://127.0.0.1:8000/analyze \
  -H 'Content-Type: application/json' \
  -d '{"audio_path": "clip.wav", "top_k": 5, "metric": "fisher"}'

curl -s -X POST http://127.0.0.1:8000/associate \
  -H 'Content-Type: application/json' \
  -d '{"audio_path": "clip.wav", "top_k": 5, "target_concept": "barking", "method": "geodesic"}'

curl -s -X POST http://127.0.0.1:8000/geometry/holonomy \
  -H 'Content-Type: application/json' \
  -d '{"concepts": ["barking", "meowing", "chirping"], "stability_samples": 64}'

# multipart upload (requires the serve extra)
curl -s -X POST http://127.0.0.1:8000/analyze/upload \
  -F "file=@clip.wav" -F "top_k=5" -F "metric=fisher"
```

Errors from the library are returned as HTTP 400 with `{"error": "<class>", "detail": "..."}`;
request-validation failures use FastAPI's 422 format. Every response carries an
`X-Process-Time-Ms` header. Full request/response schemas: [docs/api.md](docs/api.md).

---

## Experiment 1: geodesic association vs a flat baseline

**Protocol (implemented in `src/frad/experiment/exp1.py`).**

1. Split labelled clips per concept, stratified and deterministic: `n_train =
   max(min_train_per_concept, round(train_fraction · n))`, capped at `n − 1`.
2. Fit one temperature (NLL minimisation) and per-concept anchors on the train split;
   the concept prior is the mean train distribution.
3. Evaluate **two co-primary endpoints** against a flat baseline selected by
   `geometry.baseline` (`euclidean` = L2 in probability coordinates by default, or
   `embedding` = cosine in the audio–text embedding space for CLAP):
   **(i) paired distractor trials** — draw a held-out clip, its true concept and `K`
   distractors, shuffle the candidate set, and let each method pick the nearest concept;
   **(ii) full-ranking top-1** — classify each held-out clip against all `C` concepts and
   compare the top-1 correctness of the two metrics.
4. Statistics: an **exact two-sided McNemar test** for each endpoint, a paired percentile
   bootstrap CI for the accuracy difference, per-method accuracy CIs and Cohen's *h*.
   Ranking metrics (top-1, top-3, MRR), calibration diagnostics, directionality, holonomy
   and latency are reported alongside.
5. **Decision rule:** the run is SUPPORTED if **either** co-primary endpoint reaches
   `p < alpha` with a positive Fisher−baseline difference; otherwise it is explicitly
   NOT SUPPORTED at that scale — a valid negative result, not a bug to hide. The two tests
   are not α-corrected for multiplicity; treat the per-endpoint evidence accordingly.

**Why the chordal baseline is not evidence.** The chordal distance
`||√q − √r||₂ = √(2 − 2·BC)` is a monotone function of the Bhattacharyya coefficient, and
so is the Fisher–Rao distance `2·arccos(BC)`. The two therefore induce exactly the same
nearest-anchor ranking; chordal is kept as a diagnostic only. The flat baseline that can
actually disagree is **Euclidean distance in probability coordinates** (not monotone in BC)
or **embedding cosine**. This distinction is enforced in code, tests and the experiment
report.

**Reproduce.**

```bash
frad demo                                          # offline synthetic pipeline check
frad demo --out results/                           # same, with JSON/Markdown/CSV artifacts

# real audio (after ensure_esc50)
PYTHONPATH=src .venv/bin/python scripts/run_real_experiment.py \
    --backend clap --per-class 25 --out results/

# any manifest whose concept ids match the configured vocabulary
frad exp1 --config configs/clap.yaml --dataset manifest \
    --manifest path/to/manifest.jsonl --out results/
```

Artifacts are written as `results/exp1_<backend>_<dataset>_<timestamp>.json`, a Markdown
summary and a per-trial CSV. The runs executed for this repository are recorded in
[docs/results.md](docs/results.md), with the raw JSON under [`results/`](results). Headline
numbers from those runs (Apple M2 Max, 64 GB; one model, one corpus — see the limitations):

| Run | Setting | Fisher–Rao | Flat baseline | Test |
|---|---|---|---|---|
| CLAP / ESC-50 (1250 clips, 50 concepts) | all-class top-1 | **0.926** | 0.852 (embedding cosine) | McNemar p = 6.1 × 10⁻¹³ |
| Qwen2-Audio / ESC-50 subset (180 clips, 30 concepts) | all-class top-1 | 0.778 | 0.722 (Euclidean in *q*) | McNemar p = 0.0625 (not significant; n = 90) |
| Synthetic demo (pipeline fixture, not evidence) | 1 distractor | 0.890 | 0.815 | McNemar p = 2.7 × 10⁻⁴ |

These are first closed-loop results on a single split and a single model each. CLAP supports the
framework strongly at this scale; Qwen is underpowered (n = 90) and returned a consistent but
non-significant effect, reported as a negative result rather than re-run until significant. The
honest caveats (pairwise ceiling, extreme CLAP temperature, near-neutral directionality, Qwen
power) are documented in [results.md](docs/results.md) and
[limitations.md](docs/limitations.md).

---

## Deployment

Fit the manifold once, persist it, then serve it without refitting:

```bash
frad fit --config configs/clap.yaml --manifest labelled.jsonl --state state/clap.npz
frad serve --config configs/clap.yaml --state state/clap.npz --host 127.0.0.1 --port 8000
```

Or via the uvicorn factory (`FRAD_CONFIG` / `FRAD_STATE` environment variables):

```bash
FRAD_CONFIG=configs/clap.yaml FRAD_STATE=state/clap.npz \
  uvicorn "frad.api.app:app_factory" --factory --host 127.0.0.1 --port 8000
```

Docker, systemd, reverse-proxy, hardware and security notes are in
[docs/deployment.md](docs/deployment.md). The service has **no built-in authentication**:
bind it to localhost or place it behind an authenticating, TLS-terminating proxy.

---

## Repository layout

```text
fisher-rao-association/
├── README.md
├── pyproject.toml
├── Makefile, Dockerfile, docker-compose.yml, .dockerignore
├── configs/                  default.yaml, clap.yaml, qwen_audio.yaml
├── data/
│   ├── concepts/core50.yaml  50-concept vocabulary used by all configs
│   └── demo/                 deterministic 12-concept fixture (WAVs gitignored)
├── docs/                     theory, architecture, experiment, API, deployment, backends, limitations, results
├── scripts/
│   ├── make_demo_assets.py   regenerate the demo fixture
│   ├── run_real_experiment.py  CLAP/Qwen Experiment 1 on ESC-50
│   ├── smoke.sh              end-to-end smoke test
│   └── run_all.sh            demo + tests + results directory
├── src/frad/
│   ├── types.py              AudioClip, AssociationPath, HolonomyResult, ConceptScore
│   ├── config.py             typed configuration (pydantic), YAML + env loading
│   ├── errors.py             FradError hierarchy
│   ├── geometry/             simplex.py (closed form), riemannian.py (numerical diagnostics)
│   ├── dynamics.py           natural-gradient (replicator) relaxation
│   ├── models/               concepts, calibration, concept_model, backends/
│   ├── manifold/             space.py (AssociationSpace), observables.py
│   ├── experiment/           exp1.py, metrics.py, benchmark.py, report.py
│   ├── data/                 manifest.py, loaders.py (ESC-50 / Speech Commands), demo.py
│   ├── api/                  FastAPI app, service, schemas
│   └── cli.py                frad command line entry point
├── tests/                    unit + integration tests (no downloads)
└── results/                  run artifacts (mostly gitignored)
```

---

## Testing

```bash
PYTHONPATH=src .venv/bin/python -m pytest -q
make lint          # ruff when installed, compile check otherwise
```

The suite covers closed-form geometry identities (distance symmetry, geodesic length,
exp/log inverses, transport norm preservation, holonomy = spherical excess, chordal ≤ Fisher),
numerical Riemannian validation on three analytic test manifolds (flat `K=0`, sphere `K≈1`,
hyperbolic `K≈−1`), concept/config validation, temperature calibration recovery, the synthetic
backend, dynamics, observables, the association space, the experiment harness, the API and the
CLI. No test downloads model weights; slow/network/model tests are marked.

---

## Limitations

The framework is only as good as the model-induced distribution and its calibration; the
concept vocabulary fixes the coordinate system; Qwen scoring uses one token per concept; all
experiments are single-model and single-sample with limited power; the repository ships no
human-subject study. Curvature `K = 1/4` is a prediction of the Fisher–Rao assumption, and a
negative Experiment 1 result is a genuine negative result. Full discussion:
[docs/limitations.md](docs/limitations.md).

---

## Citation

There is no `CITATION.cff` and no license file in this repository yet. Until a paper or a
license is added, cite the software as:

> FRAD contributors. *FRAD — Fisher–Rao Association Dynamics*, version 1.0.0.

If you use the bundled backends or datasets, cite their primary sources: CLAP
([Wu et al., 2023](https://arxiv.org/abs/2206.04769)), Qwen2-Audio
([Chu et al., 2024](https://arxiv.org/abs/2407.10759)) and ESC-50
([Piczak, 2015](https://doi.org/10.1145/2733373.2806390)). Full references are in
[docs/theory.md](docs/theory.md#14-references).
