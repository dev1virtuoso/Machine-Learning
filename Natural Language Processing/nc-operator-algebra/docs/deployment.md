# Deployment

NCALG has three deployment shapes, in increasing order of weight:

1. **Library / CLI** — train and evaluate operator models on a laptop.
2. **HTTP service** — serve a trained algebra model or a Qwen operator head.
3. **Container** — the same service in a reproducible image.

## 1. Install

```bash
git clone <repo> && cd nc-operator-algebra
python -m venv .venv && source .venv/bin/activate
pip install -e ".[all]"          # torch + transformers + fastapi + dev tools
# minimal install (synthetic experiments only):
pip install -e .
```

Requirements: Python 3.10+, PyTorch 2.2+. CPU is enough for every synthetic
experiment; Apple MPS and CUDA are detected automatically by
`ncalg.train.resolve_device`.

## 2. Train and evaluate

```bash
ncalg info                     # algebra catalogue
ncalg tour                     # verify Fourier / Weyl / quaternion identities
ncalg train --config configs/perm_s3_nc.yaml
ncalg eval  --run runs/perm_s3_nc
ncalg sweep --config configs/sweep_perm_s3.yaml --out results/perm_s3
ncalg reproduce                # both headline suites + results/REPORT.md
```

Every run directory is self-describing (`config.json`, `model.pt`,
`metrics.json`, `history.json`) and is a valid `--checkpoint` for the server.

## 3. Serve over HTTP

```bash
ncalg serve --checkpoint results/perm_s3/nc__n128__s0 --host 0.0.0.0 --port 8000
```

Endpoints:

```http
GET /health
GET /v1/info
POST /v1/classify   {"texts": ["(012) (01)"], "top_k": 2}
POST /v1/compose    {"texts": ["(012) (01)", "(01) (012)"]}
```

`/v1/compose` returns the phrase operator (coefficient vector), its norm, and
the relative non-commutativity witness
`||P - P_reversed|| / ||P||`. For a synthetic checkpoint, tokens are
whitespace-separated vocabulary words; unknown tokens are treated as the algebra
identity (neutral).

The server auto-detects a Qwen head checkpoint (`qwen_config.json` + `head.pt`)
and loads the tokenizer from the configured Qwen model instead:

```bash
ncalg qwen-train --out results/qwen_sst2        # produces the Qwen checkpoint
ncalg serve --checkpoint results/qwen_sst2 --device mps
curl -s localhost:8000/v1/classify -H 'content-type: application/json' \
  -d '{"texts":["a wonderfully warm film"],"top_k":2}'
```

## 4. Docker

```bash
docker build -t ncalg:0.1.0 .
docker run --rm ncalg:0.1.0 info
docker run --rm -p 8000:8000 -v "$PWD/results:/app/results" \
  ncalg:0.1.0 serve --checkpoint results/perm_s3/nc__n128__s0 --host 0.0.0.0
```

The image installs CPU PyTorch. For GPU, base on an NVIDIA CUDA image and install
a CUDA wheel of torch instead; the library itself is device-agnostic.

Qwen inside Docker needs either network access at runtime or a pre-populated
cache volume:

```bash
docker run --rm -e HF_HOME=/cache -v "$PWD/.hf-cache:/cache" ...
```

## 5. Reproducibility

- Every experiment is seeded (`torch`, `numpy`, `random`) and the seed is stored
  in `config.json`.
- Sweeps report mean ± standard deviation over seeds.
- The exact commutative ceiling is deterministic and recomputed by the task
  builder; it does not depend on training.
- `ncalg reproduce` writes `results/REPORT.md` with the tables used in the
  documentation.
- The test suite checks the algebra axioms and every theorem used in the paper
  (`pytest tests -q`). CI runs it on Linux and macOS.

## 6. Hardware guidance

| workload | hardware | notes |
| --- | --- | --- |
| synthetic sweeps (all) | laptop CPU | ~126 runs in minutes with 4 threads |
| Qwen2.5-0.5B operator head | 16 GB RAM, MPS or CPU | frozen backbone, ~10k trainable params |
| Qwen2.5-7B operator head | 24 GB+ GPU/CPU | freeze + detach; batch 1–2 |
| serving | 1 CPU core, 512 MB | synthetic models; Qwen head adds backbone memory |
