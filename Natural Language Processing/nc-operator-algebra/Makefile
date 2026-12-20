.PHONY: install install-all test lint fmt tour info reproduce sweep serve docker-build clean

PY ?= python
PIP ?= $(PY) -m pip

install:
	$(PIP) install -e .

install-all:
	$(PIP) install -e ".[all]"

test:
	$(PY) -m pytest tests -q

lint:
	$(PY) -m ruff check src tests

fmt:
	$(PY) -m ruff format src tests

tour:
	$(PY) -m ncalg tour

info:
	$(PY) -m ncalg info

reproduce:
	$(PY) -m ncalg reproduce

sweep:
	$(PY) -m ncalg sweep --config configs/sweep_perm_s3.yaml --out results/perm_s3

serve:
	$(PY) -m ncalg serve --checkpoint runs/perm_s3_nc --port 8000

docker-build:
	docker build -t ncalg:0.1.0 .

clean:
	rm -rf runs results .pytest_cache .ruff_cache build dist *.egg-info
