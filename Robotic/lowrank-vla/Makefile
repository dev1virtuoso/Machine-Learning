PY ?= python
CONFIG ?= configs/quick_cpu.yaml
CKPT ?= runs/pretrain/best.pt

.PHONY: help install test test-fast pretrain sweep analyze quickstart preview clean fmt

help:
	@echo "make install    install the package in editable mode"
	@echo "make test       run the test suite"
	@echo "make quickstart pre-train, sweep, analyse (≈40 min on a laptop)"
	@echo "make pretrain   source-embodiment pre-training"
	@echo "make sweep      the (r_p, r_l) frontier"
	@echo "make analyze    figures + report"
	@echo "make clean      remove runs/, results/ and caches"

install:
	$(PY) -m pip install -e ".[dev]"

test:
	$(PY) -m pytest -q

test-fast:
	$(PY) -m pytest -q -k "not smoke"

pretrain:
	$(PY) -m lowrank_vla.cli pretrain --config $(CONFIG) --out runs/pretrain

sweep:
	$(PY) -m lowrank_vla.cli sweep --config $(CONFIG) --ckpt $(CKPT) --out runs/sweep --scope head+blocks

analyze:
	$(PY) -m lowrank_vla.cli analyze --config $(CONFIG) --sweep runs/sweep --ckpt $(CKPT) --out results

quickstart: pretrain sweep analyze

preview:
	$(PY) -m lowrank_vla.cli preview --config $(CONFIG) --out results/preview.png

clean:
	rm -rf runs results/*.png results/*.json results/*.md data/*.npz .pytest_cache
