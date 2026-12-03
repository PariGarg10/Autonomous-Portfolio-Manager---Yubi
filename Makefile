IMAGE ?= apms:latest
PY ?= python3

.PHONY: run real fetch-real test bench ablation scale capacity lint local-install local-run clean

## One command: build the pinned image, run every scenario, write out/report.html
run:
	docker build -t $(IMAGE) .
	mkdir -p out && chmod 777 out
	docker run --rm -v "$(CURDIR)/out:/app/out" $(IMAGE)

## Real ETF prices: 2020-21 (COVID crash) and 2022-23 (rate shock), out/real/report.html
real:
	docker build -t $(IMAGE) .
	mkdir -p out && chmod 777 out
	docker run --rm -v "$(CURDIR)/out:/app/out" $(IMAGE) python -m apms run-real --out out/real

## Re-download data/real/prices.csv from Yahoo Finance (needs network; the repo ships the file)
fetch-real:
	PYTHONPATH=src $(PY) -m apms.fetch_real --out data/real/prices.csv

## Tests only (in the container)
test:
	docker build -t $(IMAGE) .
	docker run --rm $(IMAGE) python -m pytest -q

## Multi-seed benchmark (about 2.5 min on 4 cores)
bench:
	docker build -t $(IMAGE) .
	mkdir -p out && chmod 777 out
	docker run --rm -v "$(CURDIR)/out:/app/out" $(IMAGE) python -m apms.bench --seeds 10 --out out/bench.json

## Ablation study: switch off one agent at a time (about 3 min on 4 cores)
ablation:
	docker build -t $(IMAGE) .
	mkdir -p out && chmod 777 out
	docker run --rm -v "$(CURDIR)/out:/app/out" $(IMAGE) python -m apms.ablation --seeds 10 --out out/ablation.json

## Throughput: 50 vs 500 clients, single process vs sharded
scale:
	docker build -t $(IMAGE) .
	mkdir -p out && chmod 777 out
	docker run --rm -v "$(CURDIR)/out:/app/out" $(IMAGE) python -m apms.scale --out out/scale.json

## Capacity: the same strategy with the firm 1x/10x/100x/1000x bigger (impact, liquidity limits)
capacity:
	docker build -t $(IMAGE) .
	mkdir -p out && chmod 777 out
	docker run --rm -v "$(CURDIR)/out:/app/out" $(IMAGE) python -m apms.capacity --out out/capacity.json

lint:
	ruff check src tests

## Without Docker
local-install:
	$(PY) -m venv .venv && .venv/bin/pip install --require-hashes --no-deps -r requirements.lock

local-run:
	PYTHONPATH=src .venv/bin/python -m pytest -q && PYTHONPATH=src .venv/bin/python -m apms run-all --clients data/clients.json --out out

clean:
	rm -rf out .pytest_cache .hypothesis
