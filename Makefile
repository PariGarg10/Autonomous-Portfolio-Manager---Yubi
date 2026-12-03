IMAGE ?= apms:latest
PY ?= python3

.PHONY: run test sim bench local-install local-run clean

## One command: build the pinned image, run the tests, run every scenario, write out/report.html
run:
	docker build -t $(IMAGE) .
	mkdir -p out && chmod 777 out
	docker run --rm -v "$(CURDIR)/out:/app/out" $(IMAGE)

## Tests only (in the container)
test:
	docker build -t $(IMAGE) .
	docker run --rm $(IMAGE) python -m pytest -q

## Scenarios only (in the container)
sim:
	docker build -t $(IMAGE) .
	mkdir -p out && chmod 777 out
	docker run --rm -v "$(CURDIR)/out:/app/out" $(IMAGE) python -m apms run-all --clients data/clients.json --out out

## Multi-seed benchmark (about 2.5 min on 4 cores)
bench:
	docker build -t $(IMAGE) .
	mkdir -p out && chmod 777 out
	docker run --rm -v "$(CURDIR)/out:/app/out" $(IMAGE) python -m apms.bench --seeds 10 --out out/bench.json

## Without Docker
local-install:
	$(PY) -m venv .venv && .venv/bin/pip install --require-hashes --no-deps -r requirements.lock

local-run:
	PYTHONPATH=src .venv/bin/python -m pytest -q && PYTHONPATH=src .venv/bin/python -m apms run-all --clients data/clients.json --out out

clean:
	rm -rf out .pytest_cache .hypothesis
