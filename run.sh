#!/usr/bin/env bash
# One command (Linux/macOS): build the pinned image, run every scenario, open out/report.html.
# Falls back to a local hash-pinned venv when Docker is not installed or not running.
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p out
# Docker only if the daemon answers (installed but stopped -> local venv instead).
if command -v docker >/dev/null 2>&1 && docker info >/dev/null 2>&1; then
  chmod 777 out
  docker build -t apms:latest .
  docker run --rm -v "$PWD/out:/app/out" apms:latest "$@"
else
  [ -d .venv ] || { python3 -m venv .venv && .venv/bin/pip install --require-hashes --no-deps -r requirements.lock; }
  PYTHONPATH=src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
    .venv/bin/python -m apms run-all --clients data/clients.json --out out "$@"
fi
echo "Report: out/report.html"
