# Reproducible image: base pinned by digest, every Python dependency pinned by hash.
FROM python:3.12.12-slim-bookworm@sha256:593bd06efe90efa80dc4eee3948be7c0fde4134606dd40d8dd8dbcade98e669c

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PYTHONPATH=/app/src \
    OMP_NUM_THREADS=1 \
    OPENBLAS_NUM_THREADS=1

WORKDIR /app
COPY requirements.lock .
RUN pip install --require-hashes --no-deps -r requirements.lock

COPY pyproject.toml ./
COPY src ./src
COPY tests ./tests
COPY data ./data

RUN useradd --create-home --uid 10001 apms && mkdir -p /app/out && chown -R apms /app
USER apms

# Default: test suite, then every scenario on the sample book; non-zero exit if any invariant fails.
CMD ["sh", "-c", "python -m pytest -q && python -m apms run-all --clients data/clients.json --out out"]
