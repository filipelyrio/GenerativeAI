FROM python:3.12-slim AS build
WORKDIR /app
RUN apt-get update && apt-get install -y --no-install-recommends build-essential
RUN --mount=type=secret,id=ca,target=/tmp/ca.pem if [ -f /tmp/ca.pem ]; then export PIP_CERT=/tmp/ca.pem; fi; pip install --no-cache-dir uv==0.13.9
COPY build.env pyproject.toml uv.lock ./
RUN --mount=type=secret,id=ca,target=/tmp/ca.pem if [ -f /tmp/ca.pem ]; then export SSL_CERT_FILE=/tmp/ca.pem; fi; . ./build.env && uv sync --no-cache --locked --no-dev --no-install-project
FROM python:3.12-slim
WORKDIR /app
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/*
COPY --from=build /app/.venv .venv
COPY --chown=65534:65534 src src
COPY --chown=65534:65534 configs configs
COPY --chown=65534:65534 scripts scripts
ENV PATH="/app/.venv/bin:$PATH" PYTHONPATH=/app/src OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
USER 65534
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=60s --retries=3 \
  CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=3)"]
CMD ["uvicorn","rag_system.api:app","--host","0.0.0.0","--port","8000"]
