# syntax=docker/dockerfile:1.7
# =============================================================================
# BI RAG Agent :: application image
#
# Multi-stage so the runtime layer carries no compiler toolchain. Wheels are
# built in the builder and the venv is copied in wholesale, which keeps rebuilds
# fast (dependency layer is cached until requirements.txt actually changes).
# =============================================================================

# ---------- builder ----------------------------------------------------------
FROM python:3.12-slim AS builder

ENV PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PIP_NO_CACHE_DIR=1 \
    PYTHONDONTWRITEBYTECODE=1

RUN apt-get update \
 && apt-get install --no-install-recommends -y build-essential \
 && rm -rf /var/lib/apt/lists/*

RUN python -m venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"

WORKDIR /build

# Dependencies first so the layer caches across source-only changes.
COPY requirements.txt .
RUN pip install --upgrade pip && pip install -r requirements.txt

# Application code (no dev dependencies in the runtime image).
COPY app ./app
COPY sql ./sql
RUN pip install --no-deps .

# ---------- runtime ----------------------------------------------------------
FROM python:3.12-slim AS runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PATH="/opt/venv/bin:$PATH" \
    ENVIRONMENT=docker \
    LOG_FORMAT=json

RUN apt-get update \
 && apt-get install --no-install-recommends -y curl \
 && rm -rf /var/lib/apt/lists/* \
 && useradd --create-home --uid 10001 appuser

COPY --from=builder /opt/venv /opt/venv

WORKDIR /srv
COPY --from=builder /build/sql ./sql
COPY --from=builder /build/app ./app

# The service does not write to its own filesystem; eval reports go to stdout.
RUN chown -R appuser:appuser /srv
USER appuser

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
    CMD curl -fsS http://localhost:8000/api/v1/health/live || exit 1

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
