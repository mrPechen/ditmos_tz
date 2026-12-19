# ==========================
# Builder stage
# ==========================
FROM python:3.12-slim AS builder

WORKDIR /app

# Для сборки Python-зависимостей (если понадобится колёса без wheel).
RUN apt-get update && apt-get install -y --no-install-recommends \
    gcc \
    libc6-dev \
    && rm -rf /var/lib/apt/lists/*

# uv для воспроизводимой установки по uv.lock.
RUN pip install --no-cache-dir uv

COPY pyproject.toml uv.lock README.md ./
COPY src ./src

# Только production-зависимости; lock-файл фиксирован.
RUN uv sync --frozen --no-dev


# ==========================
# Runtime stage
# ==========================
FROM python:3.12-slim AS runtime

WORKDIR /app

# libgomp нужен бинарнику LightGBM.
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

COPY --from=builder /app/.venv /app/.venv
COPY --from=builder /app/src /app/src
COPY pyproject.toml uv.lock README.md gunicorn.conf.py ./

ENV PATH="/app/.venv/bin:$PATH"
ENV PYTHONUNBUFFERED=1
ENV DITMOS_ARTIFACT_DIR="/app/artifacts/model"

EXPOSE 8123

CMD ["gunicorn", "ditmos.api:app", "-c", "gunicorn.conf.py"]
