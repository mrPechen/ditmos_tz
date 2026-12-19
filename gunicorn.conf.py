"""Конфигурация gunicorn для FastAPI-сервиса (uvicorn-worker)."""

from __future__ import annotations

import os

bind = "0.0.0.0:8123"
# Один воркер по умолчанию: модель и артефакт держатся в памяти один раз,
# а конкурентность запросов ограничивается семафором внутри приложения.
workers = int(os.getenv("WEB_CONCURRENCY", "1"))
worker_class = "uvicorn_worker.UvicornWorker"
timeout = 120
graceful_timeout = 30
accesslog = "-"
errorlog = "-"
