"""Точка входа FastAPI: lifespan, middleware и подключение роутеров."""

from __future__ import annotations

from contextlib import asynccontextmanager
from typing import AsyncIterator

import anyio
from fastapi import FastAPI

from ditmos.artifact import load_artifact
from ditmos.config import Settings
from ditmos.middleware import BodySizeLimitMiddleware
from ditmos.routers import router
from ditmos.services.prediction_service import PredictionService


def create_app(
    settings: Settings | None = None,
    service: PredictionService | None = None,
) -> FastAPI:
    """
    Собрать FastAPI-приложение с загрузкой артефакта в lifespan.

    :param settings: настройки сервиса (по умолчанию из окружения)
    :param service: опционально готовый сервис (для тестов/внедрения)
    :return: экземпляр FastAPI
    """
    cfg = settings or Settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        # === ШАГ 1: Загрузка модели (сервис стартует даже при её отсутствии) ===
        app.state.settings = cfg
        if service is not None:
            app.state.prediction_service = service
        else:
            artifact = None
            try:
                artifact = load_artifact(cfg.artifact_dir)
            except Exception:
                artifact = None
            app.state.prediction_service = PredictionService(artifact)
        # === ШАГ 2: Ограничение параллелизма тяжёлых запросов ===
        app.state.semaphore = anyio.Semaphore(max(1, int(cfg.max_concurrency)))
        yield
        app.state.prediction_service = None

    app = FastAPI(
        title="ditmos device risk scoring",
        version="0.1.0",
        lifespan=lifespan,
    )
    # Лимит тела проверяется на уровне ASGI до multipart-парсинга.
    app.add_middleware(BodySizeLimitMiddleware, max_bytes=cfg.max_upload_bytes)
    app.include_router(router)
    return app


app = create_app()
