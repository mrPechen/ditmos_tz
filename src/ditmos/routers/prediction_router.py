"""Тонкие FastAPI-роуты: только Depends и вызов handler-а."""

from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, Depends, File, Request, Response, UploadFile

from ditmos.handlers.prediction_handler import get_prediction_handler
from ditmos.handlers import PredictionHandler
from ditmos.schemas.prediction_schemas import (
    HealthResponse,
    ModelInfoResponse,
    PredictResponse,
)

router = APIRouter()

HandlerDep = Annotated[PredictionHandler, Depends(get_prediction_handler)]


@router.get("/health", response_model=HealthResponse)
async def health(request: Request) -> HealthResponse:
    """Liveness/readiness: сервис отвечает даже без загруженной модели."""
    service = getattr(request.app.state, "prediction_service", None)
    loaded = service is not None and service.artifact is not None
    return HealthResponse(status="ok", model_loaded=loaded)


@router.get("/model-info", response_model=ModelInfoResponse)
async def model_info(handler: HandlerDep) -> ModelInfoResponse:
    """Информация о версии схемы, признаках, политике и её метриках."""
    return await handler.model_info()


@router.post("/predict", response_model=PredictResponse)
async def predict(
    handler: HandlerDep,
    file: UploadFile = File(...),
    strict: bool = False,
) -> Response:
    """Принять CSV T+1 и вернуть предсказания с отчётом валидации."""
    return await handler.predict_upload(upload=file, strict=strict)
