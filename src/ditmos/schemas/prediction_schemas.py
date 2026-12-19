"""Схемы ответов и служебных эндпоинтов FastAPI."""

from __future__ import annotations

from typing import Any

from ditmos.schemas.base import CamelSchema


class PredictionItem(CamelSchema):
    """Одна строка предсказания по устройству."""

    id: str
    score: float
    alert: int


class ValidationReportSchema(CamelSchema):
    """Структурированный отчёт валидации входного среза."""

    errors: list[dict[str, Any]]
    warnings: list[dict[str, Any]]
    metrics: dict[str, Any]
    verdict: str
    triggered_conditions: list[dict[str, Any]]


class PredictResponse(CamelSchema):
    """Ответ эндпоинта POST /predict."""

    predictions: list[PredictionItem]
    validation_report: ValidationReportSchema


class HealthResponse(CamelSchema):
    """Ответ GET /health."""

    status: str
    model_loaded: bool


class PolicyEvaluationSchema(CamelSchema):
    """Метрики политики алертов на evaluation-блоке."""

    n_rows: int
    alert_count: int
    alert_share: float
    recall: float | None = None
    precision: float | None = None
    positive_rate: float | None = None


class PolicyMetricsSchema(CamelSchema):
    """Сохранённая политика и её валидационные метрики."""

    type: str
    budget: str
    evaluation: PolicyEvaluationSchema | None = None


class ModelInfoResponse(CamelSchema):
    """Ответ GET /model-info."""

    schema_version: str
    required_columns: list[str]
    feature_columns: list[str]
    policy: dict[str, Any]
    policy_metrics: PolicyMetricsSchema
