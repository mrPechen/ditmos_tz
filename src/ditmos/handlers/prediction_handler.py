"""Handler предсказаний: неблокирующий вызов сервиса и сборка HTTP-ответов."""

from __future__ import annotations

from dataclasses import dataclass
from functools import partial
from typing import Any

import anyio
import pandas as pd
from fastapi import HTTPException, Request, Response, UploadFile

from ditmos.exceptions import ModelNotLoadedError, PayloadTooLargeError
from ditmos.schemas.prediction_schemas import (
    ModelInfoResponse,
    PolicyEvaluationSchema,
    PolicyMetricsSchema,
    PredictionItem,
    PredictResponse,
    ValidationReportSchema,
)
from ditmos.services.prediction_service import PredictionService
from ditmos.validation import ValidationReport


@dataclass(frozen=True)
class RejectedPayload:
    """Результат синхронной обработки: отказ валидации с HTTP-кодом и отчётом."""

    status_code: int
    report: dict[str, Any]


@dataclass(frozen=True)
class PreparedJson:
    """Заранее сериализованный в worker JSON-ответ для отдачи без нагрузки на event loop."""

    body: bytes


class PredictionHandler:
    """Оркестратор инференса: ограничивает параллелизм и мапит ошибки в HTTP."""

    def __init__(
        self,
        service: PredictionService,
        semaphore: anyio.Semaphore,
        max_rows: int,
    ) -> None:
        self.service: PredictionService = service
        self._semaphore: anyio.Semaphore = semaphore
        self._max_rows: int = max_rows

    async def predict_upload(self, upload: UploadFile, strict: bool) -> Response:
        """
        Прочитать загруженный файл и вернуть уже сериализованный JSON-ответ.

        :param upload: загруженный multipart-файл CSV
        :param strict: отклонять ли вход при drift-порогах
        :return: готовый FastAPI Response с JSON
        :raises HTTPException: 400/413/422/503 в зависимости от ошибки
        """
        # === ШАГ 1: Чтение байтов уже ограничено ASGI-middleware ===
        payload = await upload.read()
        return await self.predict_payload(payload, strict=strict)

    async def predict_payload(self, payload: bytes, strict: bool) -> Response:
        """
        Выполнить тяжёлый путь (инференс, сборка и сериализация ответа) в worker-пуле.

        :param payload: байты CSV
        :param strict: строгий режим drift-валидации
        :return: готовый Response с JSON
        :raises HTTPException: 400/413/422/503 при ошибках входа или модели
        """
        if self.service.artifact is None:
            raise HTTPException(status_code=503, detail="model artifact is not loaded")

        # === ШАГ 1: Весь синхронный путь, включая сериализацию ответа, в пуле потоков ===
        try:
            async with self._semaphore:
                outcome = await anyio.to_thread.run_sync(
                    partial(self._process_payload_sync, payload, strict=strict)
                )
        except ModelNotLoadedError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        except PayloadTooLargeError as exc:
            raise HTTPException(status_code=413, detail=str(exc)) from exc

        # === ШАГ 2: Отказ валидации мапим в 400/422 ===
        if isinstance(outcome, RejectedPayload):
            raise HTTPException(status_code=outcome.status_code, detail=outcome.report)

        # === ШАГ 3: Отдаём заранее подготовленные байты без тяжёлой работы на loop ===
        return Response(
            content=outcome.body,
            media_type="application/json",
            status_code=200,
        )

    def _process_payload_sync(
        self, payload: bytes, strict: bool
    ) -> PreparedJson | RejectedPayload:
        """Синхронно выполнить инференс и подготовить/сериализовать HTTP-ответ в worker."""
        report, pred = self.service.predict_payload_sync(
            payload,
            strict=strict,
            max_rows=self._max_rows,
        )
        if pred is None or report.verdict == "rejected":
            status_code = (
                400
                if any(e.get("code") == "read_error" for e in report.errors)
                else 422
            )
            return RejectedPayload(status_code=status_code, report=report.to_dict())
        response = self._build_predict_response(report, pred)
        return PreparedJson(
            body=response.model_dump_json(by_alias=True).encode("utf-8")
        )

    async def model_info(self) -> ModelInfoResponse:
        """
        Вернуть информацию о модели и политике.

        :return: Pydantic-ответ ModelInfoResponse
        :raises HTTPException: 503 если артефакт не загружен
        """
        if self.service.artifact is None:
            raise HTTPException(status_code=503, detail="model artifact is not loaded")
        data = self.service.model_info_data()
        policy_metrics_raw = data.get("policy_metrics", {}) or {}
        evaluation_raw = policy_metrics_raw.get("evaluation")
        policy_metrics = PolicyMetricsSchema(
            type=str(policy_metrics_raw.get("type", data["policy"].get("type", ""))),
            budget=str(
                policy_metrics_raw.get("budget", data["policy"].get("budget", ""))
            ),
            evaluation=(
                PolicyEvaluationSchema.model_validate(evaluation_raw)
                if isinstance(evaluation_raw, dict)
                else None
            ),
        )
        return ModelInfoResponse(
            schema_version=data["schema_version"],
            required_columns=data["required_columns"],
            feature_columns=data["feature_columns"],
            policy=data["policy"],
            policy_metrics=policy_metrics,
        )

    def _build_predict_response(
        self,
        report: ValidationReport,
        pred: pd.DataFrame,
    ) -> PredictResponse:
        """Собрать Pydantic-ответ из отчёта валидации и таблицы предсказаний."""
        items = [
            PredictionItem(id=str(row.id), score=float(row.score), alert=int(row.alert))
            for row in pred.itertuples(index=False)
        ]
        report_payload = report.to_dict()
        report_schema = ValidationReportSchema.model_validate(report_payload)
        return PredictResponse(predictions=items, validation_report=report_schema)


def get_prediction_handler(request: Request) -> PredictionHandler:
    """Depends-фабрика: собрать handler из состояния приложения."""
    return PredictionHandler(
        service=request.app.state.prediction_service,
        semaphore=request.app.state.semaphore,
        max_rows=request.app.state.settings.max_rows,
    )
