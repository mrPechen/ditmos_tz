"""Handler предсказаний: неблокирующий вызов сервиса и сборка HTTP-ответов."""

from __future__ import annotations

from functools import partial

import anyio
import pandas as pd
from fastapi import HTTPException, Request, UploadFile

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

    async def predict_upload(self, upload: UploadFile, strict: bool) -> PredictResponse:
        """
        Прочитать загруженный файл и вернуть ответ предсказаний.

        :param upload: загруженный multipart-файл CSV
        :param strict: отклонять ли вход при drift-порогах
        :return: Pydantic-ответ PredictResponse
        :raises HTTPException: 400/413/422/503 в зависимости от ошибки
        """
        # === ШАГ 1: Чтение байтов уже ограничено ASGI-middleware ===
        payload = await upload.read()
        return await self.predict_payload(payload, strict=strict)

    async def predict_payload(self, payload: bytes, strict: bool) -> PredictResponse:
        """
        Выполнить тяжёлый синхронный инференс вне event loop под семафором.

        :param payload: байты CSV
        :param strict: строгий режим drift-валидации
        :return: Pydantic-ответ PredictResponse
        :raises HTTPException: 400/413/422/503 при ошибках входа или модели
        """
        if self.service.artifact is None:
            raise HTTPException(status_code=503, detail="model artifact is not loaded")

        # === ШАГ 1: Тяжёлый путь в ограниченном пуле потоков ===
        try:
            async with self._semaphore:
                report, pred = await anyio.to_thread.run_sync(
                    partial(
                        self.service.predict_payload_sync,
                        payload,
                        strict=strict,
                        max_rows=self._max_rows,
                    )
                )
        except ModelNotLoadedError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        except PayloadTooLargeError as exc:
            raise HTTPException(status_code=413, detail=str(exc)) from exc

        # === ШАГ 2: Отказ валидации мапим в 400/422 ===
        if pred is None or report.verdict == "rejected":
            if any(e.get("code") == "read_error" for e in report.errors):
                raise HTTPException(status_code=400, detail=report.to_dict())
            raise HTTPException(status_code=422, detail=report.to_dict())

        # === ШАГ 3: Сборка Pydantic-ответа ===
        return self._build_predict_response(report, pred)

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
