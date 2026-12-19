"""Сервис предсказаний: синхронное тяжёлое ядро, вызываемое из пула потоков."""

from __future__ import annotations

from typing import Any

import pandas as pd

from ditmos.artifact import ModelArtifact
from ditmos.exceptions import ModelNotLoadedError, PayloadTooLargeError
from ditmos.io import RowsLimitExceeded
from ditmos.predict import predict_source
from ditmos.validation import ValidationReport


class PredictionService:
    """Оркеструет применение артефакта модели к входному payload без HTTP-деталей."""

    def __init__(self, artifact: ModelArtifact | None) -> None:
        self.artifact: ModelArtifact | None = artifact

    def predict_payload_sync(
        self,
        payload: bytes,
        *,
        strict: bool,
        max_rows: int | None = None,
    ) -> tuple[ValidationReport, pd.DataFrame | None]:
        """
        Разобрать и проскорить CSV-байты синхронно (вызывается из worker-пула).

        :param payload: байты CSV-среза T+1
        :param strict: отклонять ли вход при превышении drift-порогов
        :param max_rows: максимальное число строк или None
        :return: отчёт валидации и таблица предсказаний либо None при отказе
        :raises ModelNotLoadedError: если артефакт модели не загружен
        :raises PayloadTooLargeError: если превышен лимит числа строк
        """
        if self.artifact is None:
            raise ModelNotLoadedError()
        try:
            return predict_source(
                payload,
                self.artifact,
                strict=strict,
                max_rows=max_rows,
            )
        except RowsLimitExceeded as exc:
            raise PayloadTooLargeError(str(exc)) from exc

    def model_info_data(self) -> dict[str, Any]:
        """
        Собрать данные для /model-info из загруженного артефакта.

        :return: словарь для Pydantic-схемы ModelInfoResponse
        :raises ModelNotLoadedError: если артефакт модели не загружен
        """
        if self.artifact is None:
            raise ModelNotLoadedError()
        artifact = self.artifact
        return {
            "schema_version": str(artifact.schema.get("schema_version", "")),
            "required_columns": list(artifact.schema.get("required_columns", [])),
            "feature_columns": list(artifact.schema.get("feature_columns", [])),
            "policy": dict(artifact.policy),
            "policy_metrics": dict(artifact.metrics.get("policy", {})),
        }
