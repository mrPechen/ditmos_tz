"""Конфигурация FastAPI-сервиса через переменные окружения."""

from __future__ import annotations

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Неизменяемые настройки сервиса инференса."""

    model_config = SettingsConfigDict(
        env_prefix="DITMOS_",
        case_sensitive=False,
        frozen=True,
        extra="ignore",
    )

    artifact_dir: str = "artifacts/model"
    max_upload_bytes: int = 50 * 1024 * 1024
    max_rows: int = 100_000
    max_concurrency: int = 4
