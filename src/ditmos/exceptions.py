"""Бизнес-исключения сервиса инференса."""

from __future__ import annotations


class DomainError(Exception):
    """Базовое доменное исключение сервиса."""


class ModelNotLoadedError(DomainError):
    """Модель недоступна для инференса."""

    def __init__(self, message: str = "model artifact is not loaded") -> None:
        super().__init__(message)


class PayloadTooLargeError(DomainError):
    """Превышен лимит размера тела или числа строк."""

    def __init__(self, message: str = "payload too large") -> None:
        super().__init__(message)
