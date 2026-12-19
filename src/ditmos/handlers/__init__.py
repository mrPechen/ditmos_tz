"""Слой оркестрации FastAPI: handler-классы и Depends-фабрики."""

from ditmos.handlers.prediction_handler import (
    PredictionHandler,
    get_prediction_handler,
)

__all__ = ["PredictionHandler", "get_prediction_handler"]
