"""Inference helpers built on top of the fitted pipeline components."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from .errors import PredictionError


def coerce_prediction_input(data: Any) -> pd.DataFrame:
    """Convert a path, DataFrame, dict or list of records into a DataFrame."""
    if isinstance(data, pd.DataFrame):
        return data.copy()
    if isinstance(data, (str,)):
        try:
            return pd.read_csv(data)
        except FileNotFoundError as exc:
            raise PredictionError(f"Input file not found: {data}", cause=exc) from exc
        except Exception as exc:
            raise PredictionError(f"Could not read input CSV {data}: {exc}", cause=exc) from exc
    if isinstance(data, dict):
        try:
            return pd.DataFrame(data)
        except Exception as exc:
            raise PredictionError(f"Could not convert dict to DataFrame: {exc}", cause=exc) from exc
    if isinstance(data, (list, tuple)):
        try:
            return pd.DataFrame(list(data))
        except Exception as exc:
            raise PredictionError(f"Could not convert records to DataFrame: {exc}", cause=exc) from exc
    raise PredictionError(
        f"Unsupported prediction input type {type(data).__name__}. "
        "Expected DataFrame, CSV path, dict or list of records."
    )


class Predictor:
    """Runs inference with a fitted preprocessor and model."""

    def __init__(self, model: Any, preprocessor: Any, label_encoder: Any = None, task: str = "classification"):
        if model is None or preprocessor is None:
            raise PredictionError("Predictor requires fitted model and preprocessor.")
        self.model = model
        self.preprocessor = preprocessor
        self.label_encoder = label_encoder
        self.task = task

    def _prepare(self, data: Any) -> pd.DataFrame:
        frame = coerce_prediction_input(data)
        if frame.empty:
            raise PredictionError("Prediction input is empty.")
        expected = getattr(self.preprocessor, "feature_names_in_", list(frame.columns))
        # Allow the target column to be present; it is simply ignored.
        missing = [col for col in expected if col not in frame.columns]
        if missing:
            raise PredictionError(
                f"Prediction input is missing required columns: {missing}. "
                f"Expected columns: {expected}."
            )
        return frame.loc[:, expected]

    def predict(self, data: Any) -> np.ndarray:
        frame = self._prepare(data)
        try:
            transformed = self.preprocessor.transform(frame)
            predictions = np.asarray(self.model.predict(transformed))
        except PredictionError:
            raise
        except Exception as exc:
            raise PredictionError(f"Prediction failed: {exc}", cause=exc) from exc
        if self.label_encoder is not None and self.task == "classification":
            try:
                predictions = self.label_encoder.inverse_transform(
                    predictions.astype(int)
                )
            except Exception as exc:
                raise PredictionError(
                    f"Failed to decode predicted labels: {exc}", cause=exc
                ) from exc
        return predictions

    def predict_proba(self, data: Any) -> pd.DataFrame:
        if not hasattr(self.model, "predict_proba"):
            raise PredictionError(
                f"Model {type(self.model).__name__} does not support predict_proba."
            )
        frame = self._prepare(data)
        try:
            transformed = self.preprocessor.transform(frame)
            proba = np.asarray(self.model.predict_proba(transformed))
        except Exception as exc:
            raise PredictionError(f"Probability prediction failed: {exc}", cause=exc) from exc
        classes = getattr(self.model, "classes_", np.arange(proba.shape[1]))
        if self.label_encoder is not None:
            try:
                classes = self.label_encoder.inverse_transform(
                    np.asarray(classes).astype(int)
                )
            except Exception:
                pass
        return pd.DataFrame(proba, columns=[str(c) for c in classes])
