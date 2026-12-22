"""Model evaluation producing structured metrics."""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
)

from .errors import EvaluationError
from .result import Metrics


class ModelEvaluator:
    """Computes consistent metrics for classification and regression."""

    def __init__(self, task: str, primary_metric: str | None = None):
        self.task = task
        self.primary_metric = primary_metric

    def evaluate(self, model: Any, X_test: np.ndarray, y_test: np.ndarray) -> Metrics:
        if model is None:
            raise EvaluationError("No model provided for evaluation.")
        if len(y_test) == 0:
            raise EvaluationError("Test set is empty; cannot evaluate model.")
        try:
            y_pred = np.asarray(model.predict(X_test))
        except Exception as exc:
            raise EvaluationError(f"Model prediction failed: {exc}", cause=exc) from exc

        if len(y_pred) != len(y_test):
            raise EvaluationError(
                f"Prediction length ({len(y_pred)}) does not match test labels ({len(y_test)})."
            )
        if np.asarray(y_pred).ndim > 1:
            y_pred = np.ravel(y_pred)

        try:
            if self.task == "classification":
                metrics = self._classification_metrics(model, X_test, y_test, y_pred)
            elif self.task == "regression":
                metrics = self._regression_metrics(y_test, y_pred)
            else:
                raise EvaluationError(f"Unsupported task {self.task!r}.")
        except EvaluationError:
            raise
        except Exception as exc:
            raise EvaluationError(f"Metric computation failed: {exc}", cause=exc) from exc

        if self.primary_metric and self.primary_metric not in metrics:
            raise EvaluationError(
                f"Configured metric {self.primary_metric!r} was not computed."
            )
        for key, value in metrics.items():
            if not np.isfinite(float(value)):
                raise EvaluationError(f"Metric {key!r} is not finite: {value!r}")
        return metrics

    @staticmethod
    def _classification_metrics(model, X_test, y_test, y_pred) -> Metrics:
        metrics = Metrics(
            accuracy=float(accuracy_score(y_test, y_pred)),
            precision=float(
                precision_score(y_test, y_pred, average="weighted", zero_division=0)
            ),
            recall=float(
                recall_score(y_test, y_pred, average="weighted", zero_division=0)
            ),
            f1=float(f1_score(y_test, y_pred, average="weighted", zero_division=0)),
        )
        # ROC AUC only when there are at least two classes in y_test.
        if len(np.unique(y_test)) >= 2 and hasattr(model, "predict_proba"):
            try:
                proba = model.predict_proba(X_test)
                if proba.ndim == 2 and proba.shape[1] == 2:
                    metrics["roc_auc"] = float(roc_auc_score(y_test, proba[:, 1]))
                else:
                    metrics["roc_auc"] = float(
                        roc_auc_score(
                            y_test, proba, multi_class="ovr", average="weighted"
                        )
                    )
            except Exception:
                pass
        return metrics

    @staticmethod
    def _regression_metrics(y_test, y_pred) -> Metrics:
        mse = float(mean_squared_error(y_test, y_pred))
        return Metrics(
            mse=mse,
            rmse=float(np.sqrt(mse)),
            mae=float(mean_absolute_error(y_test, y_pred)),
            r2=float(r2_score(y_test, y_pred)),
        )
