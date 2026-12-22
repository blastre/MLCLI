"""Model evaluation producing structured metrics, including custom metrics."""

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
from .metrics import (
    MetricSpec,
    normalize_custom_metrics,
    resolve_metric,
)
from .result import Metrics


class ModelEvaluator:
    """Computes consistent metrics for classification and regression."""

    def __init__(
        self,
        task: str,
        primary_metric: str | Any | None = None,
        custom_metrics: Any = None,
    ):
        self.task = task
        self.primary_metric = primary_metric
        self.custom_metrics = normalize_custom_metrics(custom_metrics, task=task)

    def _proba(self, model: Any, X_test: np.ndarray):
        if not hasattr(model, "predict_proba"):
            return None
        try:
            proba = model.predict_proba(X_test)
        except Exception:
            return None
        if proba is None:
            return None
        return np.asarray(proba)

    def _get_proba_strict(self, model: Any, X_test: np.ndarray) -> np.ndarray:
        proba = self._proba(model, X_test)
        if proba is None:
            raise EvaluationError(
                f"Model {type(model).__name__} does not support predict_proba "
                "required by the selected metric."
            )
        return proba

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

        # Apply configured custom metrics.
        for name, spec in self.custom_metrics.items():
            try:
                proba = (
                    self._get_proba_strict(model, X_test)
                    if spec.requires_proba
                    else None
                )
                metrics[name] = spec.compute(
                    y_test, y_pred, proba=proba
                )
            except EvaluationError:
                raise
            except Exception as exc:
                raise EvaluationError(
                    f"Custom metric {name!r} failed: {exc}", cause=exc
                ) from exc

        primary_name: str | None = None
        if self.primary_metric is not None:
            try:
                primary_spec: MetricSpec = resolve_metric(
                    self.primary_metric,
                    custom_metrics=self.custom_metrics,
                    task=self.task,
                )
            except Exception as exc:
                raise EvaluationError(
                    f"Configured metric {self.primary_metric!r} could not be resolved: {exc}",
                    cause=exc,
                ) from exc
            primary_name = primary_spec.name
            if primary_name not in metrics:
                try:
                    proba = (
                        self._get_proba_strict(model, X_test)
                        if primary_spec.requires_proba
                        else None
                    )
                    metrics[primary_name] = primary_spec.compute(
                        y_test, y_pred, proba=proba
                    )
                except Exception as exc:
                    raise EvaluationError(
                        f"Configured metric {primary_name!r} was not computed: {exc}",
                        cause=exc,
                    ) from exc

        if primary_name is not None and primary_name not in metrics:
            raise EvaluationError(
                f"Configured metric {primary_name!r} was not computed."
            )
        for key, value in metrics.items():
            try:
                numeric = float(value)
            except Exception as exc:
                raise EvaluationError(
                    f"Metric {key!r} did not return a numeric value: {value!r}",
                    cause=exc,
                ) from exc
            if not np.isfinite(numeric):
                raise EvaluationError(f"Metric {key!r} is not finite: {value!r}")
            metrics[key] = numeric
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
                proba = np.asarray(proba)
                if proba.ndim == 2 and proba.shape[1] == 2:
                    metrics["roc_auc"] = float(roc_auc_score(y_test, proba[:, 1]))
                elif proba.ndim == 2 and proba.shape[1] > 2:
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


def evaluate_model(
    model: Any,
    X_test: Any,
    y_test: Any,
    task: str,
    metric: str | Any | None = None,
    custom_metrics: Any = None,
) -> Metrics:
    """Convenience wrapper around :class:`ModelEvaluator`."""
    return ModelEvaluator(
        task=task, primary_metric=metric, custom_metrics=custom_metrics
    ).evaluate(model, X_test, y_test)
