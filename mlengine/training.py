"""Model candidate definitions, cross-validation and training."""

from __future__ import annotations

from typing import Any, Callable

import numpy as np
from sklearn.base import clone
from sklearn.ensemble import (
    ExtraTreesClassifier,
    ExtraTreesRegressor,
    HistGradientBoostingClassifier,
    HistGradientBoostingRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.linear_model import LinearRegression, LogisticRegression, Ridge
from sklearn.model_selection import KFold, StratifiedKFold, cross_val_score

from .errors import TrainingError
from .result import TrainerResult

CV_SCORING = {
    "classification": {
        "accuracy": "accuracy",
        "precision": "precision_weighted",
        "recall": "recall_weighted",
        "f1": "f1_weighted",
        "roc_auc": "roc_auc_ovr_weighted",
    },
    "regression": {
        "r2": "r2",
        "rmse": "neg_root_mean_squared_error",
        "mae": "neg_mean_absolute_error",
        "mse": "neg_mean_squared_error",
    },
}


def build_candidate_models(task: str, random_state: int = 42) -> dict[str, Any]:
    """Return the default candidate estimators for a task."""
    if task == "classification":
        return {
            "logistic_regression": LogisticRegression(
                max_iter=2000, random_state=random_state
            ),
            "random_forest": RandomForestClassifier(
                n_estimators=100, random_state=random_state, n_jobs=1
            ),
            "extra_trees": ExtraTreesClassifier(
                n_estimators=100, random_state=random_state, n_jobs=1
            ),
            "gradient_boosting": HistGradientBoostingClassifier(
                random_state=random_state
            ),
        }
    if task == "regression":
        return {
            "ridge": Ridge(random_state=random_state),
            "random_forest": RandomForestRegressor(
                n_estimators=100, random_state=random_state, n_jobs=1
            ),
            "extra_trees": ExtraTreesRegressor(
                n_estimators=100, random_state=random_state, n_jobs=1
            ),
            "gradient_boosting": HistGradientBoostingRegressor(
                random_state=random_state
            ),
        }
    raise TrainingError(f"Unsupported task {task!r} for model training.")


def resolve_candidate_models(
    task: str,
    random_state: int = 42,
    model_names: list[str] | None = None,
    class_weight: str | dict[str, float] | None = None,
) -> dict[str, Any]:
    defaults = build_candidate_models(task, random_state)
    if not model_names:
        selected = defaults
    else:
        selected = {}
        for name in model_names:
            if name not in defaults:
                raise TrainingError(
                    f"Unknown model {name!r} for task {task!r}. "
                    f"Available models: {list(defaults)}."
                )
            selected[name] = defaults[name]
    if class_weight is not None and task == "classification":
        for estimator in selected.values():
            try:
                params = estimator.get_params(deep=False)
            except Exception:
                params = {}
            if "class_weight" in params:
                estimator.set_params(class_weight=class_weight)
    return selected


class ModelTrainer:
    """Selects the best candidate via cross-validation and refits it."""

    def __init__(
        self,
        task: str,
        metric: str,
        cv_folds: int = 5,
        random_state: int = 42,
        model_names: list[str] | None = None,
        class_weight: str | dict[str, float] | None = None,
    ):
        self.task = task
        self.metric = metric
        self.cv_folds = cv_folds
        self.random_state = random_state
        self.model_names = model_names
        self.class_weight = class_weight

    def _cv_splitter(self, y: np.ndarray):
        n_splits = min(self.cv_folds, len(y))
        if self.task == "classification":
            classes, counts = np.unique(y, return_counts=True)
            if len(classes) >= 2 and counts.min() >= 2:
                n_splits = min(n_splits, int(counts.min()))
                return StratifiedKFold(
                    n_splits=max(2, n_splits), shuffle=True, random_state=self.random_state
                )
        return KFold(
            n_splits=max(2, n_splits), shuffle=True, random_state=self.random_state
        )

    def train(self, X_train: np.ndarray, y_train: np.ndarray) -> TrainerResult:
        if len(y_train) < 2:
            raise TrainingError("Not enough training samples to fit a model.")
        if X_train.shape[0] != len(y_train):
            raise TrainingError("X_train and y_train have mismatched row counts.")

        candidates = resolve_candidate_models(
            self.task,
            self.random_state,
            self.model_names,
            class_weight=self.class_weight,
        )
        scoring = CV_SCORING[self.task].get(self.metric)
        if scoring is None:
            raise TrainingError(
                f"Metric {self.metric!r} is not supported for task {self.task!r}."
            )

        splitter = self._cv_splitter(y_train)
        candidate_scores: dict[str, float] = {}
        candidate_errors: dict[str, str] = {}
        best_name: str | None = None
        best_score = -np.inf

        for name, estimator in candidates.items():
            try:
                scores = cross_val_score(
                    clone(estimator),
                    X_train,
                    y_train,
                    cv=splitter,
                    scoring=scoring,
                    error_score="raise",
                )
                mean_score = float(np.mean(scores))
                if not np.isfinite(mean_score):
                    raise ValueError(f"non-finite CV score: {mean_score}")
                candidate_scores[name] = mean_score
                if mean_score > best_score:
                    best_score = mean_score
                    best_name = name
            except Exception as exc:  # candidate-level failure should not kill all
                candidate_errors[name] = f"{type(exc).__name__}: {exc}"

        if best_name is None:
            details = "; ".join(f"{k}: {v}" for k, v in candidate_errors.items())
            raise TrainingError(
                f"All {len(candidates)} candidate models failed during cross-validation. "
                f"{details}"
            )

        try:
            best_model = clone(candidates[best_name])
            best_model.fit(X_train, y_train)
        except Exception as exc:
            raise TrainingError(
                f"Fitting selected model {best_name!r} failed: {exc}", cause=exc
            ) from exc

        return TrainerResult(
            model=best_model,
            model_name=best_name,
            task=self.task,
            best_cv_score=float(best_score),
            candidate_scores=candidate_scores,
            metric=self.metric,
        )


def extract_feature_importance(model: Any, feature_names: list[str]) -> dict[str, float]:
    """Extract sorted feature importance from a fitted estimator when available."""
    importance: np.ndarray | None = None
    if hasattr(model, "feature_importances_"):
        importance = np.asarray(model.feature_importances_, dtype=float)
    elif hasattr(model, "coef_"):
        coef = np.asarray(model.coef_, dtype=float)
        if coef.ndim == 1:
            importance = np.abs(coef)
        else:
            importance = np.abs(coef).mean(axis=0)
    if importance is None:
        return {}
    importance = np.ravel(importance)
    if len(importance) != len(feature_names):
        # Fall back to positional names if model reports a mismatched length.
        feature_names = [f"feature_{i}" for i in range(len(importance))]
    total = float(np.sum(np.abs(importance)))
    if total > 0:
        importance = np.abs(importance) / total
    else:
        importance = np.abs(importance)
    pairs = sorted(
        ((name, float(value)) for name, value in zip(feature_names, importance)),
        key=lambda item: item[1],
        reverse=True,
    )
    return dict(pairs)
