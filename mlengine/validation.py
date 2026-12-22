"""Cross-validation utilities built on the common model interface."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
from sklearn.model_selection import KFold, StratifiedKFold

from .errors import TrainingError
from .metrics import MetricSpec, resolve_metric


@dataclass
class CrossValidationResult:
    """Scores from one cross-validation run."""

    metric: str
    scores: list[float] = field(default_factory=list)
    mean_score: float = 0.0
    std_score: float = 0.0
    greater_is_better: bool = True
    n_splits: int = 0
    task: str | None = None
    model_name: str | None = None
    fold_estimators: list[Any] = field(default_factory=list, repr=False)

    @property
    def fold_scores(self) -> list[float]:
        return self.scores

    @property
    def test_scores(self) -> list[float]:
        return self.scores

    @property
    def train_scores(self) -> list[float]:
        return self.scores

    @property
    def mean(self) -> float:
        return self.mean_score

    @property
    def std(self) -> float:
        return self.std_score

    def __getitem__(self, key: str) -> Any:
        aliases = {
            "fold_scores": self.scores,
            "scores": self.scores,
            "test_scores": self.scores,
            "train_scores": self.scores,
            "mean": self.mean_score,
            "mean_score": self.mean_score,
            "std": self.std_score,
            "std_score": self.std_score,
            "metric": self.metric,
            "greater_is_better": self.greater_is_better,
            "n_splits": self.n_splits,
        }
        if key in aliases:
            return aliases[key]
        raise KeyError(key)

    def get(self, key: str, default: Any = None) -> Any:
        try:
            return self[key]
        except KeyError:
            return default

    def keys(self) -> list[str]:
        return list(self.to_dict().keys())

    def to_dict(self) -> dict[str, Any]:
        return {
            "metric": self.metric,
            "scores": [float(s) for s in self.scores],
            "fold_scores": [float(s) for s in self.scores],
            "test_scores": [float(s) for s in self.scores],
            "mean_score": float(self.mean_score),
            "std_score": float(self.std_score),
            "greater_is_better": bool(self.greater_is_better),
            "n_splits": int(self.n_splits),
            "task": self.task,
            "model_name": self.model_name,
        }


def make_cv_splitter(
    task: str,
    y: Any,
    *,
    cv_folds: int = 5,
    random_state: int = 42,
    shuffle: bool = True,
):
    """Create a deterministic KFold / StratifiedKFold splitter."""
    y_arr = np.asarray(y)
    n_samples = len(y_arr)
    if n_samples < 2:
        raise TrainingError("Not enough samples for cross-validation.")
    n_splits = min(int(cv_folds), n_samples)
    if task == "classification":
        classes, counts = np.unique(y_arr, return_counts=True)
        if len(classes) >= 2 and counts.min() >= 2:
            n_splits = min(n_splits, int(counts.min()))
            return StratifiedKFold(
                n_splits=max(2, n_splits),
                shuffle=shuffle,
                random_state=random_state,
            )
    return KFold(
        n_splits=max(2, n_splits), shuffle=shuffle, random_state=random_state
    )


def _take_rows(X: Any, indices: np.ndarray) -> Any:
    if hasattr(X, "iloc"):
        return X.iloc[indices]
    if isinstance(X, np.ndarray):
        return X[indices]
    if isinstance(X, (list, tuple)):
        return [X[int(i)] for i in indices]
    return np.asarray(X)[indices]


def cross_validate_model(
    model: Any,
    X: Any,
    y: Any,
    *,
    task: str | None = None,
    metric: str | Any | None = None,
    scoring: str | Any | None = None,
    cv: int | None = None,
    cv_folds: int = 5,
    random_state: int = 42,
    custom_metrics: Any = None,
    spec: MetricSpec | None = None,
    shuffle: bool = True,
    return_estimators: bool = False,
) -> CrossValidationResult:
    """Evaluate a model with k-fold cross-validation.

    Every fold receives a fresh clone of ``model`` so folds are independent
    and deterministic given the configured random seed.
    """
    if model is None:
        raise TrainingError("No model provided for cross-validation.")
    if scoring is not None and metric is None:
        metric = scoring
    if cv is not None:
        cv_folds = cv
    task = task or getattr(model, "task", None) or "classification"
    if metric is None and spec is None:
        metric = "r2" if task == "regression" else "f1"
    if spec is None:
        spec = resolve_metric(
            metric,
            custom_metrics=custom_metrics,
            task=task,
        )
    y_arr = np.asarray(y)
    if len(y_arr) != len(X):
        raise TrainingError("X and y have mismatched row counts.")
    splitter = make_cv_splitter(
        task,
        y_arr,
        cv_folds=cv_folds,
        random_state=random_state,
        shuffle=shuffle,
    )
    fold_scores: list[float] = []
    estimators: list[Any] = []
    splits = list(splitter.split(np.zeros(len(y_arr)), y_arr))

    for fold_idx, (train_idx, val_idx) in enumerate(splits, start=1):
        X_train = _take_rows(X, train_idx)
        X_val = _take_rows(X, val_idx)
        y_train = y_arr[train_idx]
        y_val = y_arr[val_idx]
        try:
            if hasattr(model, "clone") and callable(getattr(model, "clone")):
                fold_model = model.clone()
            else:
                from sklearn.base import clone as sklearn_clone

                fold_model = sklearn_clone(model)
            fold_model.fit(X_train, y_train)
        except Exception as exc:
            raise TrainingError(
                f"Cross-validation fold {fold_idx} failed during training: {exc}",
                cause=exc,
            ) from exc
        try:
            y_pred = None
            proba = None
            if spec.requires_proba:
                proba = np.asarray(fold_model.predict_proba(X_val))
            else:
                y_pred = np.asarray(fold_model.predict(X_val))
            if y_pred is not None and y_pred.ndim > 1 and spec.name != "roc_auc":
                y_pred = np.ravel(y_pred)
            value = spec.compute(y_val, y_pred, proba=proba)
        except Exception as exc:
            raise TrainingError(
                f"Cross-validation fold {fold_idx} failed while scoring metric "
                f"{spec.name!r}: {exc}",
                cause=exc,
            ) from exc
        if not np.isfinite(value):
            raise TrainingError(
                f"Cross-validation fold {fold_idx} produced a non-finite "
                f"{spec.name!r} score: {value!r}"
            )
        fold_scores.append(float(value))
        if return_estimators:
            estimators.append(fold_model)

    return CrossValidationResult(
        metric=spec.name,
        scores=fold_scores,
        mean_score=float(np.mean(fold_scores)) if fold_scores else 0.0,
        std_score=float(np.std(fold_scores)) if fold_scores else 0.0,
        greater_is_better=bool(spec.greater_is_better),
        n_splits=len(fold_scores),
        task=task,
        model_name=getattr(model, "name", None),
        fold_estimators=estimators,
    )


# Convenient aliases
cross_validate = cross_validate_model


def cross_val_scores(
    model: Any,
    X: Any,
    y: Any,
    **kwargs: Any,
) -> list[float]:
    kwargs.pop("return_estimators", None)
    return cross_validate_model(model, X, y, **kwargs).scores
