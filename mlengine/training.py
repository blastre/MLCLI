"""Model selection, cross-validation, hyperparameter optimization and training."""

from __future__ import annotations

from typing import Any, Mapping

import numpy as np

from .errors import TrainingError
from .metrics import MetricSpec, resolve_metric
from .model_interface import BaseModel
from .models import get_model, get_model_info, list_models, model_registry
from .optimization import HyperparameterOptimizer, normalize_strategy
from .reproducibility import set_random_seed
from .result import OptimizationResult, TrainerResult
from .validation import (
    CrossValidationResult,
    cross_val_scores,
    cross_validate,
    cross_validate_model,
    make_cv_splitter,
)

# Kept for backwards compatibility with code importing the original mapping.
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

DEFAULT_CLASSIFICATION_MODELS = (
    "logistic_regression",
    "random_forest",
    "svm",
    "gradient_boosting",
)
DEFAULT_REGRESSION_MODELS = (
    "linear_regression",
    "ridge",
    "random_forest",
    "gradient_boosting",
)


def default_model_names(task: str) -> list[str]:
    if task == "classification":
        return list(DEFAULT_CLASSIFICATION_MODELS)
    if task == "regression":
        return list(DEFAULT_REGRESSION_MODELS)
    raise TrainingError(f"Unsupported task {task!r} for model training.")


def build_candidate_models(
    task: str,
    random_state: int = 42,
    *,
    early_stopping: bool = False,
    early_stopping_rounds: int = 10,
    early_stopping_metric: str | None = None,
    validation_fraction: float = 0.1,
) -> dict[str, BaseModel]:
    """Return the default candidate models (common interface) for a task."""
    if task not in ("classification", "regression"):
        raise TrainingError(f"Unsupported task {task!r} for model training.")
    candidates: dict[str, BaseModel] = {}
    for name in default_model_names(task):
        candidates[name] = get_model(
            name,
            task=task,
            random_state=random_state,
            early_stopping=early_stopping,
            early_stopping_rounds=early_stopping_rounds,
            early_stopping_metric=early_stopping_metric,
            validation_fraction=validation_fraction,
        )
    return candidates


def _looks_like_model_name(key: str) -> bool:
    try:
        model_registry.resolve_name(key)
        return True
    except TrainingError:
        return False


def _split_model_mapping(mapping: Mapping[str, Any] | None) -> tuple[dict[str, Any], dict[str, Any]]:
    """Split ``{model_name: {...}}`` per-model mappings from common mappings."""
    if not mapping:
        return {}, {}
    if not isinstance(mapping, Mapping):
        raise TrainingError("Expected a mapping of parameters.")
    per_model: dict[str, Any] = {}
    common: dict[str, Any] = {}
    for key, value in mapping.items():
        if isinstance(value, Mapping) and _looks_like_model_name(str(key)):
            canonical = get_model_info(str(key)).name
            per_model[canonical] = dict(value)
        else:
            common[str(key)] = value
    return per_model, common


def _canonical_request_names(model_names: list[str] | None) -> list[str]:
    if not model_names:
        return []
    names: list[str] = []
    for name in model_names:
        try:
            canonical = get_model_info(str(name)).name
        except TrainingError:
            # Preserve original name so get_model raises a clear Unknown model error.
            canonical = str(name).strip().lower()
        if canonical not in names:
            names.append(canonical)
    return names


def resolve_candidate_models(
    task: str,
    random_state: int = 42,
    model_names: list[str] | None = None,
    class_weight: str | dict[str, float] | None = None,
    *,
    model_params: Mapping[str, Any] | None = None,
    early_stopping: bool = False,
    early_stopping_rounds: int = 10,
    early_stopping_metric: str | None = None,
    validation_fraction: float = 0.1,
    **params: Any,
) -> dict[str, BaseModel]:
    """Resolve selected model names into configured BaseModel instances."""
    if task not in ("classification", "regression"):
        raise TrainingError(f"Unsupported task {task!r} for model training.")
    if model_names:
        requested = list(model_names)
    else:
        requested = default_model_names(task)

    selected: dict[str, BaseModel] = {}
    for requested_name in requested:
        model = get_model(
            requested_name,
            task=task,
            random_state=random_state,
            early_stopping=early_stopping,
            early_stopping_rounds=early_stopping_rounds,
            early_stopping_metric=early_stopping_metric,
            validation_fraction=validation_fraction,
        )
        selected[model.name] = model

    per_model_params, common_params = _split_model_mapping(model_params)

    # Track whether each common parameter is supported by at least one model.
    common_supported: dict[str, bool] = {key: False for key in common_params}
    for name, model in selected.items():
        if name in per_model_params:
            explicit = per_model_params[name]
            try:
                model.set_params(**explicit)
            except Exception as exc:
                raise TrainingError(
                    f"Invalid hyperparameters for model {name!r}: {exc}",
                    cause=exc,
                ) from exc
        elif common_params:
            valid = {}
            try:
                model_param_names = set(model.get_params(deep=False))
            except Exception:
                model_param_names = set()
            for key, value in common_params.items():
                if key in model_param_names:
                    valid[key] = value
                    common_supported[key] = True
            if valid:
                try:
                    model.set_params(**valid)
                except Exception as exc:
                    raise TrainingError(
                        f"Invalid hyperparameters for model {name!r}: {exc}",
                        cause=exc,
                    ) from exc
            elif len(selected) == 1:
                # Single model: report the invalid key rather than silently ignoring it.
                try:
                    model.set_params(**common_params)
                except Exception as exc:
                    raise TrainingError(
                        f"Invalid hyperparameters for model {name!r}: {exc}",
                        cause=exc,
                    ) from exc

    if common_params and len(selected) > 1:
        unsupported = [key for key, ok in common_supported.items() if not ok]
        if unsupported:
            raise TrainingError(
                f"Hyperparameter(s) {unsupported} are not supported by any selected model."
            )

    if class_weight is not None and task == "classification":
        for name, model in selected.items():
            try:
                param_names = set(model.get_params(deep=False))
            except Exception:
                param_names = set()
            if "class_weight" in param_names:
                try:
                    model.set_params(class_weight=class_weight)
                except Exception:
                    pass
    return selected


class ModelTrainer:
    """Selects the best model/hyperparameters via cross-validation and refits."""

    def __init__(
        self,
        task: str,
        metric: str | Any,
        cv_folds: int = 5,
        random_state: int = 42,
        model_names: list[str] | None = None,
        class_weight: str | dict[str, float] | None = None,
        model_params: Mapping[str, Any] | None = None,
        param_grid: Mapping[str, Any] | None = None,
        hpo_strategy: str = "none",
        hpo_iterations: int = 10,
        early_stopping: bool = False,
        early_stopping_rounds: int = 10,
        early_stopping_metric: str | None = None,
        early_stopping_validation_fraction: float = 0.1,
        custom_metrics: Any = None,
        cv_shuffle: bool = True,
        **options: Any,
    ):
        self.task = task
        self.metric = metric
        self.cv_folds = cv_folds
        self.random_state = random_state
        self.model_names = model_names
        self.class_weight = class_weight
        # Accept common aliases for direct API callers.
        hyperparameters = options.pop("hyperparameters", None)
        if hyperparameters is not None:
            model_params = {**(hyperparameters or {}), **(model_params or {})}
        model_params = options.pop("model_hyperparameters", model_params)
        hyperparameter_grid = options.pop("hyperparameter_grid", None)
        if hyperparameter_grid is not None:
            param_grid = hyperparameter_grid
        param_grid = options.pop("param_grid", param_grid)
        optimization_strategy = options.pop("optimization_strategy", None)
        if optimization_strategy is None:
            optimization_strategy = options.pop("optimization", None)
        if optimization_strategy is None:
            optimization_strategy = options.pop("hpo_method", None)
        if optimization_strategy is not None:
            hpo_strategy = optimization_strategy
        n_iter_alias = options.pop("optimization_iterations", None)
        if n_iter_alias is None:
            n_iter_alias = options.pop("n_iter", None)
        if n_iter_alias is not None:
            hpo_iterations = n_iter_alias
        patience_alias = options.pop("patience", None)
        if patience_alias is None:
            patience_alias = options.pop("early_stopping_patience", None)
        if patience_alias is not None:
            early_stopping_rounds = patience_alias
        if options:
            unknown = ", ".join(sorted(options))
            raise TypeError(f"Unexpected ModelTrainer option(s): {unknown}")

        self.model_params = model_params
        self.param_grid = param_grid
        self.hpo_strategy = normalize_strategy(hpo_strategy)
        # Supplying a search grid is an implicit request for grid search unless
        # a strategy was explicitly configured.
        if self.param_grid and self.hpo_strategy == "none":
            self.hpo_strategy = "grid"
        self.hpo_iterations = int(hpo_iterations)
        if self.hpo_iterations < 1:
            raise TrainingError("hpo_iterations must be a positive integer.")
        self.early_stopping = bool(early_stopping)
        self.early_stopping_rounds = int(early_stopping_rounds)
        if early_stopping_metric is not None:
            if (
                not isinstance(early_stopping_metric, str)
                or not early_stopping_metric.strip()
            ):
                raise TrainingError(
                    "early_stopping_metric must be a non-empty string or None."
                )
            self.early_stopping_metric = early_stopping_metric.strip().lower()
            if self.early_stopping_metric not in ("loss", "val_loss", "deviance"):
                try:
                    if self.task in ("classification", "regression"):
                        resolve_metric(
                            self.early_stopping_metric,
                            custom_metrics=custom_metrics,
                            task=self.task,
                        )
                except Exception as exc:
                    raise TrainingError(
                        f"Invalid early_stopping_metric "
                        f"{early_stopping_metric!r}: {exc}",
                        cause=exc,
                    ) from exc
        else:
            self.early_stopping_metric = None
        self.early_stopping_validation_fraction = float(
            early_stopping_validation_fraction
        )
        self.custom_metrics = custom_metrics
        self.cv_shuffle = bool(cv_shuffle)

    def _cv_splitter(self, y: np.ndarray):
        return make_cv_splitter(
            self.task,
            y,
            cv_folds=self.cv_folds,
            random_state=self.random_state,
            shuffle=self.cv_shuffle,
        )

    def _grid_for_model(
        self,
        model: BaseModel,
        per_model_grid: Mapping[str, Mapping[str, Any]],
        common_grid: Mapping[str, Any],
        single_candidate: bool,
    ) -> dict[str, Any]:
        if model.name in per_model_grid:
            return dict(per_model_grid[model.name])
        if not common_grid:
            return {}
        if single_candidate:
            return dict(common_grid)
        try:
            valid_names = set(model.get_params(deep=False))
        except Exception:
            valid_names = set()
        filtered = {
            key: value for key, value in common_grid.items() if key in valid_names
        }
        return filtered

    def train(self, X_train: np.ndarray, y_train: np.ndarray) -> TrainerResult:
        if len(y_train) < 2:
            raise TrainingError("Not enough training samples to fit a model.")
        if len(X_train) != len(y_train):
            raise TrainingError("X_train and y_train have mismatched row counts.")
        set_random_seed(self.random_state)

        try:
            metric_spec: MetricSpec = resolve_metric(
                self.metric,
                custom_metrics=self.custom_metrics,
                task=self.task,
                default="r2" if self.task == "regression" else "f1",
            )
        except Exception as exc:
            raise TrainingError(
                f"Metric {self.metric!r} is not supported for task {self.task!r}: {exc}",
                cause=exc,
            ) from exc

        candidates = resolve_candidate_models(
            self.task,
            self.random_state,
            self.model_names,
            class_weight=self.class_weight,
            model_params=self.model_params,
            early_stopping=self.early_stopping,
            early_stopping_rounds=self.early_stopping_rounds,
            early_stopping_metric=self.early_stopping_metric,
            validation_fraction=self.early_stopping_validation_fraction,
        )

        per_model_grid, common_grid = _split_model_mapping(self.param_grid)
        single_candidate = len(candidates) == 1

        candidate_scores: dict[str, float] = {}
        candidate_errors: dict[str, str] = {}
        candidate_cv: dict[str, dict[str, Any]] = {}
        candidate_folds: dict[str, list[float]] = {}
        optimization_results: dict[str, OptimizationResult] = {}

        best_name: str | None = None
        best_score: float | None = None
        best_model: BaseModel | None = None
        best_params: dict[str, Any] = {}
        best_optimization: OptimizationResult | None = None

        optimizer = HyperparameterOptimizer(
            strategy=self.hpo_strategy,
            n_iter=self.hpo_iterations,
            random_state=self.random_state,
            cv_folds=self.cv_folds,
            task=self.task,
            metric=metric_spec,
            custom_metrics=self.custom_metrics,
            shuffle=self.cv_shuffle,
        )

        for name, estimator in candidates.items():
            try:
                grid = self._grid_for_model(
                    estimator, per_model_grid, common_grid, single_candidate
                )
                if self.hpo_strategy == "none":
                    grid_for_search = {}
                else:
                    grid_for_search = grid
                optimization = optimizer.optimize(
                    estimator,
                    X_train,
                    y_train,
                    grid_for_search,
                    model_name=name,
                )
                score = float(optimization.best_score)
                if not np.isfinite(score):
                    raise ValueError(f"non-finite CV score: {score}")
                best_trial = None
                for trial in optimization.trials:
                    if trial.get("error") is None and trial.get("score") is not None:
                        if best_trial is None:
                            best_trial = trial
                        else:
                            if metric_spec.greater_is_better:
                                if trial["score"] > best_trial["score"]:
                                    best_trial = trial
                            else:
                                if trial["score"] < best_trial["score"]:
                                    best_trial = trial
                candidate_scores[name] = score
                candidate_folds[name] = (
                    list(best_trial["fold_scores"]) if best_trial else []
                )
                candidate_cv[name] = {
                    "mean_score": score,
                    "std_score": (
                        best_trial["std_score"] if best_trial else None
                    ),
                    "scores": list(candidate_folds[name]),
                    "params": dict(optimization.best_params),
                    "n_trials": optimization.n_trials,
                    "metric": metric_spec.name,
                }
                optimization_results[name] = optimization
                if best_score is None or (
                    score > best_score
                    if metric_spec.greater_is_better
                    else score < best_score
                ):
                    best_score = score
                    best_name = name
                    best_model = estimator
                    best_params = dict(optimization.best_params)
                    best_optimization = optimization
            except Exception as exc:  # candidate-level failure should not kill all
                candidate_errors[name] = f"{type(exc).__name__}: {exc}"

        if best_name is None or best_model is None:
            details = "; ".join(f"{k}: {v}" for k, v in candidate_errors.items())
            raise TrainingError(
                f"All {len(candidates)} candidate models failed during cross-validation. "
                f"{details}"
            )

        try:
            final_model = best_model.clone()
            if best_params:
                final_model.set_params(**best_params)
            final_model.fit(X_train, y_train)
        except Exception as exc:
            if isinstance(exc, TrainingError):
                raise TrainingError(
                    f"Fitting selected model {best_name!r} failed: {exc}", cause=exc
                ) from exc
            raise TrainingError(
                f"Fitting selected model {best_name!r} failed: {exc}", cause=exc
            ) from exc

        early_stopping_info = dict(
            getattr(final_model, "early_stopping_info_", {}) or {}
        )
        training_history = getattr(final_model, "training_history_", None)
        if training_history:
            early_stopping_info.setdefault("history", training_history)

        return TrainerResult(
            model=final_model,
            model_name=best_name,
            task=self.task,
            best_cv_score=float(best_score) if best_score is not None else None,
            candidate_scores=candidate_scores,
            metric=metric_spec.name,
            best_params=best_params,
            cv_results=candidate_cv,
            cv_scores=candidate_folds,
            optimization_result=best_optimization,
            early_stopping=early_stopping_info,
            model_category=getattr(final_model, "category", None),
            backend=getattr(final_model, "backend", None),
            metric_greater_is_better=bool(metric_spec.greater_is_better),
        )


def extract_feature_importance(model: Any, feature_names: list[str]) -> dict[str, float]:
    """Extract sorted feature importance from a fitted model when available."""
    if isinstance(model, BaseModel):
        return model.feature_importance(feature_names)
    if hasattr(model, "feature_importance") and callable(model.feature_importance):
        try:
            result = model.feature_importance(feature_names)
            if isinstance(result, dict):
                return result
        except Exception:
            pass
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


__all__ = [
    "CV_SCORING",
    "DEFAULT_CLASSIFICATION_MODELS",
    "DEFAULT_REGRESSION_MODELS",
    "ModelTrainer",
    "build_candidate_models",
    "resolve_candidate_models",
    "extract_feature_importance",
    "default_model_names",
    "cross_validate",
    "cross_validate_model",
    "cross_val_scores",
    "CrossValidationResult",
]
