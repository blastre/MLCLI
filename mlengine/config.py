"""Single experiment configuration object for the MLCLI engine."""

from __future__ import annotations

import copy
from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Any, Callable, Sequence

from .errors import ConfigurationError, TrainingError
from .metrics import (
    CLASSIFICATION_METRICS,
    REGRESSION_METRICS,
    normalize_custom_metrics,
    resolve_metric,
)

VALID_TASKS = ("classification", "regression", "auto")
VALID_HPO_STRATEGIES = ("none", "grid", "random")


@dataclass
class ExperimentConfig:
    """All settings required to run one experiment.

    Parameters
    ----------
    task:
        ``"classification"``, ``"regression"`` or ``"auto"`` (infer from target).
    dataset:
        Path to a CSV file or the name of a managed dataset
        (``"customer_churn"`` or ``"customer_churn@v2"``).
    target:
        Name of the target column.
    dataset_version:
        Optional version of a managed dataset to use. Ignored for plain
        file paths (and rejected when the dataset is an existing file).
    test_size:
        Fraction of rows reserved for testing (0 < test_size < 1).
    metric:
        Optimization / reported metric. Defaults to ``"f1"`` for classification
        and ``"r2"`` for regression.
    cv_folds:
        Number of cross-validation folds used for model selection.
    random_state:
        Seed for splitting and model training.
    output_dir:
        Directory where the fitted artifact is saved (if ``save_model``).
    save_model:
        Whether to persist the fitted pipeline with joblib.
    log_file:
        Optional path for structured JSON-lines logs. ``None`` disables file logs.
    log_level:
        Logging level name for the engine logger.
    """

    task: str
    dataset: str
    target: str
    test_size: float = 0.2
    metric: str | Callable[..., float] | None = None
    cv_folds: int = 5
    random_state: int = 42
    seed: int | None = None
    random_seed: int | None = None
    cv_shuffle: bool = True
    output_dir: str = "saved_models"
    save_model: bool = True
    dataset_version: int | None = None
    # Preprocessing options
    numeric_strategy: str = "mean"
    categorical_strategy: str = "most_frequent"
    scale_numeric: bool = True
    extract_date_features: bool = True
    text_features: bool = False
    max_text_features: int = 100
    # Missing value / encoding / scaling
    categorical_encoding: str = "onehot"
    numeric_scaler: str = "standard"
    # Duplicate handling
    duplicate_strategy: str = "drop"
    # Outlier detection and handling
    outlier_method: str = "iqr"
    outlier_action: str = "detect"
    outlier_threshold: float | None = None
    # Feature selection
    feature_selection: str = "none"
    feature_selection_k: int | None = None
    feature_selection_threshold: float = 0.0
    # Class imbalance handling
    imbalance_strategy: str = "none"
    # Additional feature engineering
    date_cyclical_features: bool = False
    interaction_features: bool = False
    text_vectorizer: str = "count"
    # Model selection options
    model_names: Sequence[str] | None = None
    model: str | None = None
    models: Sequence[str] | None = None
    model_params: dict[str, Any] | None = None
    hyperparameters: dict[str, Any] | None = None
    param_grid: dict[str, Any] | None = None
    hyperparameter_grid: dict[str, Any] | None = None
    # Hyperparameter optimization
    hpo_strategy: str = "none"
    optimization: str | None = None
    optimization_strategy: str | None = None
    hpo_iterations: int = 10
    optimization_iterations: int | None = None
    # Early stopping
    early_stopping: bool = False
    early_stopping_rounds: int = 10
    early_stopping_patience: int | None = None
    patience: int | None = None
    early_stopping_metric: str | None = None
    early_stopping_validation_fraction: float = 0.1
    # Custom evaluation metrics
    custom_metrics: dict[str, Any] | list[Any] | Any | None = None
    # Observability
    log_file: str | None = "mlcli_logs/mlcli.log"
    log_level: str = "INFO"
    extra: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not isinstance(self.task, str) or self.task.lower() not in VALID_TASKS:
            raise ConfigurationError(
                f"Invalid task {self.task!r}. Expected one of {VALID_TASKS}."
            )
        self.task = self.task.lower()

        if not isinstance(self.dataset, (str, Path)) or not str(self.dataset).strip():
            raise ConfigurationError("dataset must be a non-empty path to a CSV file.")
        self.dataset = str(self.dataset)

        if not isinstance(self.target, str) or not self.target.strip():
            raise ConfigurationError("target must be a non-empty column name.")
        self.target = self.target

        if isinstance(self.test_size, bool) or not isinstance(self.test_size, (int, float)):
            raise ConfigurationError("test_size must be a float between 0 and 1.")
        if not 0 < float(self.test_size) < 1:
            raise ConfigurationError(
                f"test_size must be strictly between 0 and 1, got {self.test_size}."
            )
        self.test_size = float(self.test_size)

        if isinstance(self.cv_folds, bool) or not isinstance(self.cv_folds, int) or self.cv_folds < 2:
            raise ConfigurationError(
                f"cv_folds must be an integer >= 2, got {self.cv_folds!r}."
            )

        if isinstance(self.random_state, bool) or not isinstance(self.random_state, int):
            raise ConfigurationError("random_state must be an integer.")

        explicit_seeds = []
        for source_name in ("seed", "random_seed"):
            value = getattr(self, source_name)
            if value is not None:
                if isinstance(value, bool) or not isinstance(value, int):
                    raise ConfigurationError(f"{source_name} must be an integer.")
                explicit_seeds.append(value)
        if explicit_seeds:
            if len(set(explicit_seeds)) > 1:
                raise ConfigurationError("seed and random_seed must match when both are set.")
            explicit_seed = explicit_seeds[0]
            # Default random_state is 42; an explicit seed overrides it unless
            # random_state was also explicitly changed to a different value.
            if self.random_state != 42 and self.random_state != explicit_seed:
                raise ConfigurationError(
                    "random_state conflicts with seed/random_seed; set only one."
                )
            self.random_state = explicit_seed

        if not isinstance(self.cv_shuffle, bool):
            raise ConfigurationError("cv_shuffle must be a boolean.")

        # Custom metrics are validated and normalized for metric resolution,
        # while the user-facing configuration keeps the original declaration.
        custom_metric_specs = normalize_custom_metrics(
            self.custom_metrics,
            task=self.task if self.task in ("classification", "regression") else None,
        )
        self._custom_metric_specs = custom_metric_specs

        if self.metric is not None:
            if isinstance(self.metric, str):
                if not self.metric.strip():
                    raise ConfigurationError("metric must be a non-empty string or None.")
                self.metric = self.metric.lower()
                try:
                    resolve_metric(
                        self.metric,
                        custom_metrics=custom_metric_specs,
                        task=self.task if self.task in ("classification", "regression") else None,
                    )
                except Exception as exc:
                    raise ConfigurationError(str(exc)) from exc
            elif not callable(self.metric):
                raise ConfigurationError(
                    "metric must be a non-empty string, a callable, or None."
                )
            else:
                try:
                    resolve_metric(
                        self.metric,
                        custom_metrics=custom_metric_specs,
                        task=self.task if self.task in ("classification", "regression") else None,
                    )
                except Exception as exc:
                    raise ConfigurationError(str(exc)) from exc

        if not isinstance(self.numeric_strategy, str):
            raise ConfigurationError("numeric_strategy must be a string.")
        self.numeric_strategy = self.numeric_strategy.strip().lower()
        if self.numeric_strategy not in ("mean", "median", "most_frequent", "constant"):
            raise ConfigurationError(
                "numeric_strategy must be one of 'mean', 'median', "
                "'most_frequent' or 'constant'."
            )
        if not isinstance(self.categorical_strategy, str):
            raise ConfigurationError("categorical_strategy must be a string.")
        self.categorical_strategy = self.categorical_strategy.strip().lower()
        if self.categorical_strategy not in ("most_frequent", "constant"):
            raise ConfigurationError(
                "categorical_strategy must be 'most_frequent' or 'constant'."
            )
        if not isinstance(self.scale_numeric, bool):
            raise ConfigurationError("scale_numeric must be a boolean.")
        if not isinstance(self.categorical_encoding, str):
            raise ConfigurationError("categorical_encoding must be a string.")
        self.categorical_encoding = self.categorical_encoding.strip().lower()
        if self.categorical_encoding not in ("onehot", "ordinal"):
            raise ConfigurationError(
                "categorical_encoding must be 'onehot' or 'ordinal'."
            )
        if not isinstance(self.numeric_scaler, str):
            raise ConfigurationError("numeric_scaler must be a string.")
        self.numeric_scaler = self.numeric_scaler.strip().lower()
        if self.numeric_scaler not in ("standard", "minmax", "robust", "none"):
            raise ConfigurationError(
                "numeric_scaler must be one of 'standard', 'minmax', 'robust' or 'none'."
            )
        if not isinstance(self.duplicate_strategy, str):
            raise ConfigurationError("duplicate_strategy must be a string.")
        self.duplicate_strategy = self.duplicate_strategy.strip().lower()
        if self.duplicate_strategy not in ("drop", "keep"):
            raise ConfigurationError(
                "duplicate_strategy must be 'drop' or 'keep'."
            )
        if not isinstance(self.outlier_method, str):
            raise ConfigurationError("outlier_method must be a string.")
        self.outlier_method = self.outlier_method.strip().lower()
        if self.outlier_method not in ("none", "iqr", "zscore"):
            raise ConfigurationError(
                "outlier_method must be one of 'none', 'iqr' or 'zscore'."
            )
        if not isinstance(self.outlier_action, str):
            raise ConfigurationError("outlier_action must be a string.")
        self.outlier_action = self.outlier_action.strip().lower()
        if self.outlier_action == "cap":
            self.outlier_action = "clip"
        if self.outlier_action not in ("detect", "clip", "none"):
            raise ConfigurationError(
                "outlier_action must be one of 'detect', 'clip' or 'none'."
            )
        if self.outlier_threshold is not None:
            if isinstance(self.outlier_threshold, bool) or not isinstance(
                self.outlier_threshold, (int, float)
            ):
                raise ConfigurationError("outlier_threshold must be a positive number or None.")
            if float(self.outlier_threshold) <= 0:
                raise ConfigurationError("outlier_threshold must be greater than 0.")
            self.outlier_threshold = float(self.outlier_threshold)
        if not isinstance(self.feature_selection, str):
            raise ConfigurationError("feature_selection must be a string.")
        self.feature_selection = self.feature_selection.strip().lower()
        if self.feature_selection not in (
            "none",
            "variance",
            "univariate",
            "mutual_info",
        ):
            raise ConfigurationError(
                "feature_selection must be one of 'none', 'variance', "
                "'univariate' or 'mutual_info'."
            )
        if self.feature_selection_k is not None:
            if isinstance(self.feature_selection_k, str) and self.feature_selection_k.strip().lower() == "all":
                self.feature_selection_k = None
            elif (
                isinstance(self.feature_selection_k, bool)
                or not isinstance(self.feature_selection_k, int)
                or self.feature_selection_k < 1
            ):
                raise ConfigurationError(
                    "feature_selection_k must be a positive integer or None."
                )
        if isinstance(self.feature_selection_threshold, bool) or not isinstance(
            self.feature_selection_threshold, (int, float)
        ):
            raise ConfigurationError("feature_selection_threshold must be a number.")
        if float(self.feature_selection_threshold) < 0:
            raise ConfigurationError("feature_selection_threshold cannot be negative.")
        self.feature_selection_threshold = float(self.feature_selection_threshold)
        if not isinstance(self.imbalance_strategy, str):
            raise ConfigurationError("imbalance_strategy must be a string.")
        strategy = self.imbalance_strategy.strip().lower()
        aliases = {
            "random_oversample": "oversample",
            "oversampling": "oversample",
            "random_undersample": "undersample",
            "undersampling": "undersample",
            "balanced": "class_weight",
        }
        strategy = aliases.get(strategy, strategy)
        if strategy not in ("none", "class_weight", "oversample", "undersample", "smote"):
            raise ConfigurationError(
                "imbalance_strategy must be one of 'none', 'class_weight', "
                "'oversample', 'undersample' or 'smote'."
            )
        self.imbalance_strategy = strategy
        if not isinstance(self.date_cyclical_features, bool):
            raise ConfigurationError("date_cyclical_features must be a boolean.")
        if not isinstance(self.interaction_features, bool):
            raise ConfigurationError("interaction_features must be a boolean.")
        if not isinstance(self.text_vectorizer, str):
            raise ConfigurationError("text_vectorizer must be a string.")
        self.text_vectorizer = self.text_vectorizer.strip().lower()
        if self.text_vectorizer not in ("count", "tfidf"):
            raise ConfigurationError("text_vectorizer must be 'count' or 'tfidf'.")
        if not isinstance(self.extract_date_features, bool):
            raise ConfigurationError("extract_date_features must be a boolean.")
        if not isinstance(self.text_features, bool):
            raise ConfigurationError("text_features must be a boolean.")
        if isinstance(self.max_text_features, bool) or not isinstance(self.max_text_features, int) or self.max_text_features < 1:
            raise ConfigurationError("max_text_features must be a positive integer.")
        if not isinstance(self.save_model, bool):
            raise ConfigurationError("save_model must be a boolean.")

        if self.dataset_version is not None:
            if (
                isinstance(self.dataset_version, bool)
                or not isinstance(self.dataset_version, int)
                or self.dataset_version < 1
            ):
                raise ConfigurationError(
                    "dataset_version must be a positive integer or None."
                )

        if self.model is not None:
            if not isinstance(self.model, str) or not self.model.strip():
                raise ConfigurationError("model must be a non-empty model name or None.")
            if self.model_names is None:
                self.model_names = [self.model]
        if self.models is not None and self.model_names is None:
            self.model_names = self.models
        if self.model_names is not None:
            if isinstance(self.model_names, str):
                self.model_names = [self.model_names]
            else:
                self.model_names = list(self.model_names)
            if not self.model_names:
                raise ConfigurationError("model_names cannot be an empty list.")
            normalized_names = []
            try:
                from .models import model_registry
            except Exception:  # pragma: no cover - defensive against import cycles
                model_registry = None
            for name in self.model_names:
                if not isinstance(name, str) or not name.strip():
                    raise ConfigurationError("model_names must contain non-empty strings.")
                key = name.strip().lower()
                if model_registry is not None:
                    try:
                        model_registry.resolve_name(key)
                    except TrainingError as exc:
                        raise ConfigurationError(str(exc)) from exc
                normalized_names.append(key)
            self.model_names = normalized_names

        if self.model_params is not None and not isinstance(self.model_params, dict):
            raise ConfigurationError("model_params must be a dictionary or None.")
        if self.hyperparameters is not None and not isinstance(self.hyperparameters, dict):
            raise ConfigurationError("hyperparameters must be a dictionary or None.")
        if self.hyperparameters or self.model_params:
            merged: dict[str, Any] = {}
            if self.hyperparameters:
                merged.update(self.hyperparameters)
            if self.model_params:
                merged.update(self.model_params)
            self.model_params = merged

        if self.param_grid is not None and not isinstance(self.param_grid, dict):
            raise ConfigurationError("param_grid must be a dictionary or None.")
        if self.hyperparameter_grid is not None and not isinstance(
            self.hyperparameter_grid, dict
        ):
            raise ConfigurationError("hyperparameter_grid must be a dictionary or None.")
        if self.hyperparameter_grid or self.param_grid:
            merged_grid: dict[str, Any] = {}
            if self.hyperparameter_grid:
                merged_grid.update(self.hyperparameter_grid)
            if self.param_grid:
                merged_grid.update(self.param_grid)
            self.param_grid = merged_grid

        strategy_value: Any = self.hpo_strategy
        if self.optimization is not None:
            strategy_value = self.optimization
        if self.optimization_strategy is not None:
            strategy_value = self.optimization_strategy
        if not isinstance(strategy_value, str) or not strategy_value.strip():
            raise ConfigurationError(
                "hpo_strategy must be one of 'none', 'grid' or 'random'."
            )
        try:
            from .optimization import normalize_strategy

            self.hpo_strategy = normalize_strategy(strategy_value)
        except TrainingError as exc:
            raise ConfigurationError(str(exc)) from exc
        if self.param_grid and self.hpo_strategy == "none":
            # A supplied grid is an implicit request for grid search.
            self.hpo_strategy = "grid"

        if self.optimization_iterations is not None:
            self.hpo_iterations = self.optimization_iterations
        if (
            isinstance(self.hpo_iterations, bool)
            or not isinstance(self.hpo_iterations, int)
            or self.hpo_iterations < 1
        ):
            raise ConfigurationError("hpo_iterations must be a positive integer.")

        if not isinstance(self.early_stopping, bool):
            raise ConfigurationError("early_stopping must be a boolean.")
        if self.early_stopping_patience is not None:
            self.early_stopping_rounds = self.early_stopping_patience
        if self.patience is not None:
            self.early_stopping_rounds = self.patience
        if (
            isinstance(self.early_stopping_rounds, bool)
            or not isinstance(self.early_stopping_rounds, int)
            or self.early_stopping_rounds < 1
        ):
            raise ConfigurationError("early_stopping_rounds must be a positive integer.")
        if self.early_stopping_metric is not None:
            if (
                not isinstance(self.early_stopping_metric, str)
                or not self.early_stopping_metric.strip()
            ):
                raise ConfigurationError(
                    "early_stopping_metric must be a non-empty string or None."
                )
            self.early_stopping_metric = self.early_stopping_metric.strip().lower()
            if self.early_stopping_metric not in ("loss", "val_loss", "deviance"):
                try:
                    resolve_metric(
                        self.early_stopping_metric,
                        custom_metrics=custom_metric_specs,
                        task=self.task if self.task in ("classification", "regression") else None,
                    )
                except Exception as exc:
                    raise ConfigurationError(
                        f"Unknown early_stopping_metric "
                        f"{self.early_stopping_metric!r}: {exc}"
                    ) from exc
        if isinstance(self.early_stopping_validation_fraction, bool) or not isinstance(
            self.early_stopping_validation_fraction, (int, float)
        ):
            raise ConfigurationError(
                "early_stopping_validation_fraction must be a number between 0 and 1."
            )
        if not 0 < float(self.early_stopping_validation_fraction) < 1:
            raise ConfigurationError(
                "early_stopping_validation_fraction must be strictly between 0 and 1."
            )
        self.early_stopping_validation_fraction = float(
            self.early_stopping_validation_fraction
        )

        self.log_level = str(self.log_level).upper()
        if self.log_level not in ("DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"):
            raise ConfigurationError(f"Invalid log_level {self.log_level!r}.")

        if self.task != "auto" and self.metric is not None:
            if isinstance(self.metric, str):
                allowed = (
                    CLASSIFICATION_METRICS
                    if self.task == "classification"
                    else REGRESSION_METRICS
                )
                if (
                    self.metric not in allowed
                    and self.metric not in custom_metric_specs
                ):
                    raise ConfigurationError(
                        f"Metric {self.metric!r} is not valid for task {self.task!r}. "
                        f"Use one of {allowed}."
                    )

    @property
    def resolved_metric(self) -> str | Callable[..., float] | None:
        """Metric used when ``metric`` is not explicitly configured.

        Returns ``None`` for ``task="auto"`` without an explicit metric; the
        pipeline resolves it once the task is known.
        """
        if self.metric is not None:
            return self.metric
        if self.task == "regression":
            return "r2"
        if self.task == "classification":
            return "f1"
        return None

    @property
    def custom_metric_specs(self) -> dict[str, Any]:
        """Normalized custom metric specifications (name -> MetricSpec)."""
        specs = getattr(self, "_custom_metric_specs", None)
        if specs is None:
            specs = normalize_custom_metrics(
                self.custom_metrics,
                task=self.task if self.task in ("classification", "regression") else None,
            )
            self._custom_metric_specs = specs
        return specs

    def to_dict(self) -> dict[str, Any]:
        data: dict[str, Any] = {}
        for config_field in fields(self):
            value = getattr(self, config_field.name)
            try:
                value = copy.deepcopy(value)
            except Exception:
                pass
            data[config_field.name] = value
        return data
