"""Single experiment configuration object for the MLCLI engine."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Sequence

from .errors import ConfigurationError

VALID_TASKS = ("classification", "regression", "auto")
CLASSIFICATION_METRICS = ("accuracy", "precision", "recall", "f1", "roc_auc")
REGRESSION_METRICS = ("r2", "rmse", "mae", "mse")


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
    metric: str | None = None
    cv_folds: int = 5
    random_state: int = 42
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
    # Model selection options
    model_names: Sequence[str] | None = None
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

        if self.metric is not None:
            if not isinstance(self.metric, str) or not self.metric.strip():
                raise ConfigurationError("metric must be a non-empty string or None.")
            self.metric = self.metric.lower()
            if self.metric not in CLASSIFICATION_METRICS + REGRESSION_METRICS:
                raise ConfigurationError(
                    f"Unknown metric {self.metric!r}. Supported metrics: "
                    f"{CLASSIFICATION_METRICS + REGRESSION_METRICS}."
                )

        if not isinstance(self.scale_numeric, bool):
            raise ConfigurationError("scale_numeric must be a boolean.")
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

        if self.model_names is not None:
            if isinstance(self.model_names, str):
                self.model_names = [self.model_names]
            else:
                self.model_names = list(self.model_names)
            if not self.model_names:
                raise ConfigurationError("model_names cannot be an empty list.")

        self.log_level = str(self.log_level).upper()
        if self.log_level not in ("DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"):
            raise ConfigurationError(f"Invalid log_level {self.log_level!r}.")

        if self.task != "auto" and self.metric is not None:
            allowed = (
                CLASSIFICATION_METRICS if self.task == "classification" else REGRESSION_METRICS
            )
            if self.metric not in allowed:
                raise ConfigurationError(
                    f"Metric {self.metric!r} is not valid for task {self.task!r}. "
                    f"Use one of {allowed}."
                )

    @property
    def resolved_metric(self) -> str | None:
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

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
