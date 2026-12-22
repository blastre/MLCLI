"""Structured result objects returned by the pipeline."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from time import perf_counter
from typing import Any


class Metrics(dict):
    """Dictionary of metric names to float values with attribute access."""

    def __getattr__(self, name: str) -> Any:
        try:
            return self[name]
        except KeyError as exc:
            raise AttributeError(name) from exc

    def to_dict(self) -> dict[str, float]:
        return {str(k): _to_builtin(v) for k, v in self.items()}


def _to_builtin(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): _to_builtin(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_to_builtin(v) for v in value]
    if callable(value):
        return getattr(value, "__name__", str(value))
    if hasattr(value, "to_dict") and not isinstance(value, type):
        try:
            return _to_builtin(value.to_dict())
        except Exception:
            pass
    if hasattr(value, "tolist"):
        try:
            return _to_builtin(value.tolist())
        except Exception:
            pass
    if hasattr(value, "item"):
        try:
            return value.item()
        except Exception:
            pass
    if isinstance(value, (datetime,)):
        return value.isoformat()
    if isinstance(value, float) and value != value:  # NaN
        return None
    return value


@dataclass
class ExecutionTimer:
    """Tracks total elapsed time and per-stage durations."""

    started_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))
    finished_at: datetime | None = None
    stage_timings: dict[str, float] = field(default_factory=dict)
    _start_perf: float = field(default_factory=perf_counter, repr=False)

    def start_stage(self, stage: str) -> None:
        self._stage_start = getattr(self, "_stage_start", {})
        self._stage_start[stage] = perf_counter()

    def stop_stage(self, stage: str) -> float:
        starts = getattr(self, "_stage_start", {})
        started = starts.pop(stage, None)
        if started is None:
            return 0.0
        elapsed = perf_counter() - started
        self.stage_timings[stage] = round(elapsed, 6)
        return elapsed

    def finish(self) -> None:
        if self.finished_at is None:
            self._total_seconds = round(perf_counter() - self._start_perf, 6)
            self.finished_at = datetime.now(timezone.utc)

    @property
    def total_seconds(self) -> float:
        total = getattr(self, "_total_seconds", None)
        if total is not None:
            return total
        if self.finished_at is not None:
            return round(sum(self.stage_timings.values()), 6)
        return round(perf_counter() - self._start_perf, 6)

    @property
    def seconds(self) -> float:
        return self.total_seconds

    @property
    def total_ms(self) -> float:
        return round(self.total_seconds * 1000, 3)

    def __float__(self) -> float:
        return float(self.total_seconds)

    def to_dict(self) -> dict[str, Any]:
        return {
            "started_at": self.started_at.isoformat(),
            "finished_at": self.finished_at.isoformat() if self.finished_at else None,
            "total_seconds": self.total_seconds,
            "stage_timings": dict(self.stage_timings),
        }


def _strategy_label(value: Any) -> str:
    text = str(value).strip().lower()
    return {
        "mean": "Mean",
        "median": "Median",
        "most_frequent": "Most Frequent",
        "constant": "Constant",
    }.get(text, str(value))


def _encoding_label(value: Any) -> str:
    text = str(value).strip().lower()
    return {
        "onehot": "One-Hot",
        "ordinal": "Ordinal",
    }.get(text, str(value))


def _scaler_label(value: Any) -> str:
    text = str(value).strip().lower()
    return {
        "standard": "StandardScaler",
        "minmax": "MinMaxScaler",
        "robust": "RobustScaler",
        "none": "None",
    }.get(text, str(value))


def _outlier_label(value: Any) -> str:
    text = str(value).strip().lower()
    return {
        "iqr": "IQR",
        "zscore": "Z-Score",
        "none": "None",
    }.get(text, str(value))


def _feature_selection_label(value: Any) -> str:
    text = str(value).strip().lower()
    return {
        "none": "None",
        "variance": "Variance threshold",
        "univariate": "Univariate (SelectKBest)",
        "mutual_info": "Mutual information (SelectKBest)",
    }.get(text, str(value))


def _imbalance_label(value: Any) -> str:
    text = str(value).strip().lower()
    return {
        "none": "None",
        "class_weight": "Class weights (balanced)",
        "oversample": "Random oversampling",
        "undersample": "Random undersampling",
        "smote": "SMOTE",
    }.get(text, str(value))


@dataclass
class PreprocessingResult:
    """Metadata and fitted transformer produced by preprocessing."""

    transformer: Any = None
    numeric_columns: list[str] = field(default_factory=list)
    categorical_columns: list[str] = field(default_factory=list)
    text_columns: list[str] = field(default_factory=list)
    date_columns: list[str] = field(default_factory=list)
    feature_names: list[str] = field(default_factory=list)
    steps: list[str] = field(default_factory=list)
    feature_engineering: dict[str, Any] = field(default_factory=dict)
    n_features_in: int = 0
    n_features_out: int = 0
    # Inspectable preprocessing metadata (Milestone 3)
    missing_values: dict[str, Any] = field(default_factory=dict)
    duplicates: dict[str, Any] = field(default_factory=dict)
    outliers: dict[str, Any] = field(default_factory=dict)
    feature_selection: dict[str, Any] = field(default_factory=dict)
    imbalance_handling: dict[str, Any] = field(default_factory=dict)
    split: dict[str, Any] = field(default_factory=dict)
    leakage_prevention: dict[str, Any] = field(default_factory=dict)
    settings: dict[str, Any] = field(default_factory=dict)
    checklist: list[str] = field(default_factory=list)

    def __getitem__(self, key: str) -> Any:
        return self.to_dict()[key]

    def get(self, key: str, default: Any = None) -> Any:
        return self.to_dict().get(key, default)

    def build_checklist(self) -> list[str]:
        """Build human-readable ``[✓]`` lines describing every transformation."""
        lines: list[str] = []
        settings = self.settings or {}

        missing = self.missing_values or {}
        if missing:
            affected = {
                str(col): int(count)
                for col, count in (missing.get("columns") or {}).items()
                if int(count) > 0
            }
            total = int(missing.get("total_missing", sum(affected.values())))
            if affected:
                preview = ", ".join(
                    f"{col}: {count}" for col, count in list(affected.items())[:5]
                )
                if len(affected) > 5:
                    preview += f" (+{len(affected) - 5} more)"
                lines.append(
                    f"[✓] Missing values detected: {total} missing value(s) "
                    f"in {len(affected)} column(s) ({preview})"
                )
            else:
                lines.append("[✓] Missing values detected: none")

        if self.numeric_columns:
            strategy = settings.get("numeric_strategy", "mean")
            lines.append(
                f"[✓] Numerical imputation: {_strategy_label(strategy)}"
            )
        if self.categorical_columns:
            strategy = settings.get("categorical_strategy", "most_frequent")
            lines.append(
                f"[✓] Categorical imputation: {_strategy_label(strategy)}"
            )
            encoding = settings.get("categorical_encoding", "onehot")
            lines.append(
                f"[✓] Categorical encoding: {_encoding_label(encoding)}"
            )

        if self.numeric_columns:
            scale_numeric = bool(settings.get("scale_numeric", True))
            scaler = settings.get("numeric_scaler", "standard")
            if scale_numeric and str(scaler).lower() != "none":
                lines.append(f"[✓] Feature scaling: {_scaler_label(scaler)}")
            else:
                lines.append("[ ] Feature scaling: disabled")

        outlier_method = str(
            settings.get("outlier_method", self.outliers.get("method", "none"))
        ).lower()
        outlier_action = str(
            settings.get("outlier_action", self.outliers.get("action", "none"))
        ).lower()
        if outlier_method != "none" and outlier_action != "none":
            total_outliers = int(self.outliers.get("total_outliers", 0))
            action_text = (
                f"clipped {self.outliers.get('clipped_outliers', total_outliers)}"
                if outlier_action == "clip"
                else "detected"
            )
            lines.append(
                f"[✓] Outlier detection: {_outlier_label(outlier_method)} "
                f"({total_outliers} found, {action_text})"
            )
        else:
            lines.append("[ ] Outlier detection: disabled")

        selection_method = str(
            settings.get(
                "feature_selection", self.feature_selection.get("method", "none")
            )
        ).lower()
        if selection_method != "none":
            before = self.feature_selection.get(
                "n_features_before", len(self.feature_names)
            )
            after = self.feature_selection.get(
                "n_features_after", len(self.feature_names)
            )
            lines.append(
                f"[✓] Feature selection: {_feature_selection_label(selection_method)} "
                f"({after}/{before} features kept)"
            )
        else:
            lines.append("[ ] Feature selection: disabled")

        engineering = self.feature_engineering or {}
        date_features = engineering.get("date_features") or self.date_columns
        text_features = engineering.get("text_features") or self.text_columns
        interactions = engineering.get("interaction_features") or []
        cyclical = bool(engineering.get("date_cyclical_features", False))
        if date_features or text_features or interactions:
            parts: list[str] = []
            if date_features:
                extra = " + cyclical" if cyclical else ""
                parts.append(f"date features ({len(date_features)}{extra})")
            if text_features:
                parts.append(
                    f"text features ({len(text_features)}, "
                    f"{engineering.get('text_vectorizer', 'count')})"
                )
            if interactions:
                parts.append(f"interactions ({len(interactions)})")
            lines.append(f"[✓] Feature engineering: {', '.join(parts)}")
        else:
            lines.append("[ ] Feature engineering: none")

        if self.duplicates:
            strategy = str(self.duplicates.get("strategy", "drop")).lower()
            detected = int(self.duplicates.get("detected", 0))
            removed = int(self.duplicates.get("removed", 0))
            if detected == 0:
                lines.append(
                    f"[✓] Duplicate handling: none found (strategy: {strategy})"
                )
            elif removed:
                lines.append(
                    f"[✓] Duplicate handling: removed {removed} duplicate row(s)"
                )
            else:
                lines.append(
                    f"[✓] Duplicate handling: kept {detected} duplicate row(s)"
                )

        if self.imbalance_handling:
            strategy = str(
                self.imbalance_handling.get("strategy", "none")
            ).lower()
            if strategy == "none":
                lines.append("[ ] Class imbalance handling: none")
            elif strategy == "class_weight":
                lines.append(
                    "[✓] Class imbalance handling: class weights (balanced)"
                )
            elif self.imbalance_handling.get("applied", False):
                before = self.imbalance_handling.get("rows_before")
                after = self.imbalance_handling.get("rows_after")
                counts = ""
                if before is not None and after is not None:
                    counts = f" ({before} -> {after} rows)"
                else:
                    reason = self.imbalance_handling.get("reason")
                    counts = f" ({reason})" if reason else ""
                lines.append(
                    f"[✓] Class imbalance handling: "
                    f"{_imbalance_label(strategy)}{counts}"
                )
            else:
                reason = self.imbalance_handling.get("reason", "not applied")
                lines.append(
                    f"[ ] Class imbalance handling: "
                    f"{_imbalance_label(strategy)} ({reason})"
                )

        if self.split:
            test_size = float(self.split.get("test_size", 0.2))
            test_pct = test_size * 100.0
            train_pct = 100.0 - test_pct
            details: list[str] = []
            if "train_rows" in self.split:
                details.append(f"train={int(self.split['train_rows'])}")
            if "test_rows" in self.split:
                details.append(f"test={int(self.split['test_rows'])}")
            if self.split.get("stratified") is not None:
                details.append(
                    "stratified" if self.split.get("stratified") else "random"
                )
            suffix = f" ({', '.join(details)})" if details else ""
            lines.append(
                f"[✓] Train/Test split: {train_pct:g}/{test_pct:g}{suffix}"
            )

        lines.append(
            "[✓] Leakage prevention: fit on training data, applied through "
            "the same pipeline"
        )
        return lines

    def format_report(self, include_header: bool = True) -> str:
        """Return the full human-readable preprocessing pipeline report."""
        checklist = self.checklist or self.build_checklist()
        body = "\n".join(checklist)
        if include_header:
            return f"Preprocessing Pipeline\n\n{body}"
        return body

    def render(self, include_header: bool = True) -> str:
        return self.format_report(include_header=include_header)

    @property
    def report(self) -> str:
        return self.format_report()

    def show(self) -> str:
        report = self.format_report()
        print(report)
        return report

    def __str__(self) -> str:
        return self.format_report()

    def to_dict(self) -> dict[str, Any]:
        checklist = list(self.checklist) or self.build_checklist()
        return {
            "numeric_columns": list(self.numeric_columns),
            "categorical_columns": list(self.categorical_columns),
            "text_columns": list(self.text_columns),
            "date_columns": list(self.date_columns),
            "feature_names": list(self.feature_names),
            "steps": list(self.steps),
            "feature_engineering": _to_builtin(self.feature_engineering),
            "n_features_in": self.n_features_in,
            "n_features_out": self.n_features_out,
            "missing_values": _to_builtin(self.missing_values),
            "duplicates": _to_builtin(self.duplicates),
            "outliers": _to_builtin(self.outliers),
            "feature_selection": _to_builtin(self.feature_selection),
            "imbalance_handling": _to_builtin(self.imbalance_handling),
            "split": _to_builtin(self.split),
            "leakage_prevention": _to_builtin(self.leakage_prevention),
            "settings": _to_builtin(self.settings),
            "checklist": checklist,
            "report": self.format_report(),
        }


class TrialResult(dict):
    """One hyperparameter configuration evaluated during optimization.

    Behaves as both a mapping and an object with attribute access so callers
    can use ``trial["score"]`` or ``trial.score`` interchangeably.
    """

    def __init__(
        self,
        params: dict[str, Any] | None = None,
        score: float | None = None,
        mean_score: float | None = None,
        std_score: float | None = None,
        fold_scores: list[float] | None = None,
        error: str | None = None,
        **extra: Any,
    ) -> None:
        super().__init__(
            params=dict(params or {}),
            score=score,
            mean_score=mean_score,
            std_score=std_score,
            fold_scores=list(fold_scores or []),
            error=error,
            **extra,
        )

    def __getattr__(self, item: str) -> Any:
        try:
            return self[item]
        except KeyError as exc:
            raise AttributeError(item) from exc

    def to_dict(self) -> dict[str, Any]:
        return _to_builtin(dict(self))


@dataclass
class OptimizationResult:
    """Outcome of a hyperparameter optimization run for one model."""

    model_name: str | None = None
    strategy: str = "none"
    metric: str | None = None
    greater_is_better: bool = True
    best_params: dict[str, Any] = field(default_factory=dict)
    best_score: float | None = None
    trials: list[dict[str, Any]] = field(default_factory=list)
    n_trials: int = 0
    successful_trials: int = 0
    failed_trials: int = 0
    search_space: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "model_name": self.model_name,
            "strategy": self.strategy,
            "metric": self.metric,
            "greater_is_better": self.greater_is_better,
            "best_params": _to_builtin(self.best_params),
            "best_score": _to_builtin(self.best_score),
            "trials": _to_builtin(self.trials),
            "n_trials": self.n_trials,
            "successful_trials": self.successful_trials,
            "failed_trials": self.failed_trials,
            "search_space": _to_builtin(self.search_space),
        }

    def __getitem__(self, key: str) -> Any:
        return self.to_dict()[key]

    def get(self, key: str, default: Any = None) -> Any:
        return self.to_dict().get(key, default)

    @property
    def best_params_(self) -> dict[str, Any]:
        return dict(self.best_params)

    @property
    def best_score_(self) -> float | None:
        return self.best_score


@dataclass
class TrainerResult:
    """Outcome of model selection and fitting."""

    model: Any
    model_name: str
    task: str
    best_cv_score: float | None = None
    candidate_scores: dict[str, float] = field(default_factory=dict)
    metric: str | None = None
    best_params: dict[str, Any] = field(default_factory=dict)
    cv_results: dict[str, dict[str, Any]] = field(default_factory=dict)
    cv_scores: dict[str, list[float]] = field(default_factory=dict)
    optimization_result: Any = None
    early_stopping: dict[str, Any] = field(default_factory=dict)
    model_category: str | None = None
    backend: str | None = None
    metric_greater_is_better: bool | None = None

    def to_dict(self) -> dict[str, Any]:
        optimization = self.optimization_result
        if hasattr(optimization, "to_dict"):
            optimization = optimization.to_dict()
        # optimization_result may be a per-model mapping.
        if isinstance(optimization, dict):
            optimization = {
                str(k): (v.to_dict() if hasattr(v, "to_dict") else _to_builtin(v))
                for k, v in optimization.items()
            }
        return {
            "model_name": self.model_name,
            "task": self.task,
            "best_cv_score": self.best_cv_score,
            "candidate_scores": dict(self.candidate_scores),
            "metric": self.metric,
            "best_params": _to_builtin(self.best_params),
            "cv_results": _to_builtin(self.cv_results),
            "cv_scores": _to_builtin(self.cv_scores),
            "optimization_result": _to_builtin(optimization),
            "early_stopping": _to_builtin(self.early_stopping),
            "model_category": self.model_category,
            "backend": self.backend,
            "metric_greater_is_better": self.metric_greater_is_better,
        }


@dataclass
class PipelineResult:
    """Consistent structured output of :meth:`MLCLIPipeline.run`."""

    status: str
    task: str
    metrics: Metrics
    model: Any
    preprocessing: PreprocessingResult
    feature_importance: dict[str, float]
    execution_time: ExecutionTimer
    config: Any = None
    model_name: str | None = None
    feature_names: list[str] = field(default_factory=list)
    candidate_scores: dict[str, float] = field(default_factory=dict)
    data_summary: dict[str, Any] = field(default_factory=dict)
    artifact_path: str | None = None
    logs: list[dict[str, Any]] = field(default_factory=list)
    error: str | None = None
    best_params: dict[str, Any] = field(default_factory=dict)
    cv_results: dict[str, dict[str, Any]] = field(default_factory=dict)
    cv_scores: dict[str, list[float]] = field(default_factory=dict)
    optimization_result: dict[str, Any] | None = None
    early_stopping: dict[str, Any] = field(default_factory=dict)
    model_category: str | None = None
    backend: str | None = None
    custom_metrics: list[str] = field(default_factory=list)
    random_state: int | None = None

    @property
    def seed(self) -> int | None:
        return self.random_state

    @property
    def best_params_(self) -> dict[str, Any]:
        return dict(self.best_params)

    @property
    def preprocessing_report(self) -> str:
        """Human-readable report of every preprocessing transformation applied."""
        if self.preprocessing is None:
            return ""
        return self.preprocessing.format_report()

    def show_preprocessing(self) -> str:
        """Print and return the preprocessing report."""
        report = self.preprocessing_report
        if report:
            print(report)
        return report

    def to_dict(self, include_model: bool = False) -> dict[str, Any]:
        data: dict[str, Any] = {
            "status": self.status,
            "task": self.task,
            "metrics": self.metrics.to_dict() if isinstance(self.metrics, Metrics) else dict(self.metrics),
            "preprocessing": self.preprocessing.to_dict() if self.preprocessing else None,
            "preprocessing_report": self.preprocessing_report,
            "feature_importance": _to_builtin(self.feature_importance),
            "execution_time": self.execution_time.to_dict() if self.execution_time else None,
            "config": _to_builtin(self.config.to_dict()) if hasattr(self.config, "to_dict") else _to_builtin(self.config),
            "model_name": self.model_name,
            "feature_names": list(self.feature_names),
            "candidate_scores": _to_builtin(self.candidate_scores),
            "data_summary": _to_builtin(self.data_summary),
            "artifact_path": self.artifact_path,
            "logs": _to_builtin(self.logs),
            "error": self.error,
            "best_params": _to_builtin(self.best_params),
            "cv_results": _to_builtin(self.cv_results),
            "cv_scores": _to_builtin(self.cv_scores),
            "optimization_result": _to_builtin(self.optimization_result),
            "early_stopping": _to_builtin(self.early_stopping),
            "model_category": self.model_category,
            "backend": self.backend,
            "custom_metrics": list(self.custom_metrics),
            "random_state": self.random_state,
        }
        if include_model:
            data["model"] = self.model
        return data
