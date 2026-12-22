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
    if isinstance(value, (list, tuple)):
        return [_to_builtin(v) for v in value]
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

    def __getitem__(self, key: str) -> Any:
        return self.to_dict()[key]

    def get(self, key: str, default: Any = None) -> Any:
        return self.to_dict().get(key, default)

    def to_dict(self) -> dict[str, Any]:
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
        }


@dataclass
class TrainerResult:
    """Outcome of model selection and fitting."""

    model: Any
    model_name: str
    task: str
    best_cv_score: float | None = None
    candidate_scores: dict[str, float] = field(default_factory=dict)
    metric: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "model_name": self.model_name,
            "task": self.task,
            "best_cv_score": self.best_cv_score,
            "candidate_scores": dict(self.candidate_scores),
            "metric": self.metric,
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

    def to_dict(self, include_model: bool = False) -> dict[str, Any]:
        data: dict[str, Any] = {
            "status": self.status,
            "task": self.task,
            "metrics": self.metrics.to_dict() if isinstance(self.metrics, Metrics) else dict(self.metrics),
            "preprocessing": self.preprocessing.to_dict() if self.preprocessing else None,
            "feature_importance": _to_builtin(self.feature_importance),
            "execution_time": self.execution_time.to_dict() if self.execution_time else None,
            "config": self.config.to_dict() if hasattr(self.config, "to_dict") else _to_builtin(self.config),
            "model_name": self.model_name,
            "feature_names": list(self.feature_names),
            "candidate_scores": _to_builtin(self.candidate_scores),
            "data_summary": _to_builtin(self.data_summary),
            "artifact_path": self.artifact_path,
            "logs": self.logs,
            "error": self.error,
        }
        if include_model:
            data["model"] = self.model
        return data
