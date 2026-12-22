"""MLCLI core engine.

Public API::

    from mlengine import ExperimentConfig, MLCLIPipeline

    config = ExperimentConfig(
        task="classification",
        dataset="data.csv",
        target="churn",
        test_size=0.2,
        metric="recall",
    )
    result = MLCLIPipeline(config).run()
"""

from .config import ExperimentConfig
from .errors import (
    ConfigurationError,
    DatasetError,
    EvaluationError,
    MLCLIError,
    PipelineError,
    PredictionError,
    PreprocessingError,
    TrainingError,
)
from .logging_utils import StageLogger
from .pipeline import MLCLIPipeline
from .result import (
    ExecutionTimer,
    Metrics,
    PipelineResult,
    PreprocessingResult,
    TrainerResult,
)

__all__ = [
    "ExperimentConfig",
    "MLCLIPipeline",
    "MLCLIError",
    "ConfigurationError",
    "DatasetError",
    "PreprocessingError",
    "TrainingError",
    "EvaluationError",
    "PredictionError",
    "PipelineError",
    "PipelineResult",
    "PreprocessingResult",
    "TrainerResult",
    "ExecutionTimer",
    "Metrics",
    "StageLogger",
]
