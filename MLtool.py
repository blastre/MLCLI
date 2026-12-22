"""Backwards-compatible import surface for the MLCLI engine.

All pipeline functionality now lives in the modular :mod:`mlengine` package.
Existing code importing ``MLCLIPipeline`` from ``MLtool`` keeps working:

    from MLtool import ExperimentConfig, MLCLIPipeline
"""

try:  # imported as package (mlcli.MLtool)
    from mlcli.mlengine import (
        ConfigurationError,
        DatasetError,
        EvaluationError,
        ExecutionTimer,
        ExperimentConfig,
        MLCLIError,
        MLCLIPipeline,
        Metrics,
        PipelineError,
        PipelineResult,
        PredictionError,
        PreprocessingError,
        PreprocessingResult,
        StageLogger,
        TrainerResult,
        TrainingError,
    )
except ImportError:  # imported with mlcli/ on sys.path (legacy usage)
    from mlengine import (
        ConfigurationError,
        DatasetError,
        EvaluationError,
        ExecutionTimer,
        ExperimentConfig,
        MLCLIError,
        MLCLIPipeline,
        Metrics,
        PipelineError,
        PipelineResult,
        PredictionError,
        PreprocessingError,
        PreprocessingResult,
        StageLogger,
        TrainerResult,
        TrainingError,
    )

__all__ = [
    "ExperimentConfig",
    "MLCLIPipeline",
    "PipelineResult",
    "PreprocessingResult",
    "TrainerResult",
    "ExecutionTimer",
    "Metrics",
    "StageLogger",
    "MLCLIError",
    "ConfigurationError",
    "DatasetError",
    "PreprocessingError",
    "TrainingError",
    "EvaluationError",
    "PredictionError",
    "PipelineError",
]
