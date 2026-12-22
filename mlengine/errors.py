"""Domain-specific exceptions for the MLCLI engine."""


class MLCLIError(Exception):
    """Base class for every engine error.

    Carries the pipeline stage in which the failure happened so callers can
    surface meaningful diagnostics without parsing messages.
    """

    def __init__(self, message: str, *, stage: str | None = None, cause: Exception | None = None):
        super().__init__(message)
        self.message = message
        self.stage = stage
        self.cause = cause

    def __str__(self) -> str:
        prefix = f"[{self.stage}] " if self.stage else ""
        if self.cause is not None:
            return f"{prefix}{self.message} ({type(self.cause).__name__}: {self.cause})"
        return f"{prefix}{self.message}"


class ConfigurationError(MLCLIError):
    """Invalid experiment configuration."""

    def __init__(self, message: str, **kwargs):
        kwargs.setdefault("stage", "configuration")
        super().__init__(message, **kwargs)


class DatasetError(MLCLIError):
    """Dataset cannot be loaded or is unusable for the requested experiment."""

    def __init__(self, message: str, **kwargs):
        kwargs.setdefault("stage", "data_loading")
        super().__init__(message, **kwargs)


class DatasetValidationError(DatasetError):
    """An uploaded or referenced dataset failed validation."""

    def __init__(self, message: str, *, validation=None, **kwargs):
        kwargs.setdefault("stage", "dataset_validation")
        super().__init__(message, **kwargs)
        self.validation = validation


class DatasetNotFoundError(DatasetError):
    """A managed dataset or one of its versions does not exist."""

    def __init__(self, message: str, **kwargs):
        kwargs.setdefault("stage", "dataset_management")
        super().__init__(message, **kwargs)


class DatasetVersionError(DatasetError):
    """An invalid dataset version was requested."""

    def __init__(self, message: str, **kwargs):
        kwargs.setdefault("stage", "dataset_management")
        super().__init__(message, **kwargs)


class PreprocessingError(MLCLIError):
    """Feature engineering or preprocessing failed."""

    def __init__(self, message: str, **kwargs):
        kwargs.setdefault("stage", "preprocessing")
        super().__init__(message, **kwargs)


class TrainingError(MLCLIError):
    """Model training or selection failed."""

    def __init__(self, message: str, **kwargs):
        kwargs.setdefault("stage", "training")
        super().__init__(message, **kwargs)


class EvaluationError(MLCLIError):
    """Model evaluation failed."""

    def __init__(self, message: str, **kwargs):
        kwargs.setdefault("stage", "evaluation")
        super().__init__(message, **kwargs)


class PredictionError(MLCLIError):
    """Prediction on new data failed."""

    def __init__(self, message: str, **kwargs):
        kwargs.setdefault("stage", "prediction")
        super().__init__(message, **kwargs)


class PipelineError(MLCLIError):
    """Generic pipeline failure."""

    def __init__(self, message: str, **kwargs):
        kwargs.setdefault("stage", "pipeline")
        super().__init__(message, **kwargs)
