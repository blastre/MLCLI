import os

import pandas as pd
import pytest

from mlengine import (
    ConfigurationError,
    DatasetError,
    ExperimentConfig,
    MLCLIPipeline,
    PipelineError,
    PredictionError,
)


def _cfg(path, **kwargs):
    defaults = dict(task="classification", dataset=str(path), target="target", save_model=False)
    defaults.update(kwargs)
    return ExperimentConfig(**defaults)


def test_pipeline_requires_config():
    with pytest.raises(ConfigurationError):
        MLCLIPipeline("not a config")


def test_missing_dataset_raises_dataset_error(tmp_path):
    with pytest.raises(DatasetError, match="not found"):
        MLCLIPipeline(_cfg(tmp_path / "missing.csv")).run()


def test_empty_dataset_raises(tmp_path):
    path = tmp_path / "empty.csv"
    path.write_text("a,target\n")
    with pytest.raises(DatasetError):
        MLCLIPipeline(_cfg(path)).run()


def test_missing_target_raises_dataset_error(tmp_path):
    path = tmp_path / "data.csv"
    pd.DataFrame({"a": [1, 2, 3, 4], "b": [4, 3, 2, 1]}).to_csv(path, index=False)
    with pytest.raises(DatasetError, match="Target column"):
        MLCLIPipeline(_cfg(path)).run()


def test_single_class_classification_raises(tmp_path):
    path = tmp_path / "data.csv"
    pd.DataFrame({"a": range(10), "target": ["x"] * 10}).to_csv(path, index=False)
    with pytest.raises(DatasetError, match="at least 2 target classes"):
        MLCLIPipeline(_cfg(path)).run()


def test_non_numeric_regression_target_raises(tmp_path):
    path = tmp_path / "data.csv"
    pd.DataFrame({"a": range(10), "target": ["a", "b"] * 5}).to_csv(path, index=False)
    with pytest.raises(DatasetError, match="numeric target"):
        MLCLIPipeline(_cfg(path, task="regression")).run()


def test_all_missing_features_raises(tmp_path):
    path = tmp_path / "data.csv"
    df = pd.DataFrame({"a": [None] * 12, "target": [0, 1] * 6})
    df.to_csv(path, index=False)
    with pytest.raises(DatasetError):
        MLCLIPipeline(_cfg(path)).run()


def test_predict_before_fit_raises(classification_csv):
    pipe = MLCLIPipeline(
        ExperimentConfig(
            task="classification",
            dataset=classification_csv,
            target="churn",
            save_model=False,
            log_file=None,
        )
    )
    with pytest.raises(PredictionError, match="not fitted"):
        pipe.predict(pd.DataFrame({"age": [30], "income": [1000], "plan": ["basic"]}))


def test_predict_missing_columns_raises(classification_csv):
    pipe = MLCLIPipeline(
        ExperimentConfig(
            task="classification",
            dataset=classification_csv,
            target="churn",
            save_model=False,
            log_file=None,
        )
    )
    pipe.run()
    with pytest.raises(PredictionError, match="missing required columns"):
        pipe.predict(pd.DataFrame({"age": [30]}))


def test_loading_missing_artifact_raises(tmp_path):
    with pytest.raises(PipelineError):
        MLCLIPipeline.from_artifact(str(tmp_path / "nope.joblib"))
