import json
import os

import numpy as np
import pandas as pd
import pytest

from mlengine import ExecutionTimer, ExperimentConfig, MLCLIPipeline, PipelineResult


def _config(dataset, target, task="classification", tmp_path=None, **kwargs):
    defaults = dict(
        task=task,
        dataset=dataset,
        target=target,
        test_size=0.2,
        save_model=False,
        log_file=None,
    )
    defaults.update(kwargs)
    return ExperimentConfig(**defaults)


def test_classification_pipeline_end_to_end(classification_csv):
    config = _config(
        classification_csv,
        "churn",
        metric="recall",
        model_names=["logistic_regression"],
    )
    result = MLCLIPipeline(config).run()

    assert isinstance(result, PipelineResult)
    assert result.status == "success"
    assert result.task == "classification"
    assert result.model is not None
    assert result.model_name == "logistic_regression"
    assert set(["accuracy", "precision", "recall", "f1"]) <= set(result.metrics)
    assert 0.0 <= result.metrics["recall"] <= 1.0
    assert result.metrics.recall == result.metrics["recall"]
    assert result.preprocessing is not None
    assert result.preprocessing.transformer is not None
    assert "date_features" in result.preprocessing.feature_engineering
    assert isinstance(result.feature_importance, dict)
    assert result.feature_importance
    assert sum(result.feature_importance.values()) == pytest.approx(1.0)
    assert isinstance(result.execution_time, ExecutionTimer)
    assert result.execution_time.total_seconds >= 0
    assert "data_loading" in result.execution_time.stage_timings
    assert "training" in result.execution_time.stage_timings
    assert result.data_summary["n_rows_used"] == 120
    assert result.config is config
    assert result.artifact_path is None


def test_classification_pipeline_logs_all_stages(classification_csv, tmp_path):
    log_file = tmp_path / "logs" / "run.log"
    result = MLCLIPipeline(
        _config(
            classification_csv,
            "churn",
            log_file=str(log_file),
            model_names=["logistic_regression"],
        )
    ).run()

    events = [entry["event"] for entry in result.logs]
    stages = [entry.get("stage") for entry in result.logs if entry["event"] == "stage_started"]
    for stage in (
        "data_loading",
        "task_detection",
        "data_splitting",
        "preprocessing",
        "training",
        "evaluation",
        "feature_importance",
    ):
        assert stage in stages
    assert "pipeline_finished" in events
    assert log_file.exists()
    lines = [json.loads(line) for line in log_file.read_text().strip().splitlines()]
    assert any(line.get("stage") == "training" for line in lines)
    assert any(line.get("status") == "success" for line in lines)


def test_regression_pipeline_end_to_end(regression_csv):
    config = _config(
        regression_csv,
        "price",
        task="regression",
        metric="r2",
        model_names=["ridge"],
    )
    result = MLCLIPipeline(config).run()

    assert result.status == "success"
    assert result.task == "regression"
    assert result.model_name == "ridge"
    assert set(result.metrics) >= {"mse", "rmse", "mae", "r2"}
    assert result.metrics["r2"] > 0.8
    assert result.feature_importance
    assert result.preprocessing.n_features_out > 0
    assert "training" in result.execution_time.stage_timings


def test_auto_task_detection_classification_and_regression(
    classification_csv, regression_csv
):
    cls_result = MLCLIPipeline(
        _config(classification_csv, "churn", task="auto", model_names=["logistic_regression"])
    ).run()
    assert cls_result.task == "classification"

    reg_result = MLCLIPipeline(
        _config(regression_csv, "price", task="auto", model_names=["ridge"])
    ).run()
    assert reg_result.task == "regression"


def test_model_artifact_save_load_and_predict(classification_csv, tmp_path):
    out_dir = tmp_path / "models"
    config = _config(
        classification_csv,
        "churn",
        save_model=True,
        output_dir=str(out_dir),
        model_names=["logistic_regression"],
    )
    pipe = MLCLIPipeline(config)
    result = pipe.run()

    assert result.artifact_path is not None
    assert os.path.exists(result.artifact_path)
    assert result.artifact_path.startswith(str(out_dir))

    new_data = pd.DataFrame(
        {
            "age": [25, 65],
            "income": [30000.0, 90000.0],
            "plan": ["basic", "enterprise"],
        }
    )
    preds = pipe.predict(new_data)
    assert len(preds) == 2
    assert set(preds.tolist()) <= {"yes", "no"}
    proba = pipe.predict_proba(new_data)
    assert proba.shape == (2, 2)
    assert proba.sum(axis=1).to_numpy() == pytest.approx([1.0, 1.0])

    loaded = MLCLIPipeline.from_artifact(result.artifact_path)
    assert loaded.task == "classification"
    assert loaded.model_name == "logistic_regression"
    assert loaded.predict(new_data).tolist() == preds.tolist()


def test_prediction_accepts_csv_path(classification_csv, tmp_path):
    result = MLCLIPipeline(
        _config(classification_csv, "churn", model_names=["logistic_regression"])
    )
    pipe = MLCLIPipeline(result.config)
    pipe.run()
    sample = pd.read_csv(classification_csv).drop(columns=["churn"]).head(3)
    sample_path = tmp_path / "sample.csv"
    sample.to_csv(sample_path, index=False)
    preds = pipe.predict(str(sample_path))
    assert len(preds) == 3


def test_regression_prediction(regression_csv):
    pipe = MLCLIPipeline(
        _config(regression_csv, "price", task="regression", model_names=["ridge"])
    )
    pipe.run()
    df = pd.DataFrame({"area": [1200.0], "rooms": [3]})
    preds = pipe.predict(df)
    assert len(preds) == 1
    assert np.isfinite(preds[0])


def test_result_to_dict_serializable(classification_csv):
    result = MLCLIPipeline(
        _config(
            classification_csv,
            "churn",
            metric="recall",
            model_names=["logistic_regression"],
        )
    ).run()
    data = result.to_dict()
    json.dumps(data)
    assert data["status"] == "success"
    assert "model" not in data
    assert data["metrics"]["recall"] == pytest.approx(result.metrics["recall"])


def test_metric_recall_is_used_for_model_selection(classification_csv):
    result = MLCLIPipeline(
        _config(classification_csv, "churn", metric="recall")
    ).run()
    assert result.metrics["recall"] > 0.5
    assert result.model_name in result.candidate_scores


def test_date_and_text_features_in_pipeline(tmp_path):
    n = 60
    rng = np.random.default_rng(0)
    df = pd.DataFrame(
        {
            "date": pd.date_range("2023-01-01", periods=n).astype(str),
            "text": [
                f"customer feedback about product quality number {i} "
                + ("great service and delivery" if i % 2 == 0 else "bad support and refund")
                for i in range(n)
            ],
            "amount": rng.normal(100, 10, size=n),
            "label": ["positive" if i % 2 == 0 else "negative" for i in range(n)],
        }
    )
    path = tmp_path / "mixed.csv"
    df.to_csv(path, index=False)
    result = MLCLIPipeline(
        _config(
            path,
            "label",
            text_features=True,
            model_names=["logistic_regression"],
            extract_date_features=True,
        )
    ).run()
    prep = result.preprocessing
    assert "date" in prep.date_columns
    assert "text" in prep.text_columns
    assert "date_feature_extraction" in prep.steps
    assert "text_vectorization" in prep.steps
    assert result.status == "success"


def test_tiny_dataset_does_not_crash(tmp_path):
    df = pd.DataFrame(
        {
            "x": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
            "target": ["a", "b", "a", "b", "a", "b"],
        }
    )
    path = tmp_path / "tiny.csv"
    df.to_csv(path, index=False)
    result = MLCLIPipeline(
        _config(path, "target", test_size=0.33, cv_folds=2)
    ).run()
    assert result.status == "success"
    assert "accuracy" in result.metrics
