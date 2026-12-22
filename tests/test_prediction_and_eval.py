import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LinearRegression, LogisticRegression

from mlengine import EvaluationError, PredictionError, TrainingError
from mlengine.evaluation import ModelEvaluator
from mlengine.prediction import Predictor
from mlengine.training import ModelTrainer, extract_feature_importance


def test_classification_evaluation_metrics():
    X = np.random.RandomState(0).randn(40, 3)
    y = (X[:, 0] > 0).astype(int)
    model = LogisticRegression().fit(X, y)
    metrics = ModelEvaluator("classification", "recall").evaluate(model, X, y)
    for key in ("accuracy", "precision", "recall", "f1"):
        assert key in metrics
        assert 0.0 <= metrics[key] <= 1.0
    assert metrics.recall == metrics["recall"]


def test_regression_evaluation_metrics():
    X = np.linspace(0, 1, 20).reshape(-1, 1)
    y = 2 * X[:, 0] + 1
    model = LinearRegression().fit(X, y)
    metrics = ModelEvaluator("regression", "r2").evaluate(model, X, y)
    assert metrics["r2"] == pytest.approx(1.0)
    assert metrics["rmse"] == pytest.approx(0.0, abs=1e-9)
    assert "mae" in metrics and "mse" in metrics


def test_evaluator_handles_prediction_failure():
    class Broken:
        def predict(self, X):
            raise RuntimeError("boom")

    with pytest.raises(EvaluationError, match="boom"):
        ModelEvaluator("regression").evaluate(Broken(), np.zeros((2, 1)), np.zeros(2))


def test_trainer_unknown_model_raises():
    with pytest.raises(TrainingError, match="Unknown model"):
        ModelTrainer("classification", "f1", model_names=["nope"]).train(
            np.random.randn(20, 2), np.array([0, 1] * 10)
        )


def test_extract_feature_importance_linear_and_tree():
    X = np.random.RandomState(1).randn(30, 2)
    y = X[:, 0] * 5 + X[:, 1]
    model = LinearRegression().fit(X, y)
    imp = extract_feature_importance(model, ["a", "b"])
    assert imp["a"] > imp["b"]
    assert sum(imp.values()) == pytest.approx(1.0)

    from sklearn.ensemble import RandomForestRegressor

    rf = RandomForestRegressor(n_estimators=5, random_state=1).fit(X, y)
    imp2 = extract_feature_importance(rf, ["a", "b"])
    assert set(imp2) == {"a", "b"}


def test_predictor_input_formats():
    X = np.random.RandomState(3).randn(20, 2)
    y = (X[:, 0] > 0).astype(int)
    prep = type("Prep", (), {})()
    prep.feature_names_in_ = ["f1", "f2"]
    prep.transform = lambda df: df[["f1", "f2"]].to_numpy()
    model = LogisticRegression().fit(X, y)
    predictor = Predictor(model, prep, task="classification")
    df = pd.DataFrame({"f1": [1.0, -1.0], "f2": [0.0, 0.0]})
    assert len(predictor.predict(df)) == 2
    assert len(predictor.predict([{"f1": 1.0, "f2": 0.5}])) == 1
    assert len(predictor.predict({"f1": [1.0], "f2": [0.1]})) == 1
    proba = predictor.predict_proba(df)
    assert proba.shape == (2, 2)
    assert proba.sum(axis=1).to_numpy() == pytest.approx([1.0, 1.0])


def test_predictor_rejects_bad_input():
    prep = type("Prep", (), {})()
    prep.feature_names_in_ = ["a"]
    predictor = Predictor(object(), prep)
    with pytest.raises(PredictionError):
        predictor.predict(123)
    with pytest.raises(PredictionError, match="missing required columns"):
        predictor.predict(pd.DataFrame({"b": [1]}))
