"""Tests for Milestone 4: models, CV, HPO, early stopping, custom metrics, seeds."""

import json

import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import train_test_split

from mlengine import (
    BaseModel,
    ConfigurationError,
    ExperimentConfig,
    HyperparameterOptimizer,
    MetricSpec,
    MLCLIPipeline,
    ModelEvaluator,
    ModelTrainer,
    TrainingError,
    available_models,
    compute_metric,
    cross_validate,
    cross_validate_model,
    expand_param_grid,
    get_model,
    get_model_info,
    grid_search,
    list_metrics,
    list_model_info,
    list_models,
    metric_greater_is_better,
    model_catalog,
    model_registry,
    optimize_hyperparameters,
    random_search,
    register_metric,
    register_model,
    resolve_candidate_models,
    set_random_seed,
    unregister_metric,
    unregister_model,
)


def _data(seed=0, n=120, multiclass=False):
    rng = np.random.RandomState(seed)
    X = rng.randn(n, 4)
    if multiclass:
        y = np.digitize(X[:, 0] + 0.5 * X[:, 1], [-0.5, 0.5])
    else:
        y = (X[:, 0] + 0.3 * X[:, 1] > 0).astype(int)
    y_reg = 2 * X[:, 0] + X[:, 1] + 0.1 * rng.randn(n)
    return X, y, y_reg


def _dataset_csv(tmp_path, multiclass=False):
    X, y, y_reg = _data(multiclass=multiclass)
    df = pd.DataFrame(X, columns=["a", "b", "c", "d"])
    df["target"] = np.where(y == 1, "yes", "no")
    path = tmp_path / "data.csv"
    df.to_csv(path, index=False)
    reg_df = pd.DataFrame(X[:, :3], columns=["a", "b", "c"])
    reg_df["target"] = y_reg
    reg_path = tmp_path / "reg.csv"
    reg_df.to_csv(reg_path, index=False)
    return str(path), str(reg_path)


# --------------------------------------------------------------------------- #
# Model registry / common interface
# --------------------------------------------------------------------------- #
def test_model_catalog_and_registry_metadata():
    cls_models = list_models(task="classification")
    reg_models = list_models(task="regression")
    for name in ("logistic_regression", "random_forest", "svm"):
        assert name in cls_models
    for name in ("linear_regression", "random_forest", "gradient_boosting"):
        assert name in reg_models
    assert "xgboost" in list_models(category="advanced")
    assert "lightgbm" in list_models(category="advanced")
    assert "pytorch_mlp" in list_models(category="deep_learning")
    assert "ridge" in reg_models
    assert "extra_trees" in reg_models

    info = get_model_info("xgb")
    assert info.name == "xgboost"
    assert info.backend == "xgboost"
    assert info.category_for("classification") == "advanced"
    assert isinstance(available_models(), list)
    catalog = list_model_info()
    assert catalog and any(item["name"] == "xgboost" for item in catalog)
    assert model_catalog() == catalog
    assert info.is_available() == (item["available"] for item in catalog if item["name"] == "xgboost").__next__()


def test_register_custom_model_and_alias():
    class MeanRegressor(BaseModel):
        name = "mean_regressor"
        backend = "custom"
        supports_feature_importance = False

        def fit(self, X, y, **kwargs):
            self.mean_ = float(np.mean(y))
            self.is_fitted_ = True
            return self

        def predict(self, X):
            return np.full(len(X), self.mean_)

    try:
        register_model(
            "mean_regressor",
            MeanRegressor,
            tasks=("regression",),
            category="regression",
            backend="custom",
            aliases=("mean_reg",),
        )
        model = get_model("mean_reg", task="regression")
        assert isinstance(model, BaseModel)
        X, _, y_reg = _data()
        model.fit(X, y_reg)
        preds = model.predict(X[:5])
        assert preds.shape == (5,)
        cv = cross_validate_model(model, X, y_reg, cv_folds=3, metric="r2")
        assert cv.n_splits == 3
    finally:
        unregister_model("mean_regressor")
    assert "mean_regressor" not in list_models()


@pytest.mark.parametrize("task", ["classification", "regression"])
def test_sklearn_models_common_interface(task):
    X, y_cls, y_reg = _data()
    y = y_cls if task == "classification" else y_reg
    names = (
        ["logistic_regression", "random_forest", "svm", "gradient_boosting"]
        if task == "classification"
        else ["linear_regression", "ridge", "random_forest", "gradient_boosting"]
    )
    for name in names:
        model = get_model(name, task=task, random_state=42, **({"n_estimators": 10} if name in ("random_forest", "extra_trees", "gradient_boosting") else {}))
        assert isinstance(model, BaseModel)
        clone = model.clone()
        assert clone is not model
        cloned_params = model.get_params()
        assert cloned_params is not None
        model.fit(X, y)
        preds = model.predict(X[:5])
        assert len(preds) == 5
        if task == "classification":
            assert hasattr(model, "classes_")
            assert model.predict_proba(X[:3]).shape[0] == 3
        else:
            assert np.issubdtype(np.asarray(preds).dtype, np.number)
        if "random_state" in model.get_params():
            model.set_params(random_state=7)
            assert model.get_params()["random_state"] == 7
        else:
            model.set_params(fit_intercept=False)
            assert model.get_params()["fit_intercept"] is False


def test_wrapper_is_picklable(tmp_path):
    X, y, _ = _data()
    model = get_model("logistic_regression", task="classification", random_state=42)
    model.fit(X, y)
    expected = model.predict(X[:4])
    path = tmp_path / "model.joblib"
    joblib.dump(model, path)
    roundtrip = joblib.load(path)
    assert np.array_equal(roundtrip.predict(X[:4]), expected)


# --------------------------------------------------------------------------- #
# Cross-validation and hyperparameter optimization
# --------------------------------------------------------------------------- #
def test_cross_validation_deterministic_and_lower_is_better():
    X, y_cls, y_reg = _data()
    model = get_model("linear_regression", task="regression")
    cv1 = cross_validate_model(model, X, y_reg, cv_folds=3, metric="rmse")
    cv2 = cross_validate(model, X, y_reg, cv=3, scoring="rmse")
    assert cv1.metric == "rmse"
    assert cv1.greater_is_better is False
    assert cv1.n_splits == 3
    assert cv1.scores == cv2.scores
    assert cv1["test_scores"] == cv1.scores
    assert cv1.get("mean_score") == pytest.approx(np.mean(cv1.scores))
    assert metric_greater_is_better("rmse") is False
    assert metric_greater_is_better("f1") is True

    cls_cv = cross_validate_model(
        get_model("logistic_regression", task="classification"),
        X,
        y_cls,
        cv_folds=3,
        metric="roc_auc",
    )
    assert cls_cv.n_splits == 3
    assert 0 <= cls_cv.mean_score <= 1


def test_hyperparameter_grid_and_random_search():
    X, y_cls, y_reg = _data()
    model = get_model("logistic_regression", task="classification", random_state=42)
    grid = {"C": [0.05, 0.1, 0.5, 1.0], "max_iter": [200, 500]}
    combos = expand_param_grid(grid, strategy="grid")
    assert len(combos) == 8
    sampled_a = expand_param_grid(
        grid, strategy="random", n_iter=3, random_state=11
    )
    sampled_b = expand_param_grid(
        grid, strategy="random", n_iter=3, random_state=11
    )
    assert len(sampled_a) == 3
    assert sampled_a == sampled_b

    opt = optimize_hyperparameters(
        model,
        X,
        y_cls,
        grid,
        strategy="grid",
        cv_folds=3,
        metric="f1",
        task="classification",
    )
    assert opt.n_trials == 8
    assert opt.successful_trials == 8
    assert opt.best_params["C"] in grid["C"]
    assert opt.best_params_== opt.best_params
    assert opt.best_score_ == opt.best_score
    assert all(isinstance(t["params"], dict) for t in opt.trials)
    assert opt.trials[0].score == opt.trials[0]["score"]
    assert opt["best_params"] == opt.best_params

    opt_random = random_search(
        model,
        X,
        y_cls,
        grid,
        n_iter=2,
        cv_folds=3,
        metric="accuracy",
        task="classification",
        random_state=5,
    )
    assert opt_random.n_trials == 2
    opt_grid = grid_search(
        model,
        X,
        y_cls,
        {"C": [0.1, 1.0]},
        cv_folds=3,
        metric="accuracy",
        task="classification",
    )
    assert opt_grid.best_params["C"] in (0.1, 1.0)

    # Lower-is-better metric selects the minimum RMSE trial.
    reg_model = get_model("ridge", task="regression", random_state=42)
    opt_rmse = optimize_hyperparameters(
        reg_model,
        X,
        y_reg,
        {"alpha": [0.01, 0.1, 1.0, 10.0]},
        strategy="grid",
        cv_folds=3,
        metric="rmse",
        task="regression",
    )
    scores = [t.score for t in opt_rmse.trials if t.score is not None]
    assert opt_rmse.greater_is_better is False
    assert opt_rmse.best_score == pytest.approx(min(scores))


def test_model_params_per_model_and_common_mapping():
    X, y_cls, _ = _data()
    candidates = resolve_candidate_models(
        "classification",
        random_state=42,
        model_names=["logistic_regression", "random_forest"],
        model_params={
            "logistic_regression": {"C": 0.5},
            "random_forest": {"n_estimators": 12},
        },
    )
    assert candidates["logistic_regression"].get_params()["C"] == 0.5
    assert candidates["random_forest"].get_params()["n_estimators"] == 12

    single = resolve_candidate_models(
        "classification",
        model_names=["logistic_regression"],
        model_params={"C": 0.25},
        early_stopping=True,
        early_stopping_rounds=4,
        early_stopping_metric="accuracy",
    )["logistic_regression"]
    assert single.get_params()["C"] == 0.25
    assert single.early_stopping is True
    assert single.early_stopping_rounds == 4
    assert single.early_stopping_metric == "accuracy"

    trainer = ModelTrainer(
        "classification",
        "f1",
        cv_folds=3,
        model_names=["logistic_regression"],
        model_params={"C": 0.5},
    )
    result = trainer.train(X, y_cls)
    assert result.model.get_params()["C"] == 0.5
    assert result.model_name == "logistic_regression"
    assert result.backend == "sklearn"
    assert result.model_category == "classification"


# --------------------------------------------------------------------------- #
# Early stopping
# --------------------------------------------------------------------------- #
def test_early_stopping_sklearn_and_not_applicable():
    X, y_cls, _ = _data()
    gb = get_model(
        "gradient_boosting",
        task="classification",
        random_state=42,
        n_estimators=30,
        early_stopping=True,
        early_stopping_rounds=3,
        validation_fraction=0.2,
    )
    gb.fit(X, y_cls)
    info = gb.early_stopping_info_
    assert info["applicable"] is True
    assert info["enabled"] is True
    assert info["max_iterations"] == 30
    assert info["n_iterations_run"] <= 30

    hist = get_model(
        "hist_gradient_boosting",
        task="classification",
        random_state=42,
        max_iter=40,
        early_stopping=True,
        early_stopping_rounds=3,
        early_stopping_metric="roc_auc",
    )
    hist.fit(X, y_cls)
    assert hist.early_stopping_info_["applicable"] is True
    assert hist.early_stopping_info_["metric"] == "roc_auc"

    lr = get_model(
        "logistic_regression",
        task="classification",
        random_state=42,
        early_stopping=True,
    )
    lr.fit(X, y_cls)
    assert lr.early_stopping_info_["applicable"] is False
    assert lr.early_stopping_info_["enabled"] is False

    trainer_result = ModelTrainer(
        "classification",
        "f1",
        cv_folds=3,
        model_names=["logistic_regression"],
        early_stopping=True,
    ).train(X, y_cls)
    assert trainer_result.early_stopping["applicable"] is False


@pytest.mark.parametrize("name", ["xgboost", "lightgbm"])
def test_early_stopping_boosted_backends(name):
    if not get_model_info(name).is_available():
        pytest.skip(f"{name} is not installed")
    X, y_cls, y_reg = _data()
    model = get_model(
        name,
        task="classification",
        random_state=42,
        n_estimators=120,
        early_stopping=True,
        early_stopping_rounds=4,
        early_stopping_metric="roc_auc",
    )
    model.fit(X, y_cls)
    info = model.early_stopping_info_
    assert info["applicable"] is True
    assert info["enabled"] is True
    assert info["metric"] == "roc_auc"
    assert info["n_iterations_run"] <= 121
    assert model.predict_proba(X[:3]).shape[0] == 3

    reg = get_model(
        name,
        task="regression",
        random_state=42,
        n_estimators=120,
        early_stopping=True,
        early_stopping_rounds=4,
        early_stopping_metric="mae",
    )
    reg.fit(X, y_reg)
    assert reg.early_stopping_info_["metric"] == "mae"
    assert np.isfinite(reg.predict(X[:3])).all()


# --------------------------------------------------------------------------- #
# PyTorch backend
# --------------------------------------------------------------------------- #
def test_pytorch_model_classification_regression_and_early_stopping(tmp_path):
    if not get_model_info("pytorch_mlp").is_available():
        pytest.skip("torch is not installed")
    X, _, _ = _data()
    X = X.astype(np.float32)
    y_multi = np.digitize(X[:, 0] + 0.5 * X[:, 1], [-0.5, 0.5])
    y_bin = (X[:, 0] > 0).astype(int)
    y_reg = (2 * X[:, 0] + X[:, 1]).astype(float)

    model = get_model(
        "pytorch_mlp",
        task="classification",
        random_state=42,
        epochs=60,
        hidden_layers=[16, 8],
        learning_rate=1e-2,
        early_stopping=True,
        early_stopping_rounds=6,
        early_stopping_metric="accuracy",
        validation_fraction=0.2,
    )
    model.fit(X, y_bin)
    info = model.early_stopping_info_
    assert info["applicable"] is True
    assert info["enabled"] is True
    assert info["metric"] == "accuracy"
    assert info["epochs_run"] <= 60
    assert model.predict(X[:4]).shape == (4,)
    proba = model.predict_proba(X[:4])
    assert proba.shape == (4, 2)
    assert np.allclose(proba.sum(axis=1), 1.0)
    assert model.feature_importance(["a", "b", "c", "d"])

    multiclass = get_model(
        "pytorch_mlp",
        task="classification",
        random_state=42,
        epochs=30,
        hidden_layers=[16],
        learning_rate=1e-2,
    )
    multiclass.fit(X, y_multi)
    assert set(np.unique(multiclass.predict(X[:20]))) <= {0, 1, 2}
    assert multiclass.predict_proba(X[:3]).shape[1] == 3

    reg = get_model(
        "pytorch_mlp",
        task="regression",
        random_state=42,
        epochs=40,
        hidden_layers=[16],
        learning_rate=1e-2,
        early_stopping=True,
        early_stopping_rounds=5,
        early_stopping_metric="rmse",
        validation_fraction=0.2,
    )
    reg.fit(X, y_reg)
    assert reg.score(X, y_reg) > 0.5
    assert reg.early_stopping_info_["metric"] == "rmse"
    with pytest.raises(NotImplementedError):
        reg.predict_proba(X[:2])

    a = get_model(
        "pytorch_mlp",
        task="classification",
        random_state=7,
        epochs=8,
        hidden_layers=[8],
        learning_rate=1e-2,
    ).fit(X, y_bin)
    b = get_model(
        "pytorch_mlp",
        task="classification",
        random_state=7,
        epochs=8,
        hidden_layers=[8],
        learning_rate=1e-2,
    ).fit(X, y_bin)
    assert np.allclose(a.predict_proba(X[:5]), b.predict_proba(X[:5]))

    path = tmp_path / "torch_model.joblib"
    joblib.dump(a, path)
    loaded = joblib.load(path)
    assert np.array_equal(loaded.predict(X[:5]), a.predict(X[:5]))


# --------------------------------------------------------------------------- #
# Custom metrics
# --------------------------------------------------------------------------- #
def test_metric_registry_and_custom_metric_normalization():
    def balanced_accuracy(y_true, y_pred):
        return balanced_accuracy_score(y_true, y_pred)

    def mean_confidence(y_true, proba):
        return float(np.mean(np.max(proba, axis=1)))

    register_metric("balanced_accuracy", balanced_accuracy)
    register_metric(
        "mean_confidence",
        mean_confidence,
        greater_is_better=True,
        task="classification",
        requires_proba=True,
    )
    try:
        assert "balanced_accuracy" in list_metrics()
        assert "mean_confidence" in list_metrics(task="classification")
        assert metric_greater_is_better("balanced_accuracy") is True
        X, y, _ = _data()
        model = get_model("logistic_regression", task="classification").fit(X, y)
        evaluator = ModelEvaluator(
            "classification",
            primary_metric="balanced_accuracy",
            custom_metrics={
                "balanced_accuracy": (balanced_accuracy, True),
                "mean_confidence": {
                    "func": mean_confidence,
                    "requires_proba": True,
                    "greater_is_better": True,
                },
            },
        )
        metrics = evaluator.evaluate(model, X, y)
        assert metrics["balanced_accuracy"] == pytest.approx(
            balanced_accuracy(y, model.predict(X))
        )
        assert metrics["mean_confidence"] == pytest.approx(
            np.mean(np.max(model.predict_proba(X), axis=1))
        )
        assert compute_metric(
            "balanced_accuracy", y, model.predict(X)
        ) == pytest.approx(metrics["balanced_accuracy"])
    finally:
        unregister_metric("balanced_accuracy")
        unregister_metric("mean_confidence")


def test_custom_callable_metric_and_proba_requires_model_support():
    def accuracy_like(y_true, y_pred):
        return float(np.mean(np.asarray(y_true) == np.asarray(y_pred)))

    X, y, _ = _data()
    model = get_model("logistic_regression", task="classification").fit(X, y)
    metrics = ModelEvaluator(
        "classification", primary_metric=accuracy_like
    ).evaluate(model, X, y)
    assert metrics["accuracy_like"] == pytest.approx(accuracy_like(y, model.predict(X)))

    # A model without probabilities fails clearly when a proba metric is used.
    from sklearn.linear_model import LinearRegression

    class NoProba:
        def __init__(self):
            self.model = LinearRegression().fit(X, y.astype(float))

        def predict(self, X_):
            return self.model.predict(X_).astype(int)

    from mlengine import EvaluationError

    with pytest.raises(EvaluationError, match="predict_proba"):
        ModelEvaluator(
            "classification",
            custom_metrics={
                "needs_proba": {
                    "func": lambda yt, p: float(np.mean(p)),
                    "requires_proba": True,
                }
            },
        ).evaluate(NoProba(), X, y)


# --------------------------------------------------------------------------- #
# Configuration and pipeline integration
# --------------------------------------------------------------------------- #
def test_config_milestone4_options_validation_and_roundtrip():
    cfg = ExperimentConfig(
        task="classification",
        dataset="d.csv",
        target="y",
        models=["logistic_regression"],
        hyperparameters={"C": 0.5},
        hyperparameter_grid={"C": [0.1, 1.0]},
        optimization="random_search",
        optimization_iterations=4,
        early_stopping=True,
        early_stopping_patience=3,
        early_stopping_metric="accuracy",
        seed=7,
    )
    assert cfg.model_names == ["logistic_regression"]
    assert cfg.model_params == {"C": 0.5}
    assert cfg.hpo_strategy == "random"
    assert cfg.hpo_iterations == 4
    assert cfg.early_stopping_rounds == 3
    assert cfg.random_state == 7
    assert ExperimentConfig(**cfg.to_dict()) == cfg

    def metric_fn(y_true, y_pred):
        return float(np.mean(np.asarray(y_true) == np.asarray(y_pred)))

    spec = MetricSpec(
        name="custom_acc",
        func=metric_fn,
        greater_is_better=True,
        task="classification",
    )
    cfg2 = ExperimentConfig(
        task="classification",
        dataset="d.csv",
        target="y",
        metric=spec,
        custom_metrics={"custom_acc": (metric_fn, True)},
    )
    assert ExperimentConfig(**cfg2.to_dict()) == cfg2

    with pytest.raises(ConfigurationError):
        ExperimentConfig(
            task="classification", dataset="d.csv", target="y", hpo_strategy="magic"
        )
    with pytest.raises(ConfigurationError):
        ExperimentConfig(
            task="classification", dataset="d.csv", target="y", early_stopping_rounds=0
        )
    with pytest.raises(ConfigurationError):
        ExperimentConfig(
            task="classification", dataset="d.csv", target="y", model_names=["nope"]
        )
    with pytest.raises(ConfigurationError):
        ExperimentConfig(
            task="classification",
            dataset="d.csv",
            target="y",
            early_stopping_metric="nope",
        )


def test_pipeline_hpo_custom_metric_and_artifact(tmp_path):
    csv_path, _ = _dataset_csv(tmp_path)

    def custom_acc(y_true, y_pred):
        return float(np.mean(np.asarray(y_true) == np.asarray(y_pred)))

    config = ExperimentConfig(
        task="classification",
        dataset=csv_path,
        target="target",
        metric="custom_acc",
        custom_metrics={"custom_acc": (custom_acc, True)},
        model_names=["logistic_regression"],
        param_grid={"C": [0.1, 1.0]},
        hpo_strategy="grid",
        cv_folds=3,
        random_state=9,
        save_model=True,
        output_dir=str(tmp_path / "models"),
        log_file=None,
    )
    result = MLCLIPipeline(config).run()
    assert result.model_name == "logistic_regression"
    assert result.best_params.get("C") in (0.1, 1.0)
    assert result.metrics["custom_acc"] == pytest.approx(result.metrics["accuracy"])
    assert result.custom_metrics == ["custom_acc"]
    assert result.random_state == 9
    assert result.seed == 9
    assert result.cv_results["logistic_regression"]["n_trials"] == 2
    assert result.optimization_result.best_params == result.best_params
    assert result.optimization_result["strategy"] == "grid"
    assert result.early_stopping["applicable"] is False

    payload = result.to_dict()
    json.dumps(payload)
    assert payload["best_params"] == result.best_params
    assert payload["random_state"] == 9
    assert "optimization_result" in payload

    loaded = MLCLIPipeline.from_artifact(result.artifact_path)
    assert loaded.model_name == "logistic_regression"
    assert loaded.best_params == result.best_params
    assert json.loads(json.dumps(loaded.metrics)) == pytest.approx(payload["metrics"])
    preds = loaded.predict(pd.read_csv(csv_path).drop(columns=["target"]).head(3))
    assert len(preds) == 3


def test_pipeline_reproducible_with_seed(tmp_path):
    csv_path, _ = _dataset_csv(tmp_path)

    def config():
        return ExperimentConfig(
            task="classification",
            dataset=csv_path,
            target="target",
            model_names=["random_forest"],
            model_params={"random_forest": {"n_estimators": 15}},
            cv_folds=3,
            random_state=13,
            save_model=False,
            log_file=None,
        )

    first = MLCLIPipeline(config()).run()
    second = MLCLIPipeline(config()).run()
    assert first.model_name == second.model_name
    assert first.candidate_scores == second.candidate_scores
    assert first.metrics.to_dict() == second.metrics.to_dict()


def test_pipeline_early_stopping_with_gradient_boosting(tmp_path):
    csv_path, _ = _dataset_csv(tmp_path)
    config = ExperimentConfig(
        task="classification",
        dataset=csv_path,
        target="target",
        model_names=["gradient_boosting"],
        model_params={"n_estimators": 40},
        cv_folds=3,
        early_stopping=True,
        early_stopping_rounds=3,
        early_stopping_validation_fraction=0.2,
        save_model=False,
        log_file=None,
    )
    result = MLCLIPipeline(config).run()
    assert result.early_stopping["applicable"] is True
    assert result.early_stopping["enabled"] is True
    assert result.early_stopping["metric"] == "loss"
    assert result.model_name == "gradient_boosting"


def test_pipeline_regression_hpo_minimizes_rmse(tmp_path):
    _, reg_path = _dataset_csv(tmp_path)
    config = ExperimentConfig(
        task="regression",
        dataset=reg_path,
        target="target",
        metric="rmse",
        model_names=["ridge"],
        param_grid={"alpha": [0.01, 0.1, 1.0, 10.0]},
        hpo_strategy="grid",
        cv_folds=3,
        save_model=False,
        log_file=None,
    )
    result = MLCLIPipeline(config).run()
    assert result.optimization_result.greater_is_better is False
    trial_scores = [
        t["score"] for t in result.optimization_result.trials if t["score"] is not None
    ]
    assert result.optimization_result.best_score == pytest.approx(min(trial_scores))


def test_reproducibility_helper_and_versions():
    assert set_random_seed(123) == 123
    import random

    assert random.randint(0, 10_000) == random.Random(123).randint(0, 10_000)
    import numpy as np2

    assert np2.random.randint(0, 10_000) == np.random.RandomState(123).randint(0, 10_000)
    with pytest.raises(ValueError):
        set_random_seed(True)  # type: ignore[arg-type]


def test_cli_ml_run_hpo_early_stopping_and_seed(classification_csv, tmp_path):
    from click.testing import CliRunner

    import Click as mlcli_click

    runner = CliRunner()
    result = runner.invoke(
        mlcli_click.cli,
        [
            "ml-run",
            classification_csv,
            "churn",
            "--model",
            "logistic_regression",
            "--param-grid",
            '{"C": [0.1, 1.0]}',
            "--hpo-strategy",
            "grid",
            "--early-stopping",
            "--cv-folds",
            "3",
            "--random-state",
            "7",
            "-o",
            str(tmp_path / "models"),
        ],
    )
    assert result.exit_code == 0, result.output
    assert "Selected Model: logistic_regression" in result.output
    assert "Random Seed: 7" in result.output
    assert "Best Hyperparameters:" in result.output
