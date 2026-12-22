import json

import numpy as np
import pandas as pd
import pytest
from click.testing import CliRunner

import Click as mlcli_click
from mlengine import (
    ClassImbalanceHandler,
    ConfigurationError,
    DataPreprocessor,
    ExperimentConfig,
    FeatureEngineer,
    FeatureSelector,
    MLCLIPipeline,
    OutlierHandler,
    PreprocessingError,
    handle_duplicates,
)


def _config(dataset, target, task="classification", **kwargs):
    defaults = dict(
        task=task,
        dataset=str(dataset),
        target=target,
        test_size=0.2,
        save_model=False,
        log_file=None,
    )
    defaults.update(kwargs)
    return ExperimentConfig(**defaults)


def _toy_classification_frame(n=120):
    rng = np.random.default_rng(3)
    frame = pd.DataFrame(
        {
            "num": rng.normal(10, 3, size=n),
            "num2": rng.normal(-2, 1, size=n),
            "cat": rng.choice(["a", "b", "c"], size=n),
            "target": rng.choice(["yes", "no"], size=n),
        }
    )
    frame.loc[::12, "num"] = np.nan
    return frame


def test_missing_value_detection_and_median_imputation():
    frame = pd.DataFrame(
        {"num": [1.0, np.nan, 3.0, 100.0], "cat": ["a", None, "a", "b"]}
    )
    prep = DataPreprocessor(numeric_strategy="median").fit(frame)
    result = prep.describe()

    assert result.missing_values["total_missing"] == 2
    assert result.missing_values["columns"]["num"] == 1
    assert result.missing_values["columns"]["cat"] == 1
    out = prep.transform(frame)
    assert np.isfinite(out).all()
    assert "[✓] Missing values detected" in result.format_report()
    assert "[✓] Numerical imputation: Median" in result.format_report()


def test_categorical_encoding_and_numerical_scaling_options():
    frame = pd.DataFrame(
        {"num": [1.0, 2.0, 3.0, 4.0], "num2": [100.0, 200.0, 300.0, 400.0], "cat": ["a", "b", "a", "c"]}
    )
    onehot = DataPreprocessor(
        categorical_encoding="onehot", numeric_scaler="minmax"
    ).fit(frame)
    report = onehot.describe().format_report()
    assert "[✓] Categorical encoding: One-Hot" in report
    assert "[✓] Feature scaling: MinMaxScaler" in report
    out = onehot.transform(frame)
    assert out[:, :2].min() >= 0.0
    assert out[:, :2].max() <= 1.0

    ordinal = DataPreprocessor(
        categorical_encoding="ordinal", numeric_scaler="robust"
    ).fit(frame)
    report = ordinal.describe().format_report()
    assert "[✓] Categorical encoding: Ordinal" in report
    assert "[✓] Feature scaling: RobustScaler" in report
    out = ordinal.transform(pd.DataFrame({"num": [5.0], "num2": [500.0], "cat": ["unseen"]}))
    assert out.shape[1] == 3
    assert np.isfinite(out).all()

    unscaled = DataPreprocessor(scale_numeric=False).fit(frame)
    assert "[ ] Feature scaling: disabled" in unscaled.describe().format_report()


def test_duplicate_handling_drops_before_split(tmp_path):
    frame = _toy_classification_frame(60)
    frame = pd.concat([frame, frame.iloc[:10]], ignore_index=True)
    path = tmp_path / "dupes.csv"
    frame.to_csv(path, index=False)

    result = MLCLIPipeline(
        _config(path, "target", duplicate_strategy="drop", model_names=["logistic_regression"])
    ).run()
    assert result.data_summary["duplicate_rows_detected"] == 10
    assert result.data_summary["duplicate_rows_removed"] == 10
    assert result.data_summary["n_rows_used"] == 60
    assert result.preprocessing.split["train_rows"] + result.preprocessing.split["test_rows"] == 60
    assert "[✓] Duplicate handling: removed 10 duplicate row(s)" in result.preprocessing_report

    kept = MLCLIPipeline(
        _config(path, "target", duplicate_strategy="keep", model_names=["logistic_regression"])
    ).run()
    assert kept.data_summary["duplicate_rows_removed"] == 0
    assert kept.data_summary["n_rows_used"] == 70
    assert "[✓] Duplicate handling: kept 10 duplicate row(s)" in kept.preprocessing_report


def test_outlier_detection_and_clipping_use_training_bounds():
    train = pd.DataFrame({"x": [1.0, 2.0, 3.0, 4.0, 5.0, 100.0]})
    handler = OutlierHandler(method="iqr", action="detect").fit(train)
    info = handler.describe()
    assert info["total_outliers"] >= 1
    assert info["clipped_outliers"] == 0
    pd.testing.assert_frame_equal(handler.transform(train), train)

    clip = OutlierHandler(method="iqr", action="clip").fit(train)
    bounds = clip.bounds_["x"]
    out = clip.transform(pd.DataFrame({"x": [1000.0, -1000.0, 3.0]}))
    assert out["x"].iloc[0] == pytest.approx(bounds[1])
    assert out["x"].iloc[1] == pytest.approx(bounds[0])
    assert out["x"].iloc[2] == pytest.approx(3.0)
    assert clip.describe()["clipped_outliers"] >= 1

    zscore = OutlierHandler(method="zscore", action="detect", threshold=1.5).fit(train)
    assert zscore.describe()["total_outliers"] >= 1


def test_feature_selection_variance_univariate_and_mutual_info():
    rng = np.random.default_rng(1)
    X = pd.DataFrame(
        {
            "constant": [1.0] * 60,
            "noise": rng.normal(size=60),
            "signal": rng.normal(size=60),
            "cat": rng.choice(["a", "b"], size=60),
        }
    )
    y = (X["signal"] > 0).astype(int).to_numpy()

    variance = FeatureSelector(method="variance").fit(X[["constant", "noise"]])
    assert variance.support_.tolist() == [False, True]
    assert variance.transform(X[["constant", "noise"]]).shape[1] == 1

    for method in ("univariate", "mutual_info"):
        prep = DataPreprocessor(
            feature_selection=method,
            feature_selection_k=2,
            outlier_method="none",
        )
        prep.fit(X, y)
        transformed = prep.transform(X)
        result = prep.describe()
        assert transformed.shape[1] == 2
        assert result.feature_selection["n_features_after"] == 2
        assert result.feature_selection["method"] == method
        assert len(result.feature_names) == 2
        assert "[✓] Feature selection:" in result.format_report()

    prep_variance = DataPreprocessor(
        feature_selection="variance",
        numeric_scaler="standard",
    )
    prep_variance.fit(X)
    out = prep_variance.transform(X)
    # constant numeric column is removed by VarianceThreshold
    assert out.shape[1] < prep_variance.describe().feature_selection["n_features_before"]


def test_class_imbalance_handlers_touch_only_training_data():
    rng = np.random.default_rng(2)
    X = rng.normal(size=(40, 2))
    y = np.array([0] * 32 + [1] * 8)

    for strategy in ("oversample", "smote"):
        balanced_X, balanced_y, info = ClassImbalanceHandler(strategy).apply(X, y)
        assert info["applied"] is True
        assert info["before"] == {"0": 32, "1": 8}
        assert info["after"]["0"] == info["after"]["1"] == 32
        assert len(balanced_X) == len(balanced_y) == 64
        assert balanced_X.shape[1] == 2

    under_X, under_y, under_info = ClassImbalanceHandler("undersample", random_state=2).apply(X, y)
    assert under_info["after"] == {"0": 8, "1": 8}
    assert len(under_X) == len(under_y) == 16

    cw_X, cw_y, cw_info = ClassImbalanceHandler("class_weight").apply(X, y)
    assert cw_info["use_class_weight"] is True
    assert cw_info["applied"] is True
    assert len(cw_X) == len(cw_y) == 40
    np.testing.assert_array_equal(cw_y, y)


def test_imbalance_pipeline_only_changes_training_part(classification_csv):
    config = _config(
        classification_csv,
        "churn",
        imbalance_strategy="oversample",
        model_names=["logistic_regression"],
    )
    result = MLCLIPipeline(config).run()
    imbalance = result.preprocessing.imbalance_handling
    assert imbalance["strategy"] == "oversample"
    assert imbalance["applied"] is True
    assert imbalance["rows_after"] == len(imbalance["after"]) * max(imbalance["after"].values())
    assert len(set(imbalance["after"].values())) == 1
    assert (
        imbalance["rows_before"]
        == result.preprocessing.split["train_rows"]
    )
    assert "[✓] Class imbalance handling: Random oversampling" in result.preprocessing_report

    weighted = MLCLIPipeline(
        _config(
            classification_csv,
            "churn",
            imbalance_strategy="class_weight",
            model_names=["logistic_regression"],
        )
    ).run()
    assert weighted.model.class_weight == "balanced"
    assert "[✓] Class imbalance handling: class weights (balanced)" in weighted.preprocessing_report


def test_feature_engineering_cyclical_interactions_and_tfidf(tmp_path):
    n = 40
    frame = pd.DataFrame(
        {
            "when": pd.date_range("2024-01-01", periods=n).astype(str),
            "x": np.arange(n, dtype=float),
            "z": np.arange(n, dtype=float) * 2,
            "text": [f"long sentence about topic {i % 3} " * 3 for i in range(n)],
            "target": [0, 1] * (n // 2),
        }
    )
    engineer = FeatureEngineer(
        extract_date_features=True,
        date_cyclical_features=True,
        interaction_features=True,
        text_features=True,
        text_vectorizer="tfidf",
        max_text_features=10,
    )
    out = engineer.fit_transform(frame.drop(columns=["target"]))
    for col in ("when_year", "when_month_sin", "when_month_cos", "x_x_z"):
        assert col in out.columns
    prep = DataPreprocessor(
        date_cyclical_features=True,
        interaction_features=True,
        text_features=True,
        text_vectorizer="tfidf",
        max_text_features=10,
        outlier_method="none",
    )
    prep.fit(frame.drop(columns=["target"]))
    report = prep.describe().format_report()
    assert "[✓] Feature engineering:" in report
    assert prep.describe().feature_engineering["interaction_features"]


def test_preprocessing_report_has_all_required_lines(classification_csv):
    result = MLCLIPipeline(
        _config(
            classification_csv,
            "churn",
            numeric_strategy="median",
            categorical_encoding="onehot",
            numeric_scaler="standard",
            test_size=0.2,
            outlier_method="iqr",
            outlier_action="clip",
            feature_selection="variance",
            imbalance_strategy="oversample",
            model_names=["logistic_regression"],
        )
    ).run()
    report = result.preprocessing_report
    assert report == result.preprocessing.format_report()
    assert report.startswith("Preprocessing Pipeline\n\n")
    for line in (
        "[✓] Missing values detected",
        "[✓] Numerical imputation: Median",
        "[✓] Categorical imputation: Most Frequent",
        "[✓] Categorical encoding: One-Hot",
        "[✓] Feature scaling: StandardScaler",
        "[✓] Outlier detection: IQR",
        "[✓] Feature selection: Variance threshold",
        "[✓] Class imbalance handling: Random oversampling",
        "[✓] Duplicate handling:",
        "[✓] Train/Test split: 80/20",
        "[✓] Leakage prevention:",
    ):
        assert line in report
    assert result.show_preprocessing() == report
    json.dumps(result.to_dict())


def test_preprocessor_fitted_on_train_only_and_same_pipeline_for_test():
    train = pd.DataFrame({"num": [0.0, 0.0, 0.0, 10.0], "cat": ["a", "b", "a", "a"]})
    test = pd.DataFrame({"num": [1000.0, 2000.0], "cat": ["b", "unseen"]})
    prep = DataPreprocessor(numeric_strategy="median", outlier_method="none")
    train_out = prep.fit_transform(train, np.array([0, 1, 0, 1]))
    test_out = prep.transform(test)

    scaler = prep.column_transformer_.named_transformers_["num"].named_steps["scaler"]
    expected_mean = np.mean([0.0, 0.0, 0.0, 10.0])
    expected_std = np.std([0.0, 0.0, 0.0, 10.0])
    assert scaler.mean_[0] == pytest.approx(expected_mean)
    assert scaler.scale_[0] == pytest.approx(expected_std)
    # Test values are transformed with train statistics, not refit.
    assert test_out[0, 0] == pytest.approx((1000.0 - expected_mean) / expected_std)
    assert train_out.shape[1] == test_out.shape[1]
    assert prep.describe().leakage_prevention["fit_on"] in (
        "training_data_only",
        "training_split_only",
    )


def test_data_leakage_duplicates_not_shared_between_splits(tmp_path, classification_csv):
    frame = pd.read_csv(classification_csv)
    # Add exact duplicate copies that would otherwise cross the split boundary.
    doubled = pd.concat([frame, frame.iloc[:20]], ignore_index=True)
    path = tmp_path / "leak.csv"
    doubled.to_csv(path, index=False)
    result = MLCLIPipeline(
        _config(path, "churn", duplicate_strategy="drop", model_names=["logistic_regression"])
    ).run()
    split = result.preprocessing.split
    assert split["train_rows"] + split["test_rows"] == len(frame)
    assert result.preprocessing.leakage_prevention["duplicates_removed_before_split"] is True
    assert result.preprocessing.leakage_prevention["model_evaluated_on_untouched_test_split"] is True


def test_split_metadata_stratified(tmp_path):
    frame = _toy_classification_frame(100)
    path = tmp_path / "split.csv"
    frame.to_csv(path, index=False)
    result = MLCLIPipeline(
        _config(path, "target", test_size=0.25, model_names=["logistic_regression"])
    ).run()
    split = result.preprocessing.split
    assert split["test_size"] == 0.25
    assert split["train_rows"] == 75
    assert split["test_rows"] == 25
    assert split["stratified"] is True
    assert "[✓] Train/Test split: 75/25" in result.preprocessing_report


def test_config_validates_new_preprocessing_options():
    base = dict(task="classification", dataset="d.csv", target="y")
    bad_options = [
        {"numeric_strategy": "bogus"},
        {"categorical_strategy": "mean"},
        {"categorical_encoding": "base64"},
        {"numeric_scaler": "quantum"},
        {"duplicate_strategy": "explode"},
        {"outlier_method": "magic"},
        {"outlier_action": "drop"},
        {"outlier_threshold": 0},
        {"feature_selection": "magic"},
        {"feature_selection_k": 0},
        {"feature_selection_threshold": -1},
        {"imbalance_strategy": "magic"},
        {"text_vectorizer": "hash"},
    ]
    for option in bad_options:
        with pytest.raises(ConfigurationError):
            ExperimentConfig(**base, **option)


def test_cli_ml_run_prints_preprocessing_pipeline(classification_csv, tmp_path):
    runner = CliRunner()
    result = runner.invoke(
        mlcli_click.cli,
        [
            "ml-run",
            classification_csv,
            "churn",
            "--numeric-strategy",
            "median",
            "--imbalance-strategy",
            "class_weight",
            "-o",
            str(tmp_path / "models"),
        ],
    )
    assert result.exit_code == 0, result.output
    assert "Preprocessing Pipeline" in result.output
    assert "[✓] Missing values detected" in result.output
    assert "[✓] Numerical imputation: Median" in result.output
    assert "[✓] Categorical encoding: One-Hot" in result.output
    assert "[✓] Feature scaling: StandardScaler" in result.output
    assert "[✓] Train/Test split: 80/20" in result.output
    assert "[✓] Class imbalance handling: class weights (balanced)" in result.output
