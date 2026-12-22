import numpy as np
import pandas as pd
import pytest

from mlengine import PreprocessingError
from mlengine.preprocessing import DataPreprocessor, FeatureEngineer


def test_preprocessor_handles_numeric_categorical_missing():
    df = pd.DataFrame(
        {
            "num": [1.0, 2.0, np.nan, 4.0],
            "cat": ["a", "b", None, "a"],
        }
    )
    prep = DataPreprocessor().fit(df)
    out = prep.transform(df)
    assert out.shape[0] == 4
    assert np.isfinite(out).all()
    result = prep.describe()
    assert result.numeric_columns == ["num"]
    assert result.categorical_columns == ["cat"]
    assert result.n_features_in == 2
    assert result.n_features_out == out.shape[1]
    assert len(result.feature_names) == out.shape[1]


def test_preprocessor_handles_unseen_categories():
    train = pd.DataFrame({"cat": ["a", "b", "a"], "num": [1, 2, 3]})
    test = pd.DataFrame({"cat": ["z"], "num": [5]})
    prep = DataPreprocessor().fit(train)
    out = prep.transform(test)
    assert out.shape == (1, prep.describe().n_features_out)


def test_date_feature_extraction():
    df = pd.DataFrame(
        {
            "when": pd.to_datetime(["2020-01-01", "2021-06-15", "2022-12-31"]),
            "value": [1, 2, 3],
        }
    )
    engineer = FeatureEngineer(extract_date_features=True)
    out = engineer.fit_transform(df)
    assert {"when_year", "when_month", "when_day", "value"} <= set(out.columns)
    assert "when" not in out.columns


def test_text_vectorization_is_fit_on_train_only():
    train = pd.DataFrame(
        {
            "text": [
                "machine learning is great and useful for data",
                "data science and machine learning models",
                "great models need good data for learning",
            ]
            * 5,
            "num": list(range(15)),
        }
    )
    test = pd.DataFrame({"text": ["unseen words only"], "num": [1]})
    prep = DataPreprocessor(text_features=True).fit(train)
    out = prep.transform(test)
    assert out.shape[1] == prep.describe().n_features_out
    assert prep.describe().text_columns == ["text"]


def test_transform_before_fit_raises():
    with pytest.raises(PreprocessingError, match="not been fitted"):
        DataPreprocessor().transform(pd.DataFrame({"a": [1]}))


def test_transform_missing_columns_raises():
    train = pd.DataFrame({"a": [1, 2, 3], "b": ["x", "y", "z"]})
    prep = DataPreprocessor().fit(train)
    with pytest.raises(PreprocessingError, match="Missing expected feature columns"):
        prep.transform(pd.DataFrame({"a": [1]}))


def test_fitting_non_dataframe_raises():
    with pytest.raises(PreprocessingError):
        DataPreprocessor().fit([[1, 2], [3, 4]])
