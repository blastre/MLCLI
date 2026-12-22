"""Modular preprocessing: data validation, feature engineering and transformation."""

from __future__ import annotations

import re
from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin, clone
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .errors import PreprocessingError
from .result import PreprocessingResult

_DATE_PATTERN = re.compile(r"^\s*\d{4}[-/]\d{1,2}[-/]\d{1,2}")


class FeatureEngineer(BaseEstimator, TransformerMixin):
    """Deterministic, fit-time learned feature engineering for DataFrames.

    - Expands datetime / ISO-date-like columns into year, month and day parts.
    - Optionally vectorizes high-cardinality text columns with CountVectorizer.
    """

    def __init__(
        self,
        extract_date_features: bool = True,
        text_features: bool = False,
        max_text_features: int = 100,
    ):
        self.extract_date_features = extract_date_features
        self.text_features = text_features
        self.max_text_features = max_text_features

    # ------------------------------------------------------------------ helpers
    @staticmethod
    def _is_date_like_object(series: pd.Series) -> bool:
        non_null = series.dropna()
        if non_null.empty:
            return False
        sample = non_null.astype(str).head(50)
        if not sample.map(lambda v: bool(_DATE_PATTERN.match(v))).all():
            return False
        parsed = pd.to_datetime(non_null, errors="coerce")
        return bool(parsed.notna().mean() >= 0.9)

    @staticmethod
    def _is_string_column(series: pd.Series) -> bool:
        if pd.api.types.is_datetime64_any_dtype(series):
            return False
        if pd.api.types.is_numeric_dtype(series) or pd.api.types.is_bool_dtype(series):
            return False
        return pd.api.types.is_string_dtype(series) or series.dtype == object

    def _detect_columns(self, X: pd.DataFrame) -> tuple[list[str], list[str], list[str]]:
        date_cols: list[str] = []
        text_cols: list[str] = []
        for col in X.columns:
            series = X[col]
            if pd.api.types.is_datetime64_any_dtype(series):
                date_cols.append(col)
                continue
            if self.extract_date_features and self._is_string_column(series):
                if self._is_date_like_object(series):
                    date_cols.append(col)
                    continue
            if self.text_features and self._is_string_column(series):
                non_null = series.dropna().astype(str)
                if not non_null.empty and (
                    series.nunique(dropna=True) > 20
                    or float(non_null.str.len().mean()) > 25
                ):
                    text_cols.append(col)
        return date_cols, text_cols

    # ------------------------------------------------------------------ sklearn
    def fit(self, X: pd.DataFrame, y: Any = None) -> "FeatureEngineer":
        if not isinstance(X, pd.DataFrame):
            raise PreprocessingError("FeatureEngineer expects a pandas DataFrame.")
        X = X.copy()
        self.feature_columns_in_ = list(X.columns)
        self.date_columns_ = []
        self.text_columns_ = []
        self.text_vectorizers_: dict[str, CountVectorizer] = {}

        date_cols, text_cols = self._detect_columns(X)
        self.date_columns_ = date_cols
        self.text_columns_ = text_cols

        for col in date_cols:
            parsed = pd.to_datetime(X[col], errors="coerce")
            if parsed.notna().sum() == 0:
                # Column was flagged but could not actually be parsed; ignore it.
                self.date_columns_.remove(col)
                continue
        for col in self.text_columns_:
            vectorizer = CountVectorizer(max_features=self.max_text_features)
            try:
                vectorizer.fit(X[col].fillna("").astype(str))
            except ValueError as exc:
                raise PreprocessingError(
                    f"Text vectorization failed for column {col!r}: {exc}", cause=exc
                ) from exc
            self.text_vectorizers_[col] = vectorizer
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        if not isinstance(X, pd.DataFrame):
            raise PreprocessingError("FeatureEngineer expects a pandas DataFrame.")
        X = X.copy()
        missing = [c for c in self.feature_columns_in_ if c not in X.columns]
        if missing:
            raise PreprocessingError(f"Missing expected feature columns: {missing}.")
        X = X.loc[:, self.feature_columns_in_]

        for col in self.date_columns_:
            parsed = pd.to_datetime(X[col], errors="coerce")
            X[f"{col}_year"] = parsed.dt.year
            X[f"{col}_month"] = parsed.dt.month
            X[f"{col}_day"] = parsed.dt.day
            X = X.drop(columns=[col])

        for col in self.text_columns_:
            vectorizer = self.text_vectorizers_[col]
            try:
                matrix = vectorizer.transform(X[col].fillna("").astype(str))
            except Exception as exc:
                raise PreprocessingError(
                    f"Text transform failed for column {col!r}: {exc}", cause=exc
                ) from exc
            names = [
                f"{col}_{feat}" for feat in vectorizer.get_feature_names_out()
            ]
            text_df = pd.DataFrame(
                matrix.toarray(), columns=names, index=X.index
            )
            X = pd.concat([X.drop(columns=[col]), text_df], axis=1)
        return X

    def get_feature_names_out(self, input_features: Any = None) -> np.ndarray:
        names: list[str] = []
        for col in self.feature_columns_in_:
            if col in self.date_columns_:
                names.extend([f"{col}_year", f"{col}_month", f"{col}_day"])
            elif col in self.text_columns_:
                names.extend(
                    [
                        f"{col}_{feat}"
                        for feat in self.text_vectorizers_[col].get_feature_names_out()
                    ]
                )
            else:
                names.append(col)
        return np.asarray(names, dtype=object)


class DataPreprocessor(BaseEstimator, TransformerMixin):
    """Full preprocessing component: feature engineering + imputation/encoding/scaling."""

    def __init__(
        self,
        numeric_strategy: str = "mean",
        categorical_strategy: str = "most_frequent",
        scale_numeric: bool = True,
        extract_date_features: bool = True,
        text_features: bool = False,
        max_text_features: int = 100,
    ):
        self.numeric_strategy = numeric_strategy
        self.categorical_strategy = categorical_strategy
        self.scale_numeric = scale_numeric
        self.extract_date_features = extract_date_features
        self.text_features = text_features
        self.max_text_features = max_text_features

    def _build_column_transformer(self, X: pd.DataFrame) -> ColumnTransformer:
        numeric_cols = [
            c
            for c in X.columns
            if pd.api.types.is_numeric_dtype(X[c]) and not pd.api.types.is_bool_dtype(X[c])
        ]
        categorical_cols = [c for c in X.columns if c not in numeric_cols]
        self.numeric_columns_ = numeric_cols
        self.categorical_columns_ = categorical_cols

        transformers = []
        if numeric_cols:
            numeric_steps: list[tuple[str, Any]] = [
                (
                    "imputer",
                    SimpleImputer(
                        strategy=self.numeric_strategy, keep_empty_features=True
                    ),
                )
            ]
            if self.scale_numeric:
                numeric_steps.append(("scaler", StandardScaler()))
            transformers.append(("num", Pipeline(numeric_steps), numeric_cols))
        if categorical_cols:
            categorical_steps: list[tuple[str, Any]] = [
                (
                    "imputer",
                    SimpleImputer(
                        strategy=self.categorical_strategy,
                        keep_empty_features=True,
                    ),
                ),
                (
                    "encoder",
                    OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                ),
            ]
            transformers.append(
                ("cat", Pipeline(categorical_steps), categorical_cols)
            )
        if not transformers:
            raise PreprocessingError("No usable numeric or categorical feature columns found.")

        return ColumnTransformer(
            transformers=transformers,
            remainder="drop",
            sparse_threshold=0.0,
        )

    def fit(self, X: pd.DataFrame, y: Any = None) -> "DataPreprocessor":
        if not isinstance(X, pd.DataFrame):
            raise PreprocessingError("DataPreprocessor expects a pandas DataFrame.")
        if X.empty:
            raise PreprocessingError("Cannot fit preprocessor on an empty DataFrame.")
        try:
            self.feature_engineer_ = FeatureEngineer(
                extract_date_features=self.extract_date_features,
                text_features=self.text_features,
                max_text_features=self.max_text_features,
            )
            engineered = self.feature_engineer_.fit_transform(X)
            self.column_transformer_ = self._build_column_transformer(engineered)
            self.column_transformer_.fit(engineered)
        except PreprocessingError:
            raise
        except Exception as exc:
            raise PreprocessingError(
                f"Failed to fit preprocessor: {exc}", cause=exc
            ) from exc

        self.feature_names_in_ = list(X.columns)
        self.feature_names_out_ = self._resolve_feature_names(engineered)
        self.n_features_in_ = int(len(self.feature_names_in_))
        self.n_features_out_ = int(len(self.feature_names_out_))
        return self

    def transform(self, X: pd.DataFrame) -> np.ndarray:
        if not hasattr(self, "column_transformer_"):
            raise PreprocessingError("Preprocessor has not been fitted yet.")
        if not isinstance(X, pd.DataFrame):
            raise PreprocessingError("DataPreprocessor expects a pandas DataFrame.")
        try:
            engineered = self.feature_engineer_.transform(X)
            transformed = self.column_transformer_.transform(engineered)
        except PreprocessingError:
            raise
        except Exception as exc:
            raise PreprocessingError(
                f"Failed to transform features: {exc}", cause=exc
            ) from exc
        return np.asarray(transformed)

    def fit_transform(self, X: pd.DataFrame, y: Any = None, **fit_params: Any) -> np.ndarray:
        self.fit(X, y)
        return self.transform(X)

    def _resolve_feature_names(self, engineered: pd.DataFrame) -> list[str]:
        try:
            names = self.column_transformer_.get_feature_names_out()
            return [str(name) for name in names]
        except Exception:
            try:
                n_out = int(self.column_transformer_.transform(engineered).shape[1])
            except Exception:
                n_out = 1
            return [f"feature_{i}" for i in range(n_out)]

    def get_feature_names_out(self, input_features: Any = None) -> np.ndarray:
        if hasattr(self, "feature_names_out_"):
            return np.asarray(self.feature_names_out_, dtype=object)
        return np.asarray(self.feature_names_in_, dtype=object)

    def describe(self) -> PreprocessingResult:
        if not hasattr(self, "column_transformer_"):
            raise PreprocessingError("Preprocessor has not been fitted yet.")
        steps: list[str] = []
        if self.extract_date_features and self.feature_engineer_.date_columns_:
            steps.append("date_feature_extraction")
        if self.text_features and self.feature_engineer_.text_columns_:
            steps.append("text_vectorization")
        steps.append(f"numeric_imputation:{self.numeric_strategy}")
        if self.scale_numeric:
            steps.append("numeric_scaling:standard")
        steps.append(f"categorical_imputation:{self.categorical_strategy}")
        steps.append("categorical_encoding:onehot")

        return PreprocessingResult(
            transformer=self,
            numeric_columns=list(self.numeric_columns_),
            categorical_columns=list(self.categorical_columns_),
            text_columns=list(self.feature_engineer_.text_columns_),
            date_columns=list(self.feature_engineer_.date_columns_),
            feature_names=list(self.feature_names_out_),
            steps=steps,
            feature_engineering={
                "date_features": list(self.feature_engineer_.date_columns_),
                "text_features": list(self.feature_engineer_.text_columns_),
                "enabled_text_vectorization": bool(self.text_features),
            },
            n_features_in=self.n_features_in_,
            n_features_out=self.n_features_out_,
        )


def build_preprocessor_from_config(config: Any) -> DataPreprocessor:
    """Create a fresh preprocessor from an :class:`ExperimentConfig`."""
    return DataPreprocessor(
        numeric_strategy=config.numeric_strategy,
        categorical_strategy=config.categorical_strategy,
        scale_numeric=config.scale_numeric,
        extract_date_features=config.extract_date_features,
        text_features=config.text_features,
        max_text_features=config.max_text_features,
    )
