"""Configurable, inspectable preprocessing and feature engineering."""

from __future__ import annotations

import re
from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.feature_selection import (
    SelectKBest,
    VarianceThreshold,
    f_classif,
    f_regression,
    mutual_info_classif,
    mutual_info_regression,
)
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (
    MinMaxScaler,
    OneHotEncoder,
    OrdinalEncoder,
    RobustScaler,
    StandardScaler,
)

from .errors import PreprocessingError
from .result import PreprocessingResult

_DATE_PATTERN = re.compile(r"^\s*\d{4}[-/]\d{1,2}[-/]\d{1,2}")

NUMERIC_STRATEGIES = ("mean", "median", "most_frequent", "constant")
CATEGORICAL_STRATEGIES = ("most_frequent", "constant")
CATEGORICAL_ENCODINGS = ("onehot", "ordinal")
NUMERIC_SCALERS = ("standard", "minmax", "robust", "none")
OUTLIER_METHODS = ("none", "iqr", "zscore")
OUTLIER_ACTIONS = ("detect", "clip", "none")
FEATURE_SELECTION_METHODS = ("none", "variance", "univariate", "mutual_info")
TEXT_VECTORIZERS = ("count", "tfidf")


def _normalise(value: Any) -> str:
    return str(value).strip().lower()


def handle_duplicates(
    frame: pd.DataFrame, strategy: str = "drop"
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Detect exact duplicate rows and optionally remove them.

    Duplicate handling happens *before* the train/test split so identical rows
    cannot leak from the training partition into the evaluation partition.
    """
    if not isinstance(frame, pd.DataFrame):
        raise PreprocessingError("Duplicate handling expects a pandas DataFrame.")
    strategy = _normalise(strategy)
    if strategy not in ("drop", "keep"):
        raise PreprocessingError(
            f"Unknown duplicate strategy {strategy!r}. Expected 'drop' or 'keep'."
        )
    detected = int(frame.duplicated().sum())
    removed = 0
    cleaned = frame
    if strategy == "drop" and detected:
        cleaned = frame.drop_duplicates().reset_index(drop=True)
        removed = int(len(frame) - len(cleaned))
    info = {
        "strategy": strategy,
        "detected": detected,
        "removed": removed,
        "remaining": int(detected - removed),
    }
    return cleaned, info


class FeatureEngineer(BaseEstimator, TransformerMixin):
    """Deterministic, fit-time learned feature engineering for DataFrames.

    - Expands datetime / ISO-date-like columns into year, month and day parts
      and optionally cyclical month/day encodings.
    - Optionally vectorizes high-cardinality text columns with CountVectorizer
      or TfidfVectorizer, fitted on training data only.
    - Optionally creates pairwise numeric interaction features.
    """

    def __init__(
        self,
        extract_date_features: bool = True,
        text_features: bool = False,
        max_text_features: int = 100,
        date_cyclical_features: bool = False,
        interaction_features: bool = False,
        text_vectorizer: str = "count",
    ):
        self.extract_date_features = extract_date_features
        self.text_features = text_features
        self.max_text_features = max_text_features
        self.date_cyclical_features = date_cyclical_features
        self.interaction_features = interaction_features
        self.text_vectorizer = text_vectorizer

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

    @staticmethod
    def _is_numeric_column(series: pd.Series) -> bool:
        return bool(
            pd.api.types.is_numeric_dtype(series)
            and not pd.api.types.is_bool_dtype(series)
        )

    def _detect_columns(self, X: pd.DataFrame) -> tuple[list[str], list[str]]:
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
        vectorizer_name = _normalise(self.text_vectorizer)
        if vectorizer_name not in TEXT_VECTORIZERS:
            raise PreprocessingError(
                f"Unknown text_vectorizer {self.text_vectorizer!r}. "
                f"Expected one of {TEXT_VECTORIZERS}."
            )
        X = X.copy()
        self.feature_columns_in_ = list(X.columns)
        self.date_columns_: list[str] = []
        self.text_columns_: list[str] = []
        self.text_vectorizers_: dict[str, Any] = {}
        self.interaction_pairs_: list[tuple[str, str]] = []

        date_cols, text_cols = self._detect_columns(X)
        for col in date_cols:
            parsed = pd.to_datetime(X[col], errors="coerce")
            if parsed.notna().sum() == 0:
                continue
            self.date_columns_.append(col)
        self.text_columns_ = text_cols

        for col in self.text_columns_:
            if vectorizer_name == "tfidf":
                vectorizer = TfidfVectorizer(max_features=self.max_text_features)
            else:
                vectorizer = CountVectorizer(max_features=self.max_text_features)
            try:
                vectorizer.fit(X[col].fillna("").astype(str))
            except ValueError as exc:
                raise PreprocessingError(
                    f"Text vectorization failed for column {col!r}: {exc}", cause=exc
                ) from exc
            self.text_vectorizers_[col] = vectorizer

        if self.interaction_features:
            numeric_cols = [
                col
                for col in X.columns
                if col not in self.date_columns_
                and col not in self.text_columns_
                and self._is_numeric_column(X[col])
            ]
            pairs: list[tuple[str, str]] = []
            for i, left in enumerate(numeric_cols):
                for right in numeric_cols[i + 1 :]:
                    pairs.append((left, right))
                    if len(pairs) >= 20:
                        break
                if len(pairs) >= 20:
                    break
            self.interaction_pairs_ = pairs
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        if not isinstance(X, pd.DataFrame):
            raise PreprocessingError("FeatureEngineer expects a pandas DataFrame.")
        if not hasattr(self, "feature_columns_in_"):
            raise PreprocessingError("FeatureEngineer has not been fitted yet.")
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
            if self.date_cyclical_features:
                month = parsed.dt.month.astype(float)
                day = parsed.dt.day.astype(float)
                X[f"{col}_month_sin"] = np.sin(2 * np.pi * month / 12.0)
                X[f"{col}_month_cos"] = np.cos(2 * np.pi * month / 12.0)
                X[f"{col}_day_sin"] = np.sin(2 * np.pi * day / 31.0)
                X[f"{col}_day_cos"] = np.cos(2 * np.pi * day / 31.0)
            X = X.drop(columns=[col])

        for col in self.text_columns_:
            vectorizer = self.text_vectorizers_[col]
            try:
                matrix = vectorizer.transform(X[col].fillna("").astype(str))
            except Exception as exc:
                raise PreprocessingError(
                    f"Text transform failed for column {col!r}: {exc}", cause=exc
                ) from exc
            names = [f"{col}_{feat}" for feat in vectorizer.get_feature_names_out()]
            text_df = pd.DataFrame(matrix.toarray(), columns=names, index=X.index)
            X = pd.concat([X.drop(columns=[col]), text_df], axis=1)

        for left, right in self.interaction_pairs_:
            X[f"{left}_x_{right}"] = X[left] * X[right]
        return X

    def get_feature_names_out(self, input_features: Any = None) -> np.ndarray:
        names: list[str] = []
        for col in self.feature_columns_in_:
            if col in self.date_columns_:
                names.extend([f"{col}_year", f"{col}_month", f"{col}_day"])
                if self.date_cyclical_features:
                    names.extend(
                        [
                            f"{col}_month_sin",
                            f"{col}_month_cos",
                            f"{col}_day_sin",
                            f"{col}_day_cos",
                        ]
                    )
            elif col in self.text_columns_:
                names.extend(
                    [
                        f"{col}_{feat}"
                        for feat in self.text_vectorizers_[col].get_feature_names_out()
                    ]
                )
            else:
                names.append(col)
        for left, right in self.interaction_pairs_:
            names.append(f"{left}_x_{right}")
        return np.asarray(names, dtype=object)


class OutlierHandler(BaseEstimator, TransformerMixin):
    """Detect and optionally clip numeric outliers using train-learned bounds."""

    def __init__(
        self,
        method: str = "iqr",
        action: str = "detect",
        threshold: float | None = None,
    ):
        self.method = method
        self.action = action
        self.threshold = threshold

    def _validate(self) -> tuple[str, str]:
        method = _normalise(self.method)
        action = _normalise(self.action)
        if method not in OUTLIER_METHODS:
            raise PreprocessingError(
                f"Unknown outlier_method {self.method!r}. "
                f"Expected one of {OUTLIER_METHODS}."
            )
        if action not in OUTLIER_ACTIONS:
            raise PreprocessingError(
                f"Unknown outlier_action {self.action!r}. "
                f"Expected one of {OUTLIER_ACTIONS}."
            )
        if self.threshold is not None:
            if isinstance(self.threshold, bool) or not isinstance(
                self.threshold, (int, float)
            ):
                raise PreprocessingError("outlier threshold must be a positive number.")
            if float(self.threshold) <= 0:
                raise PreprocessingError("outlier threshold must be greater than 0.")
        return method, action

    def fit(self, X: pd.DataFrame, y: Any = None) -> "OutlierHandler":
        if not isinstance(X, pd.DataFrame):
            raise PreprocessingError("OutlierHandler expects a pandas DataFrame.")
        method, action = self._validate()
        self.method_ = method
        self.action_ = action
        self.feature_columns_in_ = list(X.columns)
        self.numeric_columns_ = [
            col
            for col in X.columns
            if pd.api.types.is_numeric_dtype(X[col])
            and not pd.api.types.is_bool_dtype(X[col])
        ]
        self.bounds_: dict[str, tuple[float, float]] = {}
        self.outlier_counts_: dict[str, int] = {}
        self.total_outliers_ = 0
        self.threshold_used_: float | None = None

        if method == "none" or action == "none":
            return self

        if method == "iqr":
            multiplier = float(self.threshold) if self.threshold is not None else 1.5
        else:
            multiplier = float(self.threshold) if self.threshold is not None else 3.0
        self.threshold_used_ = multiplier

        for col in self.numeric_columns_:
            series = pd.to_numeric(X[col], errors="coerce").astype(float)
            if method == "iqr":
                q1 = float(series.quantile(0.25))
                q3 = float(series.quantile(0.75))
                iqr = q3 - q1
                lower = q1 - multiplier * iqr
                upper = q3 + multiplier * iqr
            else:
                mean = float(series.mean())
                std = float(series.std(ddof=0))
                if not np.isfinite(std):
                    std = 0.0
                lower = mean - multiplier * std
                upper = mean + multiplier * std
            if not (np.isfinite(lower) and np.isfinite(upper)):
                continue
            self.bounds_[col] = (float(lower), float(upper))
            mask = series.notna() & ((series < lower) | (series > upper))
            count = int(mask.sum())
            self.outlier_counts_[col] = count
            self.total_outliers_ += count
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        if not hasattr(self, "bounds_"):
            raise PreprocessingError("OutlierHandler has not been fitted yet.")
        if not isinstance(X, pd.DataFrame):
            raise PreprocessingError("OutlierHandler expects a pandas DataFrame.")
        missing = [c for c in self.feature_columns_in_ if c not in X.columns]
        if missing:
            raise PreprocessingError(f"Missing expected feature columns: {missing}.")
        X = X.copy()
        if self.action_ == "clip":
            for col, (lower, upper) in self.bounds_.items():
                if col in X.columns:
                    X[col] = pd.to_numeric(X[col], errors="coerce").clip(
                        lower=lower, upper=upper
                    )
        return X

    def describe(self) -> dict[str, Any]:
        if not hasattr(self, "bounds_"):
            return {}
        return {
            "method": self.method_,
            "action": self.action_,
            "threshold": self.threshold_used_,
            "numeric_columns": list(self.numeric_columns_),
            "bounds": {k: [v[0], v[1]] for k, v in self.bounds_.items()},
            "outlier_counts": dict(self.outlier_counts_),
            "total_outliers": int(self.total_outliers_),
            "clipped_outliers": int(self.total_outliers_)
            if self.action_ == "clip"
            else 0,
        }


class FeatureSelector(BaseEstimator, TransformerMixin):
    """Select features after transformation using train-fitted selectors."""

    def __init__(
        self,
        method: str = "none",
        k: int | None = None,
        threshold: float = 0.0,
        task: str = "classification",
        random_state: int = 42,
    ):
        self.method = method
        self.k = k
        self.threshold = threshold
        self.task = task
        self.random_state = random_state

    def fit(self, X: Any, y: Any = None) -> "FeatureSelector":
        method = _normalise(self.method)
        if method not in FEATURE_SELECTION_METHODS:
            raise PreprocessingError(
                f"Unknown feature_selection {self.method!r}. "
                f"Expected one of {FEATURE_SELECTION_METHODS}."
            )
        X_arr = np.asarray(X)
        if X_arr.ndim == 1:
            X_arr = X_arr.reshape(-1, 1)
        n_features = int(X_arr.shape[1])
        self.method_ = method
        self.n_features_in_ = n_features
        self.selector_: Any = None
        self.support_ = np.ones(n_features, dtype=bool)
        self.selected_indices_ = np.arange(n_features)

        if method == "none":
            return self

        if method == "variance":
            selector: Any = VarianceThreshold(threshold=float(self.threshold))
        else:
            if y is None:
                raise PreprocessingError(
                    f"Feature selection method {method!r} requires the target y."
                )
            y_arr = np.asarray(y)
            if len(y_arr) != X_arr.shape[0]:
                raise PreprocessingError(
                    "Feature selection received mismatched X and y lengths."
                )
            if self.k is None:
                k = min(10, n_features)
            else:
                if isinstance(self.k, bool) or not isinstance(self.k, int):
                    raise PreprocessingError(
                        "feature_selection_k must be a positive integer or None."
                    )
                if self.k < 1:
                    raise PreprocessingError(
                        "feature_selection_k must be a positive integer or None."
                    )
                k = min(int(self.k), n_features)
            if method == "univariate":
                score_func = (
                    f_classif if self.task == "classification" else f_regression
                )
            else:
                score_func = (
                    mutual_info_classif
                    if self.task == "classification"
                    else mutual_info_regression
                )
            selector = SelectKBest(score_func=score_func, k=k)

        try:
            import warnings

            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                selector.fit(X_arr, y)
            support = np.asarray(selector.get_support(), dtype=bool)
        except Exception as exc:
            raise PreprocessingError(
                f"Feature selection ({method}) failed: {exc}", cause=exc
            ) from exc
        if not support.any():
            raise PreprocessingError(
                f"Feature selection ({method}) removed every feature."
            )
        self.selector_ = selector
        self.support_ = support
        self.selected_indices_ = np.flatnonzero(support)
        return self

    def transform(self, X: Any) -> np.ndarray:
        if not hasattr(self, "selector_"):
            raise PreprocessingError("FeatureSelector has not been fitted yet.")
        X_arr = np.asarray(X)
        if self.selector_ is None:
            return X_arr
        return np.asarray(self.selector_.transform(X_arr))


class DataPreprocessor(BaseEstimator, TransformerMixin):
    """Full configurable preprocessing component.

    Pipeline order (all statistics learned on training data only):

    feature engineering -> outlier detection/clipping -> missing imputation ->
    categorical encoding -> numerical scaling -> feature selection.
    """

    def __init__(
        self,
        numeric_strategy: str = "mean",
        categorical_strategy: str = "most_frequent",
        scale_numeric: bool = True,
        extract_date_features: bool = True,
        text_features: bool = False,
        max_text_features: int = 100,
        categorical_encoding: str = "onehot",
        numeric_scaler: str = "standard",
        outlier_method: str = "iqr",
        outlier_action: str = "detect",
        outlier_threshold: float | None = None,
        feature_selection: str = "none",
        feature_selection_k: int | None = None,
        feature_selection_threshold: float = 0.0,
        task: str = "classification",
        date_cyclical_features: bool = False,
        interaction_features: bool = False,
        text_vectorizer: str = "count",
    ):
        self.numeric_strategy = numeric_strategy
        self.categorical_strategy = categorical_strategy
        self.scale_numeric = scale_numeric
        self.extract_date_features = extract_date_features
        self.text_features = text_features
        self.max_text_features = max_text_features
        self.categorical_encoding = categorical_encoding
        self.numeric_scaler = numeric_scaler
        self.outlier_method = outlier_method
        self.outlier_action = outlier_action
        self.outlier_threshold = outlier_threshold
        self.feature_selection = feature_selection
        self.feature_selection_k = feature_selection_k
        self.feature_selection_threshold = feature_selection_threshold
        self.task = task
        self.date_cyclical_features = date_cyclical_features
        self.interaction_features = interaction_features
        self.text_vectorizer = text_vectorizer

    def _validate_settings(self) -> None:
        if not isinstance(self.numeric_strategy, str) or _normalise(
            self.numeric_strategy
        ) not in NUMERIC_STRATEGIES:
            raise PreprocessingError(
                f"Unknown numeric_strategy {self.numeric_strategy!r}. "
                f"Expected one of {NUMERIC_STRATEGIES}."
            )
        if not isinstance(self.categorical_strategy, str) or _normalise(
            self.categorical_strategy
        ) not in CATEGORICAL_STRATEGIES:
            raise PreprocessingError(
                f"Unknown categorical_strategy {self.categorical_strategy!r}. "
                f"Expected one of {CATEGORICAL_STRATEGIES}."
            )
        if not isinstance(self.categorical_encoding, str) or _normalise(
            self.categorical_encoding
        ) not in CATEGORICAL_ENCODINGS:
            raise PreprocessingError(
                f"Unknown categorical_encoding {self.categorical_encoding!r}. "
                f"Expected one of {CATEGORICAL_ENCODINGS}."
            )
        if not isinstance(self.numeric_scaler, str) or _normalise(
            self.numeric_scaler
        ) not in NUMERIC_SCALERS:
            raise PreprocessingError(
                f"Unknown numeric_scaler {self.numeric_scaler!r}. "
                f"Expected one of {NUMERIC_SCALERS}."
            )
        if not isinstance(self.scale_numeric, bool):
            raise PreprocessingError("scale_numeric must be a boolean.")
        if not isinstance(self.extract_date_features, bool):
            raise PreprocessingError("extract_date_features must be a boolean.")
        if not isinstance(self.text_features, bool):
            raise PreprocessingError("text_features must be a boolean.")
        if not isinstance(self.date_cyclical_features, bool):
            raise PreprocessingError("date_cyclical_features must be a boolean.")
        if not isinstance(self.interaction_features, bool):
            raise PreprocessingError("interaction_features must be a boolean.")
        if isinstance(self.outlier_threshold, bool):
            raise PreprocessingError("outlier_threshold must be a positive number.")
        if isinstance(self.feature_selection_k, bool):
            raise PreprocessingError(
                "feature_selection_k must be a positive integer or None."
            )
        if not isinstance(self.feature_selection_threshold, (int, float)) or (
            self.feature_selection_threshold < 0
        ):
            raise PreprocessingError(
                "feature_selection_threshold must be a non-negative number."
            )
        if _normalise(self.feature_selection) not in FEATURE_SELECTION_METHODS:
            raise PreprocessingError(
                f"Unknown feature_selection {self.feature_selection!r}. "
                f"Expected one of {FEATURE_SELECTION_METHODS}."
            )
        if _normalise(self.text_vectorizer) not in TEXT_VECTORIZERS:
            raise PreprocessingError(
                f"Unknown text_vectorizer {self.text_vectorizer!r}. "
                f"Expected one of {TEXT_VECTORIZERS}."
            )

    def _build_column_transformer(self, X: pd.DataFrame) -> ColumnTransformer:
        numeric_cols = [
            c
            for c in X.columns
            if pd.api.types.is_numeric_dtype(X[c])
            and not pd.api.types.is_bool_dtype(X[c])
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
                        strategy=_normalise(self.numeric_strategy),
                        keep_empty_features=True,
                    ),
                )
            ]
            scaler_name = _normalise(self.numeric_scaler)
            if self.scale_numeric and scaler_name != "none":
                scaler: Any
                if scaler_name == "minmax":
                    scaler = MinMaxScaler()
                elif scaler_name == "robust":
                    scaler = RobustScaler()
                else:
                    scaler = StandardScaler()
                numeric_steps.append(("scaler", scaler))
            transformers.append(("num", Pipeline(numeric_steps), numeric_cols))
        if categorical_cols:
            encoding = _normalise(self.categorical_encoding)
            encoder: Any
            if encoding == "ordinal":
                encoder = OrdinalEncoder(
                    handle_unknown="use_encoded_value",
                    unknown_value=-1,
                    encoded_missing_value=-1,
                )
            else:
                encoder = OneHotEncoder(
                    handle_unknown="ignore", sparse_output=False
                )
            categorical_steps: list[tuple[str, Any]] = [
                (
                    "imputer",
                    SimpleImputer(
                        strategy=_normalise(self.categorical_strategy),
                        keep_empty_features=True,
                    ),
                ),
                ("encoder", encoder),
            ]
            transformers.append(
                ("cat", Pipeline(categorical_steps), categorical_cols)
            )
        if not transformers:
            raise PreprocessingError(
                "No usable numeric or categorical feature columns found."
            )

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
        self._validate_settings()

        missing_per_column = X.isna().sum()
        self.missing_values_ = {
            "total_missing": int(missing_per_column.sum()),
            "columns": {str(c): int(v) for c, v in missing_per_column.items()},
            "columns_with_missing": [
                str(c) for c, v in missing_per_column.items() if int(v) > 0
            ],
            "missing_pct": float(
                (missing_per_column.sum() / X.size * 100.0) if X.size else 0.0
            ),
        }

        try:
            self.feature_engineer_ = FeatureEngineer(
                extract_date_features=self.extract_date_features,
                text_features=self.text_features,
                max_text_features=self.max_text_features,
                date_cyclical_features=self.date_cyclical_features,
                interaction_features=self.interaction_features,
                text_vectorizer=self.text_vectorizer,
            )
            engineered = self.feature_engineer_.fit_transform(X)

            self.outlier_handler_ = OutlierHandler(
                method=self.outlier_method,
                action=self.outlier_action,
                threshold=self.outlier_threshold,
            )
            self.outlier_handler_.fit(engineered)
            engineered_clean = self.outlier_handler_.transform(engineered)

            self.column_transformer_ = self._build_column_transformer(engineered_clean)
            self.column_transformer_.fit(engineered_clean)
            base_names = self._resolve_base_feature_names(engineered_clean)

            transformed = np.asarray(self.column_transformer_.transform(engineered_clean))
            self.feature_selector_ = FeatureSelector(
                method=self.feature_selection,
                k=self.feature_selection_k,
                threshold=self.feature_selection_threshold,
                task=self.task,
            )
            self.feature_selector_.fit(transformed, y)
            support = np.asarray(self.feature_selector_.support_, dtype=bool)
            self.base_feature_names_ = base_names
            self.feature_names_out_ = [
                name for name, keep in zip(base_names, support) if keep
            ]
        except PreprocessingError:
            raise
        except Exception as exc:
            raise PreprocessingError(
                f"Failed to fit preprocessor: {exc}", cause=exc
            ) from exc

        self.feature_names_in_ = list(X.columns)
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
            engineered_clean = self.outlier_handler_.transform(engineered)
            transformed = self.column_transformer_.transform(engineered_clean)
            selected = self.feature_selector_.transform(transformed)
        except PreprocessingError:
            raise
        except Exception as exc:
            raise PreprocessingError(
                f"Failed to transform features: {exc}", cause=exc
            ) from exc
        return np.asarray(selected)

    def fit_transform(self, X: pd.DataFrame, y: Any = None, **fit_params: Any) -> np.ndarray:
        self.fit(X, y)
        return self.transform(X)

    def _resolve_base_feature_names(self, engineered: pd.DataFrame) -> list[str]:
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

    def describe(
        self,
        *,
        duplicates: dict[str, Any] | None = None,
        split: dict[str, Any] | None = None,
        imbalance_handling: dict[str, Any] | None = None,
        leakage_prevention: dict[str, Any] | None = None,
    ) -> PreprocessingResult:
        if not hasattr(self, "column_transformer_"):
            raise PreprocessingError("Preprocessor has not been fitted yet.")

        steps: list[str] = []
        if self.extract_date_features and self.feature_engineer_.date_columns_:
            steps.append("date_feature_extraction")
        if self.text_features and self.feature_engineer_.text_columns_:
            steps.append("text_vectorization")
        if (
            self.interaction_features
            and self.feature_engineer_.interaction_pairs_
        ):
            steps.append("interaction_feature_generation")
        steps.append(f"missing_value_detection:total={self.missing_values_['total_missing']}")
        steps.append(f"numeric_imputation:{_normalise(self.numeric_strategy)}")
        if self.scale_numeric and _normalise(self.numeric_scaler) != "none":
            steps.append(f"numeric_scaling:{_normalise(self.numeric_scaler)}")
        steps.append(f"categorical_imputation:{_normalise(self.categorical_strategy)}")
        steps.append(f"categorical_encoding:{_normalise(self.categorical_encoding)}")
        if _normalise(self.outlier_method) != "none" and _normalise(
            self.outlier_action
        ) != "none":
            steps.append(f"outlier_{_normalise(self.outlier_action)}:{_normalise(self.outlier_method)}")
        if _normalise(self.feature_selection) != "none":
            steps.append(f"feature_selection:{_normalise(self.feature_selection)}")

        outliers = (
            self.outlier_handler_.describe()
            if hasattr(self, "outlier_handler_")
            else {}
        )
        selector = getattr(self, "feature_selector_", None)
        selection_meta: dict[str, Any] = {}
        if selector is not None:
            support = [
                bool(value) for value in np.asarray(selector.support_).tolist()
            ]
            selected = [
                name
                for name, keep in zip(self.base_feature_names_, support)
                if keep
            ]
            removed = [
                name
                for name, keep in zip(self.base_feature_names_, support)
                if not keep
            ]
            selection_meta = {
                "method": selector.method_,
                "k": self.feature_selection_k,
                "threshold": float(self.feature_selection_threshold),
                "n_features_before": int(len(self.base_feature_names_)),
                "n_features_after": int(len(selected)),
                "selected_features": selected,
                "removed_features": removed,
                "support_mask": support,
            }

        settings = {
            "numeric_strategy": _normalise(self.numeric_strategy),
            "categorical_strategy": _normalise(self.categorical_strategy),
            "categorical_encoding": _normalise(self.categorical_encoding),
            "scale_numeric": bool(self.scale_numeric),
            "numeric_scaler": _normalise(self.numeric_scaler),
            "extract_date_features": bool(self.extract_date_features),
            "date_cyclical_features": bool(self.date_cyclical_features),
            "text_features": bool(self.text_features),
            "text_vectorizer": _normalise(self.text_vectorizer),
            "max_text_features": int(self.max_text_features),
            "interaction_features": bool(self.interaction_features),
            "outlier_method": _normalise(self.outlier_method),
            "outlier_action": _normalise(self.outlier_action),
            "outlier_threshold": self.outlier_threshold,
            "feature_selection": _normalise(self.feature_selection),
            "feature_selection_k": self.feature_selection_k,
            "feature_selection_threshold": float(self.feature_selection_threshold),
        }

        duplicates_info = dict(duplicates) if duplicates else {}
        split_info = dict(split) if split else {}
        imbalance_info = dict(imbalance_handling) if imbalance_handling else {}
        leakage_info = (
            dict(leakage_prevention)
            if leakage_prevention
            else {
                "fit_on": "training_data_only",
                "apply_to": ["train", "test"],
                "shared_pipeline": True,
            }
        )

        result = PreprocessingResult(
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
                "text_vectorizer": _normalise(self.text_vectorizer),
                "date_cyclical_features": bool(self.date_cyclical_features),
                "interaction_features": [
                    f"{left}_x_{right}"
                    for left, right in self.feature_engineer_.interaction_pairs_
                ],
            },
            n_features_in=self.n_features_in_,
            n_features_out=self.n_features_out_,
            missing_values=dict(self.missing_values_),
            duplicates=duplicates_info,
            outliers=outliers,
            feature_selection=selection_meta,
            imbalance_handling=imbalance_info,
            split=split_info,
            leakage_prevention=leakage_info,
            settings=settings,
        )
        result.checklist = result.build_checklist()
        return result


def build_preprocessor_from_config(
    config: Any, task: str = "classification"
) -> DataPreprocessor:
    """Create a fresh preprocessor from an :class:`ExperimentConfig`."""
    return DataPreprocessor(
        numeric_strategy=config.numeric_strategy,
        categorical_strategy=config.categorical_strategy,
        scale_numeric=config.scale_numeric,
        extract_date_features=config.extract_date_features,
        text_features=config.text_features,
        max_text_features=config.max_text_features,
        categorical_encoding=getattr(config, "categorical_encoding", "onehot"),
        numeric_scaler=getattr(config, "numeric_scaler", "standard"),
        outlier_method=getattr(config, "outlier_method", "iqr"),
        outlier_action=getattr(config, "outlier_action", "detect"),
        outlier_threshold=getattr(config, "outlier_threshold", None),
        feature_selection=getattr(config, "feature_selection", "none"),
        feature_selection_k=getattr(config, "feature_selection_k", None),
        feature_selection_threshold=getattr(
            config, "feature_selection_threshold", 0.0
        ),
        task=task,
        date_cyclical_features=getattr(config, "date_cyclical_features", False),
        interaction_features=getattr(config, "interaction_features", False),
        text_vectorizer=getattr(config, "text_vectorizer", "count"),
    )
