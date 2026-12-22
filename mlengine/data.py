"""Dataset loading and validation."""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any

import pandas as pd

from .errors import DatasetError


@dataclass
class LoadedDataset:
    """Validated dataframe plus a lightweight summary."""

    frame: pd.DataFrame
    target: str
    target_series: pd.Series
    features: pd.DataFrame
    summary: dict[str, Any]


class DataLoader:
    """Loads a CSV dataset and validates the target column."""

    def __init__(self, target: str):
        if not isinstance(target, str) or not target.strip():
            raise DatasetError("Target column name must be a non-empty string.")
        self.target = target

    def load(self, dataset_path: str) -> LoadedDataset:
        if not isinstance(dataset_path, str) or not dataset_path.strip():
            raise DatasetError("Dataset path must be a non-empty string.")
        if not os.path.exists(dataset_path):
            raise DatasetError(f"Dataset file not found: {dataset_path}")
        if not os.path.isfile(dataset_path):
            raise DatasetError(f"Dataset path is not a file: {dataset_path}")
        if os.path.getsize(dataset_path) == 0:
            raise DatasetError(f"Dataset file is empty: {dataset_path}")

        try:
            frame = pd.read_csv(dataset_path)
        except pd.errors.EmptyDataError as exc:
            raise DatasetError(f"Dataset file has no columns: {dataset_path}", cause=exc) from exc
        except pd.errors.ParserError as exc:
            raise DatasetError(f"Could not parse CSV file {dataset_path}: {exc}", cause=exc) from exc
        except Exception as exc:
            raise DatasetError(f"Failed to read dataset {dataset_path}: {exc}", cause=exc) from exc

        return self.validate(frame)

    def validate(self, frame: pd.DataFrame) -> LoadedDataset:
        if not isinstance(frame, pd.DataFrame):
            raise DatasetError("Dataset must be a pandas DataFrame after loading.")
        if frame.empty or frame.shape[0] == 0:
            raise DatasetError("Dataset is empty (no rows).")
        if frame.shape[1] == 0:
            raise DatasetError("Dataset has no columns.")
        if frame.columns.duplicated().any():
            duplicates = frame.columns[frame.columns.duplicated()].tolist()
            raise DatasetError(f"Dataset has duplicate column names: {duplicates}.")
        if self.target not in frame.columns:
            raise DatasetError(
                f"Target column {self.target!r} not found in dataset. "
                f"Available columns: {frame.columns.tolist()}."
            )
        if frame.shape[1] < 2:
            raise DatasetError("Dataset needs at least one feature column besides the target.")

        target_series = frame[self.target]
        n_missing_target = int(target_series.isna().sum())
        if n_missing_target == frame.shape[0]:
            raise DatasetError(f"Target column {self.target!r} contains only missing values.")

        clean_frame = frame.loc[target_series.notna()].reset_index(drop=True)
        target_series = clean_frame[self.target]
        features = clean_frame.drop(columns=[self.target])

        if features.shape[1] == 0:
            raise DatasetError("No feature columns remain after removing the target.")
        if features.notna().sum().sum() == 0:
            raise DatasetError("All feature values are missing; dataset cannot be trained on.")
        if len(clean_frame) < 4:
            raise DatasetError(
                f"Dataset has too few usable rows ({len(clean_frame)}); at least 4 are required."
            )

        summary: dict[str, Any] = {
            "n_rows_raw": int(frame.shape[0]),
            "n_rows_used": int(clean_frame.shape[0]),
            "n_columns": int(frame.shape[1]),
            "columns": list(frame.columns),
            "target": self.target,
            "dropped_missing_target_rows": n_missing_target,
            "missing_values": {str(col): int(v) for col, v in frame.isnull().sum().items()},
            "dtypes": {str(col): str(dtype) for col, dtype in frame.dtypes.items()},
        }
        if pd.api.types.is_numeric_dtype(target_series):
            desc = target_series.describe()
            summary["target_distribution"] = {
                "mean": float(desc.get("mean", 0.0)),
                "std": float(desc.get("std", 0.0)) if pd.notna(desc.get("std")) else 0.0,
                "min": float(desc.get("min", 0.0)),
                "max": float(desc.get("max", 0.0)),
            }
        else:
            summary["target_distribution"] = {
                str(k): int(v) for k, v in target_series.value_counts().items()
            }
        summary["target_nunique"] = int(target_series.nunique())

        return LoadedDataset(
            frame=clean_frame,
            target=self.target,
            target_series=target_series,
            features=features,
            summary=summary,
        )

    @staticmethod
    def infer_task(target_series: pd.Series) -> str:
        """Infer classification vs regression from the target column."""
        if not pd.api.types.is_numeric_dtype(target_series):
            return "classification"
        return "classification" if target_series.nunique() <= 10 else "regression"
