"""Managed datasets: upload, validation, profiling, previews and versioning.

A :class:`DatasetStore` keeps every uploaded CSV as an immutable, versioned
resource on the local filesystem.  Each version stores the raw CSV plus a
JSON metadata document containing the schema, size, SHA-256 hash, upload date,
validation result, profile and detected target candidates.

The public API is intentionally small and works both from Python and from the
Click CLI (``dataset upload``, ``dataset profile``, ...).
"""

from __future__ import annotations

import csv
import hashlib
import io
import json
import math
import os
import re
import shutil
import tempfile
from collections import Counter
from dataclasses import dataclass, field
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
import pandas as pd

from .errors import (
    DatasetError,
    DatasetNotFoundError,
    DatasetValidationError,
    DatasetVersionError,
)

# ---------------------------------------------------------------------------
# Constants and helpers
# ---------------------------------------------------------------------------

_ENV_DATASET_DIR = "MLCLI_DATASET_DIR"
_ENV_DATASET_DIR_ALIAS = "MLCLI_DATASETS_DIR"
_DEFAULT_STORE_DIR = Path(".mlcli") / "datasets"
_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")
_REF_RE = re.compile(r"^(?P<name>.+?)(?:@v?|:v?)(?P<version>\d+)$")
_ID_NAME_RE = re.compile(r"(^|_)(id|uuid|identifier|index|idx|key)($|_)|^unnamed:", re.IGNORECASE)
_DATE_HINT_RE = re.compile(
    r"^(?:\d{4}[-/]\d{1,2}[-/]\d{1,2}"
    r"|\d{1,2}[-/]\d{1,2}[-/]\d{2,4}"
    r"|\d{4}-\d{2}-\d{2}T\d{2}:\d{2})"
)

_BOOLEAN_STRINGS = {
    "true",
    "false",
    "yes",
    "no",
    "t",
    "f",
    "y",
    "n",
    "1",
    "0",
}
_TRUE_STRINGS = {"true", "yes", "t", "y", "1"}
_FALSE_STRINGS = {"false", "no", "f", "n", "0"}

_EXACT_TARGET_NAMES = {
    "target",
    "target_column",
    "label",
    "class",
    "outcome",
    "response",
    "y",
    "result",
}
_TARGET_NAME_HINTS = (
    "target",
    "label",
    "churn",
    "price",
    "salary",
    "fraud",
    "default",
    "survived",
    "approved",
    "sale",
    "sales",
    "outcome",
    "response",
    "house_price",
)


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def compute_sha256(source: str | os.PathLike[str]) -> str:
    """Return the SHA-256 hex digest of a file."""
    digest = hashlib.sha256()
    with open(source, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _json_safe(value: Any) -> Any:
    """Convert numpy/pandas scalars and NaN values into JSON-safe values."""
    if isinstance(value, Mapping):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set, frozenset)):
        return [_json_safe(v) for v in value]
    if isinstance(value, np.bool_):
        return bool(value)
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        maybe_float = float(value)
        return None if not math.isfinite(maybe_float) else maybe_float
    if isinstance(value, (pd.Timestamp, datetime, date, np.datetime64)):
        try:
            if pd.isna(value):
                return None
        except (TypeError, ValueError):
            pass
        if isinstance(value, pd.Timestamp):
            return value.isoformat()
        if isinstance(value, np.datetime64):
            return pd.Timestamp(value).isoformat()
        return value.isoformat()
    if isinstance(value, float):
        return None if not math.isfinite(value) else value
    if hasattr(value, "item"):
        try:
            return _json_safe(value.item())
        except Exception:
            pass
    try:
        if value is pd.NA or value is pd.NaT:
            return None
        if pd.isna(value):
            return None
    except (TypeError, ValueError):
        pass
    return value


def _to_datetime(values: Any) -> pd.Series:
    """Parse values as datetimes, compatible with several pandas versions."""
    try:
        return pd.to_datetime(values, errors="coerce", format="mixed")
    except (TypeError, ValueError):
        return pd.to_datetime(values, errors="coerce")


def sanitize_dataset_name(raw_name: str) -> str:
    """Turn a filename stem or user supplied name into a safe dataset name."""
    if not isinstance(raw_name, str) or not raw_name.strip():
        raise DatasetError("Dataset name must be a non-empty string.", stage="dataset_management")
    cleaned = raw_name.strip()
    cleaned = re.sub(r"\s+", "_", cleaned)
    cleaned = re.sub(r"[^A-Za-z0-9._-]", "_", cleaned)
    cleaned = cleaned.strip("._-")
    if not cleaned or not _NAME_RE.match(cleaned):
        raise DatasetError(
            f"Invalid dataset name {raw_name!r}. Names may contain letters, "
            "numbers, '.', '_' and '-' and must start with a letter or number.",
            stage="dataset_management",
        )
    return cleaned


def is_valid_dataset_name(name: str) -> bool:
    try:
        return sanitize_dataset_name(name) == name
    except DatasetError:
        return False


def parse_version(version: int | str | None) -> int | None:
    """Normalize version values like ``2``, ``"2"`` or ``"v2"``."""
    if version is None:
        return None
    if isinstance(version, bool):
        raise DatasetVersionError(f"Invalid dataset version {version!r}.")
    if isinstance(version, int):
        if version < 1:
            raise DatasetVersionError(f"Dataset version must be >= 1, got {version}.")
        return version
    if isinstance(version, str):
        text = version.strip().lower()
        if text.startswith("v"):
            text = text[1:]
        if text.isdigit():
            parsed = int(text)
            if parsed >= 1:
                return parsed
        raise DatasetVersionError(
            f"Invalid dataset version {version!r}. Expected a positive integer or 'vN'."
        )
    raise DatasetVersionError(
        f"Invalid dataset version {version!r}. Expected a positive integer or 'vN'."
    )


def parse_dataset_reference(reference: str) -> tuple[str, int | None]:
    """Split ``name``, ``name@2``, ``name@v2`` or ``name:v2`` references."""
    if not isinstance(reference, str) or not reference.strip():
        raise DatasetError("Dataset reference must be a non-empty string.", stage="dataset_management")
    text = reference.strip()
    match = _REF_RE.match(text)
    if not match:
        return text, None
    name = match.group("name")
    version = parse_version(match.group("version"))
    return name, version


# ---------------------------------------------------------------------------
# Result objects
# ---------------------------------------------------------------------------


class ValidationIssue(str):
    """A validation error/warning that is also string-like for convenience."""

    def __new__(cls, message: str, code: str = "validation_error", column: str | None = None):
        obj = super().__new__(cls, str(message))
        obj.message = str(message)
        obj.code = str(code)
        obj.column = column
        return obj

    def to_dict(self) -> dict[str, Any]:
        return {"code": self.code, "message": self.message, "column": self.column}

    def __getitem__(self, key: str) -> Any:
        return self.to_dict()[key]

    def get(self, key: str, default: Any = None) -> Any:
        return self.to_dict().get(key, default)


def _as_issue(value: Any, default_code: str = "validation_error") -> ValidationIssue:
    if isinstance(value, ValidationIssue):
        return value
    if isinstance(value, Mapping):
        return ValidationIssue(
            str(value.get("message", "")),
            code=str(value.get("code", default_code)),
            column=value.get("column"),
        )
    return ValidationIssue(str(value), code=default_code)


@dataclass
class ValidationResult:
    """Outcome of validating a CSV file or DataFrame."""

    valid: bool
    errors: list[ValidationIssue] = field(default_factory=list)
    warnings: list[ValidationIssue] = field(default_factory=list)
    checks: dict[str, bool] = field(default_factory=dict)
    row_count: int = 0
    column_count: int = 0
    size_bytes: int | None = None
    sha256: str = ""
    schema: list[dict[str, Any]] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.errors = [_as_issue(item) for item in self.errors]
        self.warnings = [_as_issue(item, "validation_warning") for item in self.warnings]

    @property
    def status(self) -> str:
        return "validated" if self.valid else "invalid"

    @property
    def error_messages(self) -> list[str]:
        return [issue.message for issue in self.errors]

    @property
    def warning_messages(self) -> list[str]:
        return [issue.message for issue in self.warnings]

    def to_dict(self) -> dict[str, Any]:
        return {
            "valid": bool(self.valid),
            "status": self.status,
            "errors": [issue.to_dict() for issue in self.errors],
            "warnings": [issue.to_dict() for issue in self.warnings],
            "checks": dict(self.checks),
            "row_count": int(self.row_count),
            "column_count": int(self.column_count),
            "size_bytes": self.size_bytes,
            "sha256": self.sha256,
            "schema": _json_safe(self.schema),
        }

    def __getitem__(self, key: str) -> Any:
        return self.to_dict()[key]

    def get(self, key: str, default: Any = None) -> Any:
        return self.to_dict().get(key, default)

    def __bool__(self) -> bool:
        return bool(self.valid)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "ValidationResult":
        return cls(
            valid=bool(data.get("valid", False)),
            errors=list(data.get("errors", [])),
            warnings=list(data.get("warnings", [])),
            checks=dict(data.get("checks", {})),
            row_count=int(data.get("row_count", 0) or 0),
            column_count=int(data.get("column_count", 0) or 0),
            size_bytes=(
                int(data["size_bytes"]) if data.get("size_bytes") is not None else None
            ),
            sha256=str(data.get("sha256", "") or ""),
            schema=list(data.get("schema", []) or []),
        )


@dataclass
class TargetCandidate:
    """A possible target column with a score and human-readable reasons."""

    column: str
    score: float
    confidence: float
    task: str
    logical_type: str
    dtype: str
    unique_count: int
    reasons: list[str] = field(default_factory=list)

    @property
    def type(self) -> str:
        return self.logical_type

    @property
    def n_classes(self) -> int | None:
        return self.unique_count if self.task == "classification" else None

    @property
    def reason(self) -> str:
        return "; ".join(self.reasons) if self.reasons else "heuristic match"

    def to_dict(self) -> dict[str, Any]:
        return {
            "column": self.column,
            "score": self.score,
            "confidence": self.confidence,
            "task": self.task,
            "type": self.logical_type,
            "logical_type": self.logical_type,
            "dtype": self.dtype,
            "unique_count": self.unique_count,
            "n_classes": self.n_classes,
            "reasons": list(self.reasons),
            "reason": self.reason,
        }

    def __getitem__(self, key: str) -> Any:
        return self.to_dict()[key]

    def get(self, key: str, default: Any = None) -> Any:
        return self.to_dict().get(key, default)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "TargetCandidate":
        reasons = list(data.get("reasons", []))
        if not reasons and data.get("reason"):
            reasons = [str(data["reason"])]
        return cls(
            column=str(data["column"]),
            score=float(data.get("score", 0.0)),
            confidence=float(data.get("confidence", data.get("score", 0.0))),
            task=str(data.get("task", "classification")),
            logical_type=str(data.get("logical_type", data.get("type", "Unknown"))),
            dtype=str(data.get("dtype", "object")),
            unique_count=int(data.get("unique_count", data.get("n_classes") or 0)),
            reasons=reasons,
        )


@dataclass
class DatasetPreview:
    """A slice of dataset rows together with column information."""

    name: str
    version: int
    columns: list[dict[str, Any]]
    rows: list[dict[str, Any]]
    total_rows: int
    total_columns: int
    offset: int = 0
    limit: int = 10
    filename: str = ""

    @property
    def version_label(self) -> str:
        return f"v{self.version}"

    @property
    def shown_rows(self) -> int:
        return len(self.rows)

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "version": self.version,
            "version_label": self.version_label,
            "filename": self.filename,
            "columns": _json_safe(self.columns),
            "rows": _json_safe(self.rows),
            "shown_rows": self.shown_rows,
            "total_rows": self.total_rows,
            "total_columns": self.total_columns,
            "offset": self.offset,
            "limit": self.limit,
        }

    def __getitem__(self, key: str) -> Any:
        return self.to_dict()[key]

    def get(self, key: str, default: Any = None) -> Any:
        return self.to_dict().get(key, default)


class DatasetProfile(dict):
    """A JSON-like profile dictionary with convenient attribute access."""

    def __init__(
        self,
        data: Mapping[str, Any] | None = None,
        *,
        name: str | None = None,
        version: int | None = None,
        filename: str | None = None,
        validated: bool | None = None,
        size_bytes: int | None = None,
        targets: Sequence[TargetCandidate | Mapping[str, Any]] | None = None,
    ):
        super().__init__(data or {})
        self._meta_name = name
        self._meta_version = version
        self._meta_filename = filename
        self._meta_validated = validated
        self._meta_size_bytes = size_bytes
        if targets is None:
            self._targets: list[TargetCandidate] = []
        else:
            self._targets = [
                item if isinstance(item, TargetCandidate) else TargetCandidate.from_dict(item)
                for item in targets
            ]

    def to_dict(self) -> dict[str, Any]:
        return _json_safe(dict(self))

    @property
    def summary(self) -> dict[str, Any]:
        return dict(self.get("summary", {}))

    @property
    def name(self) -> str | None:
        return self._meta_name

    @property
    def filename(self) -> str | None:
        return self._meta_filename

    @property
    def version(self) -> int | None:
        return self._meta_version

    @property
    def version_label(self) -> str:
        return f"v{self._meta_version}" if self._meta_version is not None else ""

    @property
    def row_count(self) -> int:
        return int(self.summary.get("rows", self.get("rows", 0)) or 0)

    @property
    def column_count(self) -> int:
        value = self.summary.get("columns")
        if value is None:
            columns = self.get("columns", 0)
            value = len(columns) if isinstance(columns, (Mapping, list, tuple)) else 0
        return int(value or 0)

    @property
    def feature_count(self) -> int:
        return int(self.summary.get("features", self.column_count) or 0)

    @property
    def missing_percentage(self) -> float:
        if "missing_pct" in self.summary:
            return float(self.summary.get("missing_pct") or 0.0)
        return float(self.get("missing_values", {}).get("pct", 0.0) or 0.0)

    @property
    def duplicate_rows(self) -> int:
        if "duplicate_rows" in self.summary:
            return int(self.summary.get("duplicate_rows") or 0)
        return int(self.get("duplicates", {}).get("count", 0) or 0)

    @property
    def duplicate_percentage(self) -> float:
        if "duplicate_pct" in self.summary:
            return float(self.summary.get("duplicate_pct") or 0.0)
        return float(self.get("duplicates", {}).get("pct", 0.0) or 0.0)

    @property
    def validated(self) -> bool:
        if self._meta_validated is not None:
            return bool(self._meta_validated)
        return True

    @property
    def size_bytes(self) -> int:
        return int(self._meta_size_bytes or 0)

    @property
    def columns(self) -> list[dict[str, Any]]:
        columns = self.get("columns", {})
        if isinstance(columns, list):
            result: list[dict[str, Any]] = []
            for item in columns:
                entry = dict(item)
                entry.setdefault("missing_percentage", entry.get("missing_pct", 0.0))
                result.append(entry)
            return result
        result = []
        for col_name, info in columns.items():
            entry = {"name": col_name, **dict(info)}
            entry.setdefault("missing_percentage", info.get("missing_pct", 0.0))
            result.append(entry)
        return result

    @property
    def target_candidates(self) -> list[TargetCandidate]:
        return list(self._targets)

    def __getattr__(self, item: str) -> Any:
        if item in self:
            return self[item]
        summary = self.get("summary", {})
        if isinstance(summary, Mapping) and item in summary:
            return summary[item]
        raise AttributeError(item)


@dataclass
class DatasetVersion:
    """Metadata and location for one immutable version of a dataset."""

    name: str
    version: int
    source_filename: str
    path: str
    format: str
    size_bytes: int
    sha256: str
    uploaded_at: str
    row_count: int
    column_count: int
    schema: list[dict[str, Any]] = field(default_factory=list)
    validation: ValidationResult = field(default_factory=lambda: ValidationResult(valid=False))
    profile: dict[str, Any] = field(default_factory=dict)
    targets: list[TargetCandidate] = field(default_factory=list)
    description: str | None = None

    # Friendly aliases -----------------------------------------------------
    @property
    def version_label(self) -> str:
        return f"v{self.version}"

    @property
    def filename(self) -> str:
        return self.source_filename

    @property
    def validated(self) -> bool:
        return bool(self.validation.valid)

    @property
    def hash(self) -> str:
        return self.sha256

    @property
    def size(self) -> int:
        return self.size_bytes

    @property
    def upload_date(self) -> str:
        return self.uploaded_at

    @property
    def columns(self) -> list[dict[str, Any]]:
        return self.schema

    @property
    def detected_targets(self) -> list[TargetCandidate]:
        return self.targets

    @property
    def target(self) -> str | None:
        return self.targets[0].column if self.targets else None

    @property
    def suggested_target(self) -> str | None:
        return self.target

    @property
    def metadata(self) -> dict[str, Any]:
        return self.to_dict()

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "version": self.version,
            "version_label": self.version_label,
            "filename": self.filename,
            "source_filename": self.source_filename,
            "path": self.path,
            "format": self.format,
            "size_bytes": self.size_bytes,
            "sha256": self.sha256,
            "uploaded_at": self.uploaded_at,
            "row_count": self.row_count,
            "column_count": self.column_count,
            "validated": self.validated,
            "schema": _json_safe(self.schema),
            "validation": self.validation.to_dict(),
            "profile": _json_safe(self.profile),
            "targets": [t.to_dict() for t in self.targets],
            "description": self.description,
        }

    def __getitem__(self, key: str) -> Any:
        return self.to_dict()[key]

    def get(self, key: str, default: Any = None) -> Any:
        return self.to_dict().get(key, default)


class DatasetSummary(dict):
    """Lightweight listing entry for a managed dataset (dict + attrs)."""

    def __init__(
        self,
        *,
        name: str,
        latest_version: int,
        versions: Sequence[int],
        created_at: str,
        updated_at: str,
        row_count: int = 0,
        column_count: int = 0,
        size_bytes: int = 0,
        description: str | None = None,
        validated: bool = True,
        uploaded_at: str | None = None,
    ):
        version_list = [int(v) for v in versions]
        payload = {
            "name": str(name),
            "latest_version": int(latest_version),
            "version": int(latest_version),
            "version_label": f"v{int(latest_version)}",
            "versions": version_list,
            "version_count": len(version_list),
            "created_at": created_at,
            "updated_at": updated_at,
            "uploaded_at": uploaded_at if uploaded_at is not None else updated_at,
            "row_count": int(row_count),
            "column_count": int(column_count),
            "size_bytes": int(size_bytes),
            "validated": bool(validated),
            "description": description,
        }
        super().__init__(payload)

    def to_dict(self) -> dict[str, Any]:
        return dict(self)

    @property
    def name(self) -> str:
        return self["name"]

    @property
    def latest_version(self) -> int:
        return self["latest_version"]

    @property
    def version(self) -> int:
        return self.latest_version

    @property
    def version_label(self) -> str:
        return f"v{self.latest_version}"

    @property
    def versions(self) -> list[int]:
        return list(self["versions"])

    @property
    def row_count(self) -> int:
        return self["row_count"]

    @property
    def column_count(self) -> int:
        return self["column_count"]

    @property
    def size_bytes(self) -> int:
        return self["size_bytes"]

    def __getattr__(self, item: str) -> Any:
        try:
            return self[item]
        except KeyError as exc:
            raise AttributeError(item) from exc


# ---------------------------------------------------------------------------
# Schema inference, validation and profiling
# ---------------------------------------------------------------------------

def _looks_like_boolean_strings(series: pd.Series) -> bool:
    values = series.dropna()
    if values.empty:
        return False
    lowered = values.astype(str).str.strip().str.lower()
    return bool(lowered.isin(_BOOLEAN_STRINGS).all())


def _looks_like_datetime_strings(series: pd.Series) -> bool:
    values = series.dropna()
    if values.empty:
        return False
    strings = values.astype(str).str.strip()
    sample = strings.head(500)
    matches = sample.str.match(_DATE_HINT_RE, na=False)
    if len(matches) == 0 or matches.mean() < 0.8:
        return False
    parsed = _to_datetime(sample)
    return bool(parsed.notna().mean() >= 0.8)


def infer_logical_type(series: pd.Series) -> str:
    """Infer a user friendly column type from a pandas Series."""
    dtype = series.dtype
    if pd.api.types.is_bool_dtype(dtype):
        return "Boolean"
    if pd.api.types.is_integer_dtype(dtype):
        return "Integer"
    if pd.api.types.is_float_dtype(dtype):
        values = pd.to_numeric(series.dropna(), errors="coerce").dropna()
        if values.empty:
            return "Float"
        arr = values.to_numpy(dtype=float)
        finite = arr[np.isfinite(arr)]
        if len(finite) == len(arr) and np.all(np.floor(finite) == finite):
            return "Integer"
        return "Float"
    if pd.api.types.is_datetime64_any_dtype(dtype):
        return "Datetime"
    if isinstance(dtype, pd.CategoricalDtype):
        return "Categorical"

    values = series.dropna()
    if values.empty:
        return "Unknown"
    if _looks_like_boolean_strings(series):
        return "Boolean"
    if _looks_like_datetime_strings(series):
        return "Datetime"

    strings = values.astype(str)
    unique_count = int(values.nunique())
    average_length = float(strings.str.len().mean())
    if average_length > 40 or (unique_count == len(values) and unique_count > 50):
        return "Text"
    return "Categorical"


def infer_schema(frame: pd.DataFrame) -> list[dict[str, Any]]:
    """Build a JSON-serializable schema description for every column."""
    n_rows = int(frame.shape[0])
    schema: list[dict[str, Any]] = []
    for column in frame.columns:
        series = frame[column]
        missing_count = int(series.isna().sum())
        missing_pct = round(missing_count / n_rows * 100.0, 4) if n_rows else 0.0
        non_null = series.dropna()
        try:
            unique_count = int(non_null.nunique())
            sample_values = [_json_safe(v) for v in non_null.unique()[:5]]
        except TypeError:
            # Extremely defensive fallback for unhashable values.
            unique_count = len({str(v) for v in non_null.tolist()})
            sample_values = [_json_safe(v) for v in non_null.head(5).tolist()]
        schema.append(
            {
                "name": str(column),
                "type": infer_logical_type(series),
                "dtype": str(series.dtype),
                "nullable": missing_count > 0,
                "missing_count": missing_count,
                "missing_pct": missing_pct,
                "non_null_count": int(n_rows - missing_count),
                "unique_count": unique_count,
                "sample_values": sample_values,
            }
        )
    return schema


def _detect_mixed_type_column(values: pd.Series) -> bool:
    """Return True when an object column mixes numeric-like and text values."""
    values = values.dropna()
    if values.empty:
        return False
    numeric_like = 0
    other = 0
    for value in values.head(1000):
        text = str(value).strip()
        if not text:
            continue
        try:
            float(text.replace(",", ""))
            numeric_like += 1
        except ValueError:
            other += 1
    if numeric_like and other:
        return True
    python_types = {type(v) for v in values.head(1000)}
    non_numeric_types = {
        t
        for t in python_types
        if not issubclass(t, (int, float, bool, np.integer, np.floating, np.bool_))
    }
    numeric_types = python_types - non_numeric_types
    return bool(numeric_types and non_numeric_types)


def _validation_warnings(frame: pd.DataFrame, schema: Sequence[Mapping[str, Any]]) -> list[str]:
    warnings: list[str] = []
    n_rows = int(frame.shape[0])
    if n_rows < 4:
        warnings.append(f"Dataset has only {n_rows} row(s); modeling may require more data.")
    if frame.shape[1] == 1:
        warnings.append("Dataset has only one column; a target and feature columns are required for modeling.")
    for col_info in schema:
        column = col_info["name"]
        if col_info["missing_count"] == n_rows and n_rows > 0:
            warnings.append(f"Column {column!r} is entirely missing.")
        elif col_info["missing_pct"] >= 50.0:
            warnings.append(
                f"Column {column!r} has {col_info['missing_pct']:.1f}% missing values."
            )
        if col_info["unique_count"] <= 1 and col_info["missing_count"] < n_rows:
            warnings.append(f"Column {column!r} is constant (only one distinct value).")
        series = frame[column]
        if pd.api.types.is_object_dtype(series.dtype) or pd.api.types.is_string_dtype(series.dtype):
            if col_info["type"] in ("Categorical", "Text") and _detect_mixed_type_column(series):
                warnings.append(f"Column {column!r} contains mixed data types (numbers and text).")
        if pd.api.types.is_float_dtype(series.dtype):
            numeric = pd.to_numeric(series, errors="coerce")
            if np.isinf(numeric.to_numpy(dtype=float, na_value=np.nan)).any():
                warnings.append(f"Column {column!r} contains infinite values.")
    return warnings


def validate_dataframe(frame: pd.DataFrame) -> ValidationResult:
    """Validate an already loaded DataFrame and infer its column types."""
    errors: list[str] = []
    warnings: list[str] = []
    checks: dict[str, bool] = {
        "columns": False,
        "rows": False,
        "header": False,
        "data_types": False,
    }
    if not isinstance(frame, pd.DataFrame):
        return ValidationResult(
            valid=False,
            errors=["Dataset must be a pandas DataFrame."],
            warnings=[],
            checks=checks,
        )
    if frame.shape[1] == 0:
        errors.append("Dataset has no columns.")
    else:
        columns = [str(c) for c in frame.columns]
        if any(not str(c).strip() for c in columns):
            errors.append("Dataset contains blank column names.")
        duplicated = sorted({c for c, count in Counter(columns).items() if count > 1})
        if duplicated:
            errors.append(f"Dataset has duplicate column names: {duplicated}.")
        if not errors:
            checks["columns"] = True
            checks["header"] = True

    if frame.shape[0] == 0:
        errors.append("Dataset has no rows.")
    else:
        checks["rows"] = True

    schema: list[dict[str, Any]] = []
    if checks["columns"] and checks["rows"]:
        schema = infer_schema(frame)
        checks["data_types"] = all(bool(c["type"]) for c in schema)
        warnings.extend(_validation_warnings(frame, schema))
    return ValidationResult(
        valid=not errors,
        errors=errors,
        warnings=warnings,
        checks=checks,
        row_count=int(frame.shape[0]) if isinstance(frame, pd.DataFrame) else 0,
        column_count=int(frame.shape[1]) if isinstance(frame, pd.DataFrame) else 0,
        schema=schema,
    )


def _inspect_csv(source: str | os.PathLike[str]) -> tuple[
    ValidationResult, pd.DataFrame | None, bytes | None
]:
    """Internal helper: validate a CSV path and return the parsed frame/bytes."""
    errors: list[str] = []
    warnings: list[str] = []
    checks: dict[str, bool] = {
        "file_exists": False,
        "file_format": False,
        "non_empty": False,
        "header": False,
        "csv_format": False,
        "columns": False,
        "rows": False,
        "data_types": False,
    }
    path = Path(source)
    if not path.exists():
        errors.append(f"Dataset file not found: {source}")
        return ValidationResult(False, errors, warnings, checks), None, None
    checks["file_exists"] = True
    if not path.is_file():
        errors.append(f"Dataset path is not a file: {source}")
        return ValidationResult(False, errors, warnings, checks), None, None

    suffix = path.suffix.lower()
    if suffix not in ("", ".csv"):
        errors.append(
            f"Unsupported dataset format {suffix!r} for {path.name}. "
            "Only CSV files are supported in this version."
        )
        return ValidationResult(False, errors, warnings, checks), None, None
    checks["file_format"] = True

    try:
        raw = path.read_bytes()
    except OSError as exc:
        errors.append(f"Could not read dataset file {source}: {exc}")
        return ValidationResult(False, errors, warnings, checks), None, None
    if len(raw) == 0:
        errors.append(f"Dataset file is empty: {source}")
        return ValidationResult(False, errors, warnings, checks), None, None
    checks["non_empty"] = True

    try:
        text = raw.decode("utf-8-sig")
    except UnicodeDecodeError:
        text = raw.decode("latin-1")
        warnings.append("Dataset file is not valid UTF-8; it was decoded as Latin-1.")

    # Inspect the header separately so duplicate/blank column names are not
    # silently renamed by pandas.
    try:
        reader = csv.reader(io.StringIO(text))
        header = next(reader)
    except StopIteration:
        errors.append("CSV file has no header row or columns.")
        return ValidationResult(False, errors, warnings, checks), None, raw
    except csv.Error as exc:
        errors.append(f"Could not parse CSV header: {exc}")
        return ValidationResult(False, errors, warnings, checks), None, raw

    if not header or all(not str(cell).strip() for cell in header):
        errors.append("CSV file has no column names in its header row.")
    else:
        if any(not str(cell).strip() for cell in header):
            blank_positions = [str(i + 1) for i, cell in enumerate(header) if not str(cell).strip()]
            errors.append(f"CSV header contains blank column names at position(s): {', '.join(blank_positions)}.")
        duplicated = sorted({name for name, count in Counter(header).items() if count > 1})
        if duplicated:
            errors.append(f"CSV header has duplicate column names: {duplicated}.")
    if errors:
        return ValidationResult(False, errors, warnings, checks), None, raw
    checks["header"] = True

    try:
        frame = pd.read_csv(io.StringIO(text))
    except pd.errors.EmptyDataError:
        errors.append("CSV file has no columns or data.")
        return ValidationResult(False, errors, warnings, checks), None, raw
    except pd.errors.ParserError as exc:
        errors.append(f"Could not parse CSV file: {exc}")
        return ValidationResult(False, errors, warnings, checks), None, raw
    except Exception as exc:  # pragma: no cover - depends on pandas internals
        errors.append(f"Failed to read CSV file: {exc}")
        return ValidationResult(False, errors, warnings, checks), None, raw
    checks["csv_format"] = True

    if frame.shape[1] == 0:
        errors.append("Dataset has no columns.")
    else:
        checks["columns"] = True
    if frame.shape[0] == 0:
        errors.append("CSV file has no data rows.")
    else:
        checks["rows"] = True

    schema: list[dict[str, Any]] = []
    if not errors:
        schema = infer_schema(frame)
        checks["data_types"] = all(bool(c["type"]) for c in schema)
        warnings.extend(_validation_warnings(frame, schema))

    result = ValidationResult(
        valid=not errors,
        errors=errors,
        warnings=warnings,
        checks=checks,
        row_count=int(frame.shape[0]),
        column_count=int(frame.shape[1]),
        size_bytes=len(raw),
        sha256=hashlib.sha256(raw).hexdigest(),
        schema=schema,
    )
    return result, (frame if not errors else None), raw


def validate_csv(source: str | os.PathLike[str]) -> ValidationResult:
    """Validate a CSV file's format, columns, rows and inferred data types."""
    result, _, _ = _inspect_csv(source)
    return result


def _numeric_distribution(series: pd.Series) -> dict[str, Any]:
    numeric = pd.to_numeric(series.dropna(), errors="coerce")
    values = numeric.to_numpy(dtype=float)
    values = values[np.isfinite(values)]
    if len(values) == 0:
        return {
            "mean": None,
            "median": None,
            "std": None,
            "min": None,
            "max": None,
            "q25": None,
            "q75": None,
            "histogram": {"bins": [], "counts": []},
        }
    std = float(np.std(values, ddof=1)) if len(values) > 1 else 0.0
    stats = {
        "mean": round(float(np.mean(values)), 6),
        "median": round(float(np.median(values)), 6),
        "std": round(std, 6),
        "min": round(float(np.min(values)), 6),
        "max": round(float(np.max(values)), 6),
        "q25": round(float(np.quantile(values, 0.25)), 6),
        "q75": round(float(np.quantile(values, 0.75)), 6),
        "zero_count": int(np.sum(values == 0)),
    }
    unique_values = np.unique(values)
    if len(unique_values) > 1:
        bins = min(10, max(2, int(math.ceil(math.sqrt(len(values))))))
        counts, edges = np.histogram(values, bins=bins)
        stats["histogram"] = {
            "bins": [round(float(edge), 6) for edge in edges],
            "counts": [int(c) for c in counts],
        }
    else:
        stats["histogram"] = {
            "bins": [float(unique_values[0]), float(unique_values[0])],
            "counts": [int(len(values))],
        }
    return _json_safe(stats)


def _categorical_distribution(series: pd.Series, n_rows: int) -> dict[str, Any]:
    non_null = series.dropna()
    value_counts = non_null.value_counts()
    top = value_counts.head(10)
    top_values = [
        {
            "value": str(value),
            "count": int(count),
            "pct": round(int(count) / n_rows * 100.0, 4) if n_rows else 0.0,
        }
        for value, count in top.items()
    ]
    return {
        "unique_count": int(non_null.nunique()),
        "top_value": str(top.index[0]) if len(top) else None,
        "top_values": top_values,
        "value_counts": {str(value): int(count) for value, count in top.items()},
    }


def _boolean_distribution(series: pd.Series, n_rows: int) -> dict[str, Any]:
    non_null = series.dropna()
    true_count = 0
    false_count = 0
    for value in non_null:
        if isinstance(value, (bool, np.bool_)):
            true_count += int(bool(value))
            false_count += int(not bool(value))
            continue
        lowered = str(value).strip().lower()
        if lowered in _TRUE_STRINGS:
            true_count += 1
        elif lowered in _FALSE_STRINGS:
            false_count += 1
    value_counts = non_null.value_counts().head(10)
    return {
        "true": int(true_count),
        "false": int(false_count),
        "true_pct": round(true_count / n_rows * 100.0, 4) if n_rows else 0.0,
        "false_pct": round(false_count / n_rows * 100.0, 4) if n_rows else 0.0,
        "value_counts": {str(value): int(count) for value, count in value_counts.items()},
    }


def _datetime_distribution(series: pd.Series) -> dict[str, Any]:
    parsed = _to_datetime(series.dropna()).dropna()
    if parsed.empty:
        return {"min": None, "max": None, "range_days": None}
    minimum = parsed.min()
    maximum = parsed.max()
    return {
        "min": minimum.isoformat(),
        "max": maximum.isoformat(),
        "range_days": float((maximum - minimum).total_seconds() / 86400.0),
    }


def profile_dataframe(
    frame: pd.DataFrame,
    schema: Sequence[Mapping[str, Any]] | None = None,
    targets: Sequence[TargetCandidate | Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    """Profile missing values, duplicates, column types and distributions."""
    schema_list = list(schema) if schema is not None else infer_schema(frame)
    type_by_column = {str(col["name"]): str(col["type"]) for col in schema_list}
    n_rows, n_columns = int(frame.shape[0]), int(frame.shape[1])
    total_cells = n_rows * n_columns

    missing_series = frame.isna().sum()
    missing_cells = int(missing_series.sum())
    missing_pct = round(missing_cells / total_cells * 100.0, 4) if total_cells else 0.0
    duplicate_count = int(frame.duplicated().sum())
    duplicate_pct = round(duplicate_count / n_rows * 100.0, 4) if n_rows else 0.0

    missing_by_column: dict[str, int] = {}
    missing_by_column_pct: dict[str, float] = {}
    columns_profile: dict[str, Any] = {}
    numeric_profile: dict[str, Any] = {}
    categorical_profile: dict[str, Any] = {}
    boolean_profile: dict[str, Any] = {}
    datetime_profile: dict[str, Any] = {}

    for column in frame.columns:
        col_name = str(column)
        series = frame[column]
        logical_type = type_by_column.get(col_name, infer_logical_type(series))
        missing_count = int(series.isna().sum())
        missing_pct_col = round(missing_count / n_rows * 100.0, 4) if n_rows else 0.0
        missing_by_column[col_name] = missing_count
        missing_by_column_pct[col_name] = missing_pct_col
        non_null = series.dropna()
        try:
            unique_count = int(non_null.nunique())
        except TypeError:
            unique_count = len({str(v) for v in non_null.tolist()})

        info: dict[str, Any] = {
            "type": logical_type,
            "dtype": str(series.dtype),
            "missing_count": missing_count,
            "missing_pct": missing_pct_col,
            "unique_count": unique_count,
        }
        if logical_type in ("Integer", "Float"):
            distribution = _numeric_distribution(series)
            info["distribution"] = distribution
            numeric_profile[col_name] = distribution
        elif logical_type == "Boolean":
            distribution = _boolean_distribution(series, n_rows)
            info["distribution"] = distribution
            boolean_profile[col_name] = distribution
        elif logical_type == "Datetime":
            distribution = _datetime_distribution(series)
            info["distribution"] = distribution
            datetime_profile[col_name] = distribution
        else:
            distribution = _categorical_distribution(series, n_rows)
            info["distribution"] = distribution
            if logical_type == "Text":
                info["distribution"] = distribution
            categorical_profile[col_name] = distribution
        columns_profile[col_name] = info

    summary: dict[str, Any] = {
        "rows": n_rows,
        "columns": n_columns,
        "features": n_columns,
        "missing_cells": missing_cells,
        "missing_pct": missing_pct,
        "duplicate_rows": duplicate_count,
        "duplicate_pct": duplicate_pct,
        "target_classes": None,
    }
    if targets:
        top = targets[0]
        top_column = top.column if isinstance(top, TargetCandidate) else str(top.get("column"))
        top_task = top.task if isinstance(top, TargetCandidate) else str(top.get("task", "classification"))
        summary["detected_target"] = top_column
        if top_task == "classification" and top_column in frame.columns:
            summary["target_classes"] = int(frame[top_column].nunique(dropna=True))

    return _json_safe(
        {
            "summary": summary,
            "rows": n_rows,
            "columns": n_columns,
            "missing_values": {
                "total_cells": total_cells,
                "missing_cells": missing_cells,
                "pct": missing_pct,
                "by_column": missing_by_column,
                "by_column_pct": missing_by_column_pct,
                "columns_with_missing": [
                    col for col, count in missing_by_column.items() if count > 0
                ],
            },
            "duplicates": {
                "count": duplicate_count,
                "pct": duplicate_pct,
                "duplicate_rows": duplicate_count,
                "duplicate_rows_pct": duplicate_pct,
            },
            "numeric": numeric_profile,
            "categorical": categorical_profile,
            "boolean": boolean_profile,
            "datetime": datetime_profile,
            "columns": columns_profile,
        }
    )


# ---------------------------------------------------------------------------
# Target detection
# ---------------------------------------------------------------------------

def detect_targets(
    frame: pd.DataFrame,
    schema: Sequence[Mapping[str, Any]] | None = None,
    max_candidates: int = 5,
) -> list[TargetCandidate]:
    """Rank columns that look like plausible prediction targets."""
    schema_list = list(schema) if schema is not None else infer_schema(frame)
    schema_by_name = {str(col["name"]): col for col in schema_list}
    n_rows, n_columns = int(frame.shape[0]), int(frame.shape[1])
    scored: list[tuple[float, int, TargetCandidate]] = []

    for index, column in enumerate(frame.columns):
        col_name = str(column)
        series = frame[column]
        non_null = series.dropna()
        unique_count = int(non_null.nunique())
        if non_null.empty or unique_count <= 1:
            continue

        col_schema = schema_by_name.get(col_name, {})
        logical_type = str(col_schema.get("type", infer_logical_type(series)))
        lowered = col_name.strip().lower()
        score = 0.0
        reasons: list[str] = []

        if lowered in _EXACT_TARGET_NAMES:
            score += 0.45
            reasons.append("name matches a common target name")
        elif any(hint in lowered for hint in _TARGET_NAME_HINTS):
            score += 0.30
            reasons.append("name resembles a target column")

        if index == n_columns - 1:
            score += 0.25
            reasons.append("last column")
        elif index == n_columns - 2:
            score += 0.05

        id_like = bool(_ID_NAME_RE.search(lowered))
        if id_like:
            score -= 0.55
            reasons.append("identifier-like column name")

        missing_pct = float(col_schema.get("missing_pct", series.isna().mean() * 100.0))
        if missing_pct >= 50.0:
            score -= 0.25
            reasons.append("more than half of values are missing")
        elif missing_pct >= 20.0:
            score -= 0.08

        if logical_type == "Boolean":
            score += 0.20
            reasons.append("boolean/binary values")
        elif logical_type in ("Integer", "Float"):
            if unique_count <= 10:
                score += 0.08
            else:
                score += 0.05
            if logical_type == "Float" and unique_count > 10:
                score += 0.10
                reasons.append("continuous numeric values")
        elif logical_type == "Categorical":
            if 2 <= unique_count <= 20:
                score += 0.15
                reasons.append("low-cardinality categorical values")
            elif unique_count > max(50, int(n_rows * 0.5)):
                score -= 0.20
        elif logical_type == "Text":
            score -= 0.20
            reasons.append("free-text column")
        elif logical_type == "Datetime":
            score -= 0.20
            reasons.append("datetime column")

        if unique_count == 2:
            score += 0.15
            reasons.append("two distinct classes")
        elif 3 <= unique_count <= 10:
            score += 0.08

        if unique_count == n_rows:
            if id_like or logical_type in ("Integer", "Categorical", "Text"):
                score -= 0.25
                reasons.append("all values are unique")
            elif logical_type == "Float" and not id_like:
                # A continuous float column can still be a regression target.
                score += 0.02

        task = "classification" if unique_count <= 10 else "regression"
        confidence = round(max(0.0, min(1.0, score)), 4)
        if confidence <= 0.05:
            continue
        candidate = TargetCandidate(
            column=col_name,
            score=round(score, 4),
            confidence=confidence,
            task=task,
            logical_type=logical_type,
            dtype=str(series.dtype),
            unique_count=unique_count,
            reasons=reasons,
        )
        scored.append((confidence, -index, candidate))

    scored.sort(key=lambda item: (item[0], item[1]), reverse=True)
    limit = max_candidates if isinstance(max_candidates, int) and max_candidates > 0 else 5
    return [candidate for _, _, candidate in scored[:limit]]


def detect_target(
    frame: pd.DataFrame,
    schema: Sequence[Mapping[str, Any]] | None = None,
) -> str | None:
    """Return the most likely target column, or ``None`` if undetectable."""
    candidates = detect_targets(frame, schema=schema, max_candidates=1)
    return candidates[0].column if candidates else None


# ---------------------------------------------------------------------------
# Persistent dataset store
# ---------------------------------------------------------------------------

def default_dataset_dir() -> Path:
    """Default on-disk location for managed datasets."""
    configured = os.environ.get(_ENV_DATASET_DIR) or os.environ.get(_ENV_DATASET_DIR_ALIAS)
    if configured:
        return Path(configured).expanduser()
    return Path.cwd() / _DEFAULT_STORE_DIR


def _atomic_write_bytes(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temp_name = tempfile.mkstemp(prefix=f".{path.name}.", dir=str(path.parent))
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temp_name, path)
    except Exception:
        try:
            os.unlink(temp_name)
        except OSError:
            pass
        raise


def _write_json(path: Path, payload: Mapping[str, Any]) -> None:
    text = json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False)
    _atomic_write_bytes(path, (text + "\n").encode("utf-8"))


def _read_json(path: Path) -> dict[str, Any]:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        raise
    except Exception as exc:
        raise DatasetError(
            f"Could not read dataset metadata at {path}: {exc}",
            stage="dataset_management",
            cause=exc,
        ) from exc


class DatasetStore:
    """Filesystem-backed store of versioned, managed datasets.

    Layout::

        <root>/<dataset_name>/dataset.json
        <root>/<dataset_name>/v1/dataset.csv
        <root>/<dataset_name>/v1/metadata.json
        <root>/<dataset_name>/v2/...
    """

    MANIFEST_FILENAME = "dataset.json"
    METADATA_FILENAME = "metadata.json"
    DATA_FILENAME = "dataset.csv"

    def __init__(self, root: str | os.PathLike[str] | None = None):
        if root is None:
            root_path = default_dataset_dir()
        else:
            root_path = Path(root).expanduser()
        self.root = root_path.expanduser().resolve()
        self.root.mkdir(parents=True, exist_ok=True)

    # --------------------------------------------------------------- internals
    def _dataset_dir(self, name: str) -> Path:
        clean_name = sanitize_dataset_name(name)
        return self.root / clean_name

    def _manifest_path(self, name: str) -> Path:
        return self._dataset_dir(name) / self.MANIFEST_FILENAME

    def _version_dir(self, name: str, version: int) -> Path:
        return self._dataset_dir(name) / f"v{version}"

    def _metadata_path(self, name: str, version: int) -> Path:
        return self._version_dir(name, version) / self.METADATA_FILENAME

    def _read_manifest(self, name: str) -> dict[str, Any] | None:
        manifest_path = self._manifest_path(name)
        if not manifest_path.exists():
            return None
        return _read_json(manifest_path)

    def _existing_versions(self, name: str) -> list[int]:
        dataset_dir = self._dataset_dir(name)
        if not dataset_dir.exists():
            return []
        versions: list[int] = []
        for child in dataset_dir.iterdir():
            if child.is_dir() and child.name.startswith("v") and child.name[1:].isdigit():
                if (child / self.METADATA_FILENAME).exists():
                    versions.append(int(child.name[1:]))
        return sorted(versions)

    def _load_version(self, name: str, version: int) -> DatasetVersion:
        clean_name = sanitize_dataset_name(name)
        metadata_path = self._metadata_path(clean_name, version)
        if not metadata_path.exists():
            available = self._existing_versions(clean_name)
            raise DatasetNotFoundError(
                f"Dataset {clean_name!r} version {version} not found. "
                f"Available versions: {available}."
            )
        data = _read_json(metadata_path)
        data_file = data.get("file")
        if data_file:
            stored_path = (self._dataset_dir(clean_name) / data_file).resolve()
        else:
            stored_path = (self._version_dir(clean_name, version) / self.DATA_FILENAME).resolve()
        validation_data = data.get("validation", {})
        validation = (
            validation_data
            if isinstance(validation_data, ValidationResult)
            else ValidationResult.from_dict(validation_data if isinstance(validation_data, Mapping) else {})
        )
        row_count = int(data.get("row_count", 0))
        column_count = int(data.get("column_count", 0))
        schema = list(data.get("schema", []))
        size_bytes = int(data.get("size_bytes", 0))
        sha256 = str(data.get("sha256", ""))
        # Enrich stored validation results (older records may omit these).
        if validation.row_count == 0:
            validation.row_count = row_count
        if validation.column_count == 0:
            validation.column_count = column_count
        if validation.size_bytes is None:
            validation.size_bytes = size_bytes
        if not validation.sha256:
            validation.sha256 = sha256
        if not validation.schema:
            validation.schema = schema

        targets_data = data.get("targets", [])
        targets = [
            item if isinstance(item, TargetCandidate) else TargetCandidate.from_dict(item)
            for item in targets_data
            if isinstance(item, (TargetCandidate, Mapping))
        ]
        display_name = str(data.get("name", clean_name))
        source_filename = str(data.get("source_filename", f"{clean_name}.csv"))
        uploaded_at = str(data.get("uploaded_at", ""))
        profile = DatasetProfile(
            data.get("profile", {}) if isinstance(data.get("profile", {}), Mapping) else {},
            name=display_name,
            version=int(data.get("version", version)),
            filename=source_filename,
            validated=bool(validation.valid),
            size_bytes=size_bytes,
            targets=targets,
        )
        return DatasetVersion(
            name=display_name,
            version=int(data.get("version", version)),
            source_filename=source_filename,
            path=str(stored_path),
            format=str(data.get("format", "csv")),
            size_bytes=size_bytes,
            sha256=sha256,
            uploaded_at=uploaded_at,
            row_count=row_count,
            column_count=column_count,
            schema=schema,
            validation=validation,
            profile=profile,
            targets=targets,
            description=data.get("description"),
        )

    def _write_manifest(
        self,
        name: str,
        *,
        created_at: str,
        uploaded_at: str,
        versions: list[int],
        description: str | None = None,
    ) -> None:
        manifest = {
            "name": name,
            "created_at": created_at,
            "updated_at": uploaded_at,
            "latest_version": max(versions) if versions else None,
            "versions": sorted(versions),
            "description": description,
        }
        _write_json(self._manifest_path(name), manifest)

    # ------------------------------------------------------------------ upload
    def upload(
        self,
        source: str | os.PathLike[str],
        name: str | None = None,
        *,
        description: str | None = None,
    ) -> DatasetVersion:
        """Validate and store a CSV file as a new dataset version."""
        source_path = Path(source).expanduser()
        if not source_path.exists():
            raise DatasetNotFoundError(f"Dataset file not found: {source}", cause=None)
        if not source_path.is_file():
            raise DatasetError(f"Dataset path is not a file: {source}", stage="dataset_management")

        validation, frame, raw = _inspect_csv(source_path)
        if not validation.valid or frame is None or raw is None:
            details = "; ".join(validation.errors) or "unknown validation error"
            raise DatasetValidationError(
                f"Dataset validation failed for {source_path.name}: {details}",
                validation=validation,
            )

        dataset_name = (
            sanitize_dataset_name(name) if name is not None else sanitize_dataset_name(source_path.stem)
        )
        dataset_dir = self._dataset_dir(dataset_name)
        manifest = self._read_manifest(dataset_name)
        existing_versions = self._existing_versions(dataset_name)
        next_version = (max(existing_versions) if existing_versions else 0) + 1
        uploaded_at = _utc_now_iso()
        created_at = str(manifest.get("created_at")) if manifest and manifest.get("created_at") else uploaded_at
        versions = sorted(set(existing_versions + [next_version]))

        schema = infer_schema(frame)
        targets = detect_targets(frame, schema=schema)
        profile = profile_dataframe(frame, schema=schema, targets=targets)
        digest = hashlib.sha256(raw).hexdigest()
        version_dir = self._version_dir(dataset_name, next_version)
        version_dir.mkdir(parents=True, exist_ok=True)
        data_path = version_dir / self.DATA_FILENAME
        try:
            _atomic_write_bytes(data_path, raw)
            metadata = {
                "name": dataset_name,
                "version": next_version,
                "version_label": f"v{next_version}",
                "source_filename": source_path.name,
                "format": "csv",
                "file": f"v{next_version}/{self.DATA_FILENAME}",
                "size_bytes": len(raw),
                "sha256": digest,
                "uploaded_at": uploaded_at,
                "row_count": int(frame.shape[0]),
                "column_count": int(frame.shape[1]),
                "schema": _json_safe(schema),
                "validation": validation.to_dict(),
                "profile": profile,
                "targets": [candidate.to_dict() for candidate in targets],
                "description": description,
            }
            _write_json(version_dir / self.METADATA_FILENAME, metadata)
            self._write_manifest(
                dataset_name,
                created_at=created_at,
                uploaded_at=uploaded_at,
                versions=versions,
                description=description,
            )
        except Exception:
            shutil.rmtree(version_dir, ignore_errors=True)
            raise

        return self._load_version(dataset_name, next_version)

    # ----------------------------------------------------------------- queries
    def get(self, name: str, version: int | str | None = None) -> DatasetVersion:
        """Return metadata for a dataset version (latest by default)."""
        clean_name = sanitize_dataset_name(name)
        parsed_version = parse_version(version)
        manifest = self._read_manifest(clean_name)
        available = self._existing_versions(clean_name)
        if manifest is None and not available:
            raise DatasetNotFoundError(
                f"Dataset {clean_name!r} not found in store {self.root}."
            )
        if parsed_version is None:
            if manifest and manifest.get("latest_version"):
                parsed_version = int(manifest["latest_version"])
            elif available:
                parsed_version = max(available)
            else:
                raise DatasetNotFoundError(f"Dataset {clean_name!r} has no uploaded versions.")
        return self._load_version(clean_name, parsed_version)

    def list_versions(self, name: str) -> list[DatasetVersion]:
        """Return all versions of a dataset ordered from oldest to newest."""
        clean_name = sanitize_dataset_name(name)
        versions = self._existing_versions(clean_name)
        if not versions:
            raise DatasetNotFoundError(f"Dataset {clean_name!r} not found in store {self.root}.")
        return [self._load_version(clean_name, version) for version in versions]

    def list_datasets(self) -> list[DatasetSummary]:
        """List all managed datasets with their latest version summary."""
        summaries: list[DatasetSummary] = []
        if not self.root.exists():
            return summaries
        for child in sorted(self.root.iterdir(), key=lambda p: p.name.lower()):
            if not child.is_dir():
                continue
            manifest_path = child / self.MANIFEST_FILENAME
            if not manifest_path.exists():
                continue
            try:
                manifest = _read_json(manifest_path)
            except DatasetError:
                continue
            versions = [int(v) for v in manifest.get("versions", [])]
            if not versions:
                versions = self._existing_versions(child.name)
            if not versions:
                continue
            latest = int(manifest.get("latest_version") or max(versions))
            try:
                latest_record = self._load_version(str(manifest.get("name", child.name)), latest)
            except DatasetError:
                latest_record = None
            summaries.append(
                DatasetSummary(
                    name=str(manifest.get("name", child.name)),
                    latest_version=latest,
                    versions=versions,
                    created_at=str(manifest.get("created_at", "")),
                    updated_at=str(manifest.get("updated_at", "")),
                    row_count=latest_record.row_count if latest_record else 0,
                    column_count=latest_record.column_count if latest_record else 0,
                    size_bytes=latest_record.size_bytes if latest_record else 0,
                    description=manifest.get("description"),
                    validated=latest_record.validation.valid if latest_record else False,
                    uploaded_at=(
                        latest_record.uploaded_at
                        if latest_record
                        else str(manifest.get("updated_at", ""))
                    ),
                )
            )
        return summaries

    def exists(self, name: str, version: int | str | None = None) -> bool:
        try:
            if version is None:
                return bool(self._existing_versions(name))
            parsed = parse_version(version)
            return parsed in self._existing_versions(name)
        except DatasetError:
            return False

    def path(self, name: str, version: int | str | None = None) -> str:
        """Return the filesystem path to a version's stored CSV."""
        return self.get(name, version).path

    def load(self, name: str, version: int | str | None = None) -> pd.DataFrame:
        """Load a managed dataset version into a pandas DataFrame."""
        record = self.get(name, version)
        try:
            return pd.read_csv(record.path)
        except Exception as exc:
            raise DatasetError(
                f"Failed to load dataset {record.name!r} {record.version_label}: {exc}",
                stage="dataset_management",
                cause=exc,
            ) from exc

    def get_metadata(
        self, name: str, version: int | str | None = None
    ) -> DatasetVersion:
        """Alias for :meth:`get` returning stored metadata for a version."""
        return self.get(name, version)

    def has_dataset(self, name: str) -> bool:
        """Return True if a managed dataset with this name exists."""
        try:
            return bool(self._existing_versions(name))
        except DatasetError:
            return False

    def validate_file(self, source: str | os.PathLike[str]) -> ValidationResult:
        """Validate a CSV file on disk without storing it."""
        return validate_csv(source)

    def profile_file(self, source: str | os.PathLike[str]) -> DatasetProfile:
        """Profile a CSV file on disk without storing it."""
        source_path = Path(source).expanduser()
        validation, frame, raw = _inspect_csv(source_path)
        if not validation.valid or frame is None:
            raise DatasetValidationError(
                f"Dataset validation failed for {source_path.name}: "
                + "; ".join(validation.error_messages),
                validation=validation,
            )
        schema = infer_schema(frame)
        targets = detect_targets(frame, schema=schema)
        profile_data = profile_dataframe(frame, schema=schema, targets=targets)
        try:
            name = sanitize_dataset_name(source_path.stem)
        except DatasetError:
            name = source_path.stem
        return DatasetProfile(
            profile_data,
            name=name,
            version=None,
            filename=source_path.name,
            validated=validation.valid,
            size_bytes=len(raw) if raw is not None else int(source_path.stat().st_size),
            targets=targets,
        )

    def profile(self, name: str, version: int | str | None = None) -> DatasetProfile:
        """Return the stored profile for a dataset version."""
        return self.get(name, version).profile

    def validate(
        self,
        source: str | os.PathLike[str],
        version: int | str | None = None,
    ) -> ValidationResult:
        """Validate a CSV path or return stored validation for a managed dataset."""
        text = str(source)
        candidate_path = Path(text).expanduser()
        if candidate_path.exists():
            return validate_csv(candidate_path)
        if is_valid_dataset_name(text):
            try:
                return self.get(text, version).validation
            except DatasetNotFoundError:
                pass
        # Return a normal validation result with a clear "not found" error.
        return validate_csv(candidate_path)

    def detect_targets(
        self,
        name: str,
        version: int | str | None = None,
        max_candidates: int | None = None,
    ) -> list[TargetCandidate]:
        """Return detected target candidates for a dataset version."""
        record = self.get(name, version)
        if max_candidates is None:
            return list(record.targets)
        return list(record.targets[:max_candidates])

    def preview(
        self,
        name: str,
        version: int | str | None = None,
        rows: int = 10,
        offset: int = 0,
    ) -> DatasetPreview:
        """Return a preview slice of rows plus column information."""
        if isinstance(rows, bool) or not isinstance(rows, int) or rows < 0:
            raise DatasetError("rows must be a non-negative integer.", stage="dataset_preview")
        if isinstance(offset, bool) or not isinstance(offset, int) or offset < 0:
            raise DatasetError("offset must be a non-negative integer.", stage="dataset_preview")
        record = self.get(name, version)
        limit = rows
        try:
            if limit == 0:
                frame = pd.read_csv(record.path, nrows=0)
            else:
                frame = pd.read_csv(record.path, nrows=offset + limit)
        except Exception as exc:
            raise DatasetError(
                f"Failed to read preview for dataset {record.name!r}: {exc}",
                stage="dataset_preview",
                cause=exc,
            ) from exc
        sliced = frame.iloc[offset : offset + limit]
        # ``to_dict`` preserves per-column dtypes; ``iterrows`` upcasts mixed
        # int/float rows to floats.
        preview_rows = [
            {str(key): _json_safe(value) for key, value in row.items()}
            for row in sliced.to_dict(orient="records")
        ]

        column_info: list[dict[str, Any]] = []
        for col in record.schema:
            info = dict(col)
            info.setdefault("missing_count", 0)
            info.setdefault("missing_pct", 0.0)
            info.setdefault("missing_percentage", info["missing_pct"])
            info.setdefault("non_null_count", record.row_count - int(info["missing_count"]))
            column_info.append(_json_safe(info))

        return DatasetPreview(
            name=record.name,
            version=record.version,
            columns=column_info,
            rows=preview_rows,
            total_rows=record.row_count,
            total_columns=record.column_count,
            offset=offset,
            limit=limit,
            filename=record.source_filename,
        )

    def resolve(
        self,
        reference: str | os.PathLike[str],
        version: int | str | None = None,
        *,
        strict: bool = True,
    ) -> str:
        """Resolve a file path or managed dataset reference to a CSV path."""
        text = str(reference)
        explicit_version = parse_version(version)
        if explicit_version is None and os.path.isfile(text):
            return text
        if explicit_version is not None and os.path.isfile(text):
            raise DatasetVersionError(
                "dataset_version can only be used with a managed dataset name, not a file path."
            )
        ref_name, ref_version = parse_dataset_reference(text)
        requested_version = explicit_version if explicit_version is not None else ref_version
        if not is_valid_dataset_name(ref_name):
            if strict:
                raise DatasetNotFoundError(f"Managed dataset {text!r} not found.")
            return text
        try:
            record = self.get(ref_name, requested_version)
            return record.path
        except DatasetNotFoundError:
            if strict:
                raise
            return text

    # ---------------------------------------------------------------- deletion
    def delete(self, name: str, version: int | str | None = None) -> None:
        """Delete a dataset (all versions) or one specific version."""
        clean_name = sanitize_dataset_name(name)
        dataset_dir = self._dataset_dir(clean_name)
        if not dataset_dir.exists():
            raise DatasetNotFoundError(f"Dataset {clean_name!r} not found in store {self.root}.")
        if version is None:
            shutil.rmtree(dataset_dir)
            return
        parsed_version = parse_version(version)
        assert parsed_version is not None
        version_dir = self._version_dir(clean_name, parsed_version)
        if not version_dir.exists():
            available = self._existing_versions(clean_name)
            raise DatasetNotFoundError(
                f"Dataset {clean_name!r} version {parsed_version} not found. "
                f"Available versions: {available}."
            )
        shutil.rmtree(version_dir)
        remaining = self._existing_versions(clean_name)
        if not remaining:
            shutil.rmtree(dataset_dir, ignore_errors=True)
            return
        manifest = self._read_manifest(clean_name) or {}
        self._write_manifest(
            clean_name,
            created_at=str(manifest.get("created_at", _utc_now_iso())),
            uploaded_at=str(manifest.get("updated_at", _utc_now_iso())),
            versions=remaining,
            description=manifest.get("description"),
        )


# Friendly aliases for discoverability / compatibility.
DatasetManager = DatasetStore
PreviewResult = DatasetPreview
profile_frame = profile_dataframe


# ---------------------------------------------------------------------------
# Module-level convenience helpers using the default store
# ---------------------------------------------------------------------------

def _resolve_store(store: DatasetStore | None) -> DatasetStore:
    if store is not None:
        if not isinstance(store, DatasetStore):
            raise DatasetError(
                f"Expected a DatasetStore instance, got {type(store).__name__}.",
                stage="dataset_management",
            )
        return store
    return DatasetStore()


def upload_dataset(
    source: str | os.PathLike[str],
    name: str | None = None,
    *,
    description: str | None = None,
    store: DatasetStore | None = None,
) -> DatasetVersion:
    return _resolve_store(store).upload(source, name=name, description=description)


def list_datasets(store: DatasetStore | None = None) -> list[DatasetSummary]:
    return _resolve_store(store).list_datasets()


def list_dataset_versions(
    name: str, store: DatasetStore | None = None
) -> list[DatasetVersion]:
    return _resolve_store(store).list_versions(name)


def get_dataset(
    name: str,
    version: int | str | None = None,
    store: DatasetStore | None = None,
) -> DatasetVersion:
    return _resolve_store(store).get(name, version)


def load_dataset(
    name: str,
    version: int | str | None = None,
    store: DatasetStore | None = None,
) -> pd.DataFrame:
    return _resolve_store(store).load(name, version)


def preview_dataset(
    name: str,
    version: int | str | None = None,
    rows: int = 10,
    offset: int = 0,
    store: DatasetStore | None = None,
) -> DatasetPreview:
    return _resolve_store(store).preview(name, version, rows=rows, offset=offset)


def profile_dataset(
    name: str,
    version: int | str | None = None,
    store: DatasetStore | None = None,
) -> dict[str, Any]:
    return _resolve_store(store).profile(name, version)


def detect_dataset_targets(
    name: str,
    version: int | str | None = None,
    max_candidates: int | None = None,
    store: DatasetStore | None = None,
) -> list[TargetCandidate]:
    return _resolve_store(store).detect_targets(name, version, max_candidates=max_candidates)


def resolve_dataset_path(
    reference: str | os.PathLike[str],
    version: int | str | None = None,
    *,
    strict: bool = True,
    store: DatasetStore | None = None,
) -> str:
    return _resolve_store(store).resolve(reference, version, strict=strict)


__all__ = [
    "DatasetStore",
    "DatasetManager",
    "DatasetVersion",
    "DatasetSummary",
    "DatasetPreview",
    "DatasetProfile",
    "PreviewResult",
    "ValidationResult",
    "ValidationIssue",
    "TargetCandidate",
    "compute_sha256",
    "profile_frame",
    "validate_csv",
    "validate_dataframe",
    "infer_schema",
    "infer_logical_type",
    "profile_dataframe",
    "detect_targets",
    "detect_target",
    "sanitize_dataset_name",
    "parse_version",
    "parse_dataset_reference",
    "default_dataset_dir",
    "upload_dataset",
    "list_datasets",
    "list_dataset_versions",
    "get_dataset",
    "load_dataset",
    "preview_dataset",
    "profile_dataset",
    "detect_dataset_targets",
    "resolve_dataset_path",
]
