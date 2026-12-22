"""Class imbalance handling applied to training data only."""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.neighbors import NearestNeighbors

from .errors import PreprocessingError

IMBALANCE_STRATEGIES = ("none", "class_weight", "oversample", "undersample", "smote")


def _normalise_strategy(strategy: Any) -> str:
    value = str(strategy).strip().lower()
    aliases = {
        "random_oversample": "oversample",
        "oversampling": "oversample",
        "random_undersample": "undersample",
        "undersampling": "undersample",
        "balanced": "class_weight",
    }
    value = aliases.get(value, value)
    if value not in IMBALANCE_STRATEGIES:
        raise PreprocessingError(
            f"Unknown imbalance strategy {strategy!r}. "
            f"Expected one of {IMBALANCE_STRATEGIES}."
        )
    return value


def class_counts(y: np.ndarray) -> dict[str, int]:
    """Return class counts as a JSON-friendly string-keyed dictionary."""
    classes, counts = np.unique(np.asarray(y), return_counts=True)
    return {str(cls): int(count) for cls, count in zip(classes, counts)}


def _to_2d_array(X: Any) -> np.ndarray:
    array = np.asarray(X, dtype=float)
    if array.ndim == 1:
        array = array.reshape(-1, 1)
    return array


class ClassImbalanceHandler:
    """Balance classification targets without touching validation/test data.

    Strategies
    ----------
    none:
        Leave the data unchanged.
    class_weight:
        Keep rows unchanged and let supported estimators use balanced class
        weights (no synthetic rows, no leakage).
    oversample:
        Randomly duplicate minority-class training rows to the majority count.
    undersample:
        Randomly reduce majority classes to the minority count.
    smote:
        Create interpolated minority-class samples between nearest neighbours.
    """

    def __init__(
        self,
        strategy: str = "none",
        random_state: int = 42,
    ):
        self.strategy = strategy
        self.random_state = random_state

    def apply(
        self, X: Any, y: Any, task: str = "classification"
    ) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
        strategy = _normalise_strategy(self.strategy)
        X_arr = _to_2d_array(X)
        y_arr = np.asarray(y)
        if len(X_arr) != len(y_arr):
            raise PreprocessingError("Class imbalance handling received mismatched X and y.")
        before = class_counts(y_arr)
        meta: dict[str, Any] = {
            "strategy": strategy,
            "applied": False,
            "mode": "none",
            "use_class_weight": False,
            "rows_before": int(len(y_arr)),
            "rows_after": int(len(y_arr)),
            "before": before,
            "after": dict(before),
            "reason": None,
        }

        if strategy == "none":
            return X_arr, y_arr, meta
        if task != "classification":
            meta["reason"] = "only applicable to classification"
            return X_arr, y_arr, meta
        if strategy == "class_weight":
            meta["applied"] = True
            meta["mode"] = "class_weight"
            meta["use_class_weight"] = True
            meta["reason"] = "estimated from training labels"
            return X_arr, y_arr, meta

        classes, counts = np.unique(y_arr, return_counts=True)
        if len(classes) < 2:
            meta["reason"] = "target has fewer than 2 classes"
            return X_arr, y_arr, meta

        rng = np.random.RandomState(self.random_state)
        if strategy == "oversample":
            X_new, y_new = self._oversample(X_arr, y_arr, classes, counts, rng)
        elif strategy == "undersample":
            X_new, y_new = self._undersample(X_arr, y_arr, classes, counts, rng)
        else:
            X_new, y_new = self._smote(X_arr, y_arr, classes, counts, rng)

        meta["applied"] = True
        meta["mode"] = "resample"
        meta["rows_after"] = int(len(y_new))
        meta["after"] = class_counts(y_new)
        return X_new, y_new, meta

    @staticmethod
    def _oversample(
        X: np.ndarray,
        y: np.ndarray,
        classes: np.ndarray,
        counts: np.ndarray,
        rng: np.random.RandomState,
    ) -> tuple[np.ndarray, np.ndarray]:
        target = int(counts.max())
        X_parts = [X]
        y_parts = [y]
        for cls, count in zip(classes, counts):
            if int(count) >= target:
                continue
            indices = np.flatnonzero(y == cls)
            extra = target - int(count)
            chosen = rng.choice(indices, size=extra, replace=True)
            X_parts.append(X[chosen])
            y_parts.append(np.full(extra, cls, dtype=y.dtype))
        return np.vstack(X_parts), np.concatenate(y_parts)

    @staticmethod
    def _undersample(
        X: np.ndarray,
        y: np.ndarray,
        classes: np.ndarray,
        counts: np.ndarray,
        rng: np.random.RandomState,
    ) -> tuple[np.ndarray, np.ndarray]:
        target = int(counts.min())
        selected: list[np.ndarray] = []
        for cls in classes:
            indices = np.flatnonzero(y == cls)
            chosen = rng.choice(indices, size=target, replace=False)
            selected.append(chosen)
        chosen_all = np.concatenate(selected)
        rng.shuffle(chosen_all)
        return X[chosen_all], y[chosen_all]

    @staticmethod
    def _smote(
        X: np.ndarray,
        y: np.ndarray,
        classes: np.ndarray,
        counts: np.ndarray,
        rng: np.random.RandomState,
    ) -> tuple[np.ndarray, np.ndarray]:
        target = int(counts.max())
        n_features = X.shape[1]
        X_parts = [X]
        y_parts = [y]
        for cls, count in zip(classes, counts):
            count = int(count)
            if count >= target:
                continue
            class_X = X[y == cls]
            n_synthetic = target - count
            if count < 2:
                chosen = rng.choice(np.arange(count), size=n_synthetic, replace=True)
                synthetic = class_X[chosen]
            else:
                k = min(5, count - 1)
                neighbors = NearestNeighbors(n_neighbors=k + 1).fit(class_X)
                neighbor_indices = neighbors.kneighbors(
                    class_X, return_distance=False
                )[:, 1:]
                base_indices = rng.randint(0, count, size=n_synthetic)
                neighbor_choices = neighbor_indices[
                    base_indices, rng.randint(0, k, size=n_synthetic)
                ]
                gaps = rng.rand(n_synthetic, n_features)
                synthetic = class_X[base_indices] + gaps * (
                    class_X[neighbor_choices] - class_X[base_indices]
                )
            X_parts.append(synthetic)
            y_parts.append(np.full(n_synthetic, cls, dtype=y.dtype))
        X_new = np.vstack(X_parts)
        y_new = np.concatenate(y_parts)
        permutation = rng.permutation(len(y_new))
        return X_new[permutation], y_new[permutation]
