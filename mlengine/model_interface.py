"""Common model interface and scikit-learn-backed model wrappers."""

from __future__ import annotations

import warnings
from abc import ABC, abstractmethod
from typing import Any

import numpy as np

from .errors import TrainingError


class BaseModel(ABC):
    """Common interface implemented by every MLCLI model backend.

    All models expose ``fit``, ``predict``, optional ``predict_proba``,
    hyperparameter access (``get_params``/``set_params``), ``clone``, feature
    importance and early-stopping metadata. This makes scikit-learn, XGBoost,
    LightGBM and PyTorch models interchangeable in cross-validation, model
    selection and hyperparameter optimization.
    """

    name: str = "base"
    task: str | None = None
    category: str = "classification"
    backend: str = "custom"
    supports_proba: bool = False
    supports_feature_importance: bool = False
    supports_early_stopping: bool = False

    def __init__(
        self,
        *,
        name: str | None = None,
        task: str | None = None,
        category: str | None = None,
        early_stopping: bool = False,
        early_stopping_rounds: int = 10,
        early_stopping_metric: str | None = None,
        validation_fraction: float = 0.1,
        random_state: int | None = None,
        **params: Any,
    ) -> None:
        if name is not None:
            self.name = name
        if task is not None:
            self.task = task
        if category is not None:
            self.category = category
        self.early_stopping = bool(early_stopping)
        self.early_stopping_rounds = int(early_stopping_rounds)
        if early_stopping_metric is not None:
            early_stopping_metric = str(early_stopping_metric).strip().lower() or None
        self.early_stopping_metric = early_stopping_metric
        self.validation_fraction = float(validation_fraction)
        self.random_state = random_state
        self.params: dict[str, Any] = dict(params)
        self.is_fitted_ = False
        self.early_stopping_info_: dict[str, Any] = {
            "applicable": bool(self.supports_early_stopping),
            "enabled": bool(self.early_stopping and self.supports_early_stopping),
            "rounds": self.early_stopping_rounds,
            "metric": self.early_stopping_metric or "loss",
        }

    # ------------------------------------------------------------------ core
    @abstractmethod
    def fit(self, X: Any, y: Any, **fit_kwargs: Any) -> "BaseModel":
        """Fit the model and return ``self``."""

    @abstractmethod
    def predict(self, X: Any) -> np.ndarray:
        """Return predictions for ``X``."""

    def predict_proba(self, X: Any) -> np.ndarray:
        """Return class probabilities when supported by the backend."""
        raise NotImplementedError(
            f"Model {self.name!r} does not support predict_proba."
        )

    @property
    def is_fitted(self) -> bool:
        return bool(getattr(self, "is_fitted_", False))

    def _require_fitted(self) -> None:
        if not self.is_fitted:
            raise TrainingError(
                f"Model {self.name!r} is not fitted yet. Call fit() first."
            )

    # ------------------------------------------------------- hyperparameters
    def get_params(self, deep: bool = True) -> dict[str, Any]:
        params = dict(self.params)
        if self.random_state is not None:
            params.setdefault("random_state", self.random_state)
        params.setdefault("early_stopping", self.early_stopping)
        params.setdefault("early_stopping_rounds", self.early_stopping_rounds)
        params.setdefault("early_stopping_metric", self.early_stopping_metric)
        params.setdefault("validation_fraction", self.validation_fraction)
        return params

    def set_params(self, **params: Any) -> "BaseModel":
        for key, value in params.items():
            if key == "early_stopping":
                self.early_stopping = bool(value)
            elif key == "early_stopping_rounds":
                self.early_stopping_rounds = int(value)
            elif key == "early_stopping_metric":
                self.early_stopping_metric = (
                    str(value).strip().lower() or None if value is not None else None
                )
            elif key == "validation_fraction":
                self.validation_fraction = float(value)
            elif key == "random_state":
                self.random_state = value
                self.params["random_state"] = value
            else:
                self.params[key] = value
        return self

    def clone(self) -> "BaseModel":
        params = dict(self.params)
        if self.random_state is not None:
            params.setdefault("random_state", self.random_state)
        clone = type(self)(
            name=self.name,
            task=self.task,
            category=self.category,
            early_stopping=self.early_stopping,
            early_stopping_rounds=self.early_stopping_rounds,
            early_stopping_metric=self.early_stopping_metric,
            validation_fraction=self.validation_fraction,
            **params,
        )
        return clone

    # Needed for compatibility with newer scikit-learn cloning utilities.
    def __sklearn_clone__(self) -> "BaseModel":
        return self.clone()

    def score(self, X: Any, y: Any) -> float:
        y_pred = np.asarray(self.predict(X))
        y_arr = np.asarray(y)
        if self.task == "classification":
            return float(np.mean(y_pred == y_arr))
        ss_res = float(np.sum((y_arr - y_pred) ** 2))
        ss_tot = float(np.sum((y_arr - np.mean(y_arr)) ** 2))
        return 1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0

    # --------------------------------------------------------- introspection
    def feature_importance_values(self) -> np.ndarray | None:
        return None

    def feature_importance(self, feature_names: list[str] | None = None) -> dict[str, float]:
        values = self.feature_importance_values()
        if values is None:
            return {}
        values = np.ravel(np.asarray(values, dtype=float))
        if feature_names is None or len(feature_names) != len(values):
            feature_names = [f"feature_{i}" for i in range(len(values))]
        abs_values = np.abs(values)
        total = float(np.sum(abs_values))
        if total > 0:
            abs_values = abs_values / total
        pairs = sorted(
            ((str(n), float(v)) for n, v in zip(feature_names, abs_values)),
            key=lambda item: item[1],
            reverse=True,
        )
        return dict(pairs)

    @property
    def model_category(self) -> str:
        return self.category

    def unwrap(self) -> Any:
        """Return the underlying backend estimator when there is one."""
        return getattr(self, "estimator_", self)

    def __repr__(self) -> str:  # pragma: no cover - cosmetic
        state = "fitted" if self.is_fitted else "unfitted"
        return f"{type(self).__name__}(name={self.name!r}, task={self.task!r}, {state})"


class SklearnModel(BaseModel):
    """Adapts any scikit-learn style estimator to :class:`BaseModel`."""

    backend = "sklearn"

    def __init__(
        self,
        estimator: Any,
        *,
        name: str | None = None,
        task: str | None = None,
        category: str | None = None,
        early_stopping: bool = False,
        early_stopping_rounds: int = 10,
        early_stopping_metric: str | None = None,
        validation_fraction: float = 0.1,
        **params: Any,
    ) -> None:
        if isinstance(estimator, type):
            template = estimator()
        else:
            template = estimator
        if template is None:
            raise TrainingError("SklearnModel requires an estimator instance or class.")
        self.estimator_class = type(template)
        self._template = template
        if params:
            try:
                self._template.set_params(**params)
            except Exception as exc:
                raise TrainingError(
                    f"Invalid hyperparameters for model {name or self.estimator_class.__name__!r}: {exc}",
                    cause=exc,
                ) from exc
        self._requested_params = dict(params)
        inferred_task = task
        if inferred_task is None:
            inferred_task = (
                "classification"
                if hasattr(template, "predict_proba")
                and not self._is_regressor_template(template)
                else "regression"
            )
        inferred_category = category or inferred_task
        super().__init__(
            name=name or self.estimator_class.__name__.lower(),
            task=inferred_task,
            category=inferred_category,
            early_stopping=early_stopping,
            early_stopping_rounds=early_stopping_rounds,
            early_stopping_metric=early_stopping_metric,
            validation_fraction=validation_fraction,
            random_state=None,
        )
        template_params = self._template.get_params(deep=False)
        self.random_state = template_params.get("random_state")
        self.supports_proba = bool(
            self.task == "classification" and hasattr(self._template, "predict_proba")
        )
        self.supports_feature_importance = bool(
            hasattr(self._template, "feature_importances_")
            or hasattr(self._template, "coef_")
        )
        self._is_early_stopping_class = self._detect_early_stopping_support()
        self.supports_early_stopping = self._is_early_stopping_class
        self.early_stopping_info_ = {
            "applicable": self.supports_early_stopping,
            "enabled": bool(self.early_stopping and self.supports_early_stopping),
            "rounds": self.early_stopping_rounds,
            "metric": self.early_stopping_metric or "loss",
        }

    @staticmethod
    def _is_regressor_template(estimator: Any) -> bool:
        try:
            from sklearn.base import is_regressor

            return bool(is_regressor(estimator))
        except Exception:
            return "Regressor" in type(estimator).__name__

    def _detect_early_stopping_support(self) -> bool:
        cls_name = self.estimator_class.__name__
        return cls_name in (
            "GradientBoostingClassifier",
            "GradientBoostingRegressor",
            "HistGradientBoostingClassifier",
            "HistGradientBoostingRegressor",
        )

    # ------------------------------------------------------- hyperparameters
    def get_params(self, deep: bool = True) -> dict[str, Any]:
        params = dict(self._template.get_params(deep=deep))
        if "early_stopping" not in params:
            params["early_stopping"] = self.early_stopping
        params.setdefault("early_stopping_rounds", self.early_stopping_rounds)
        params.setdefault("early_stopping_metric", self.early_stopping_metric)
        params.setdefault("validation_fraction", self.validation_fraction)
        return params

    def set_params(self, **params: Any) -> "SklearnModel":
        estimator_params: dict[str, Any] = {}
        template_params = self._template.get_params(deep=False)
        for key, value in params.items():
            if key == "early_stopping":
                self.early_stopping = bool(value)
            elif key == "early_stopping_rounds":
                self.early_stopping_rounds = int(value)
            elif key == "early_stopping_metric":
                self.early_stopping_metric = (
                    str(value).strip().lower() or None if value is not None else None
                )
            elif key == "validation_fraction":
                self.validation_fraction = float(value)
            elif key in template_params:
                estimator_params[key] = value
            else:
                raise ValueError(
                    f"Invalid parameter {key!r} for model {self.name!r}. "
                    f"Valid parameters include {sorted(template_params)}"
                )
        if estimator_params:
            try:
                self._template.set_params(**estimator_params)
            except Exception as exc:
                raise ValueError(
                    f"Invalid parameter value for model {self.name!r}: {exc}"
                ) from exc
            self._requested_params.update(estimator_params)
            if "random_state" in estimator_params:
                self.random_state = estimator_params["random_state"]
        self.early_stopping_info_["enabled"] = bool(
            self.early_stopping and self.supports_early_stopping
        )
        self.early_stopping_info_["rounds"] = self.early_stopping_rounds
        self.early_stopping_info_["metric"] = self.early_stopping_metric or "loss"
        return self

    def clone(self) -> "SklearnModel":
        try:
            from sklearn.base import clone as sklearn_clone

            template = sklearn_clone(self._template)
        except Exception:
            template = self.estimator_class(**self._template.get_params(deep=False))
        return type(self)(
            template,
            name=self.name,
            task=self.task,
            category=self.category,
            early_stopping=self.early_stopping,
            early_stopping_rounds=self.early_stopping_rounds,
            early_stopping_metric=self.early_stopping_metric,
            validation_fraction=self.validation_fraction,
        )

    # ------------------------------------------------------------------ fit
    def _build_estimator(self) -> Any:
        try:
            from sklearn.base import clone as sklearn_clone

            estimator = sklearn_clone(self._template)
        except Exception:
            estimator = self.estimator_class(**self._template.get_params(deep=False))

        if self.early_stopping and self.supports_early_stopping:
            cls_name = type(estimator).__name__
            est_params = estimator.get_params(deep=False)
            if cls_name in ("GradientBoostingClassifier", "GradientBoostingRegressor"):
                if est_params.get("n_iter_no_change") is None:
                    estimator.set_params(
                        n_iter_no_change=self.early_stopping_rounds,
                        validation_fraction=self.validation_fraction,
                    )
            elif cls_name in (
                "HistGradientBoostingClassifier",
                "HistGradientBoostingRegressor",
            ):
                updates: dict[str, Any] = {
                    "early_stopping": True,
                    "n_iter_no_change": self.early_stopping_rounds,
                    "validation_fraction": self.validation_fraction,
                }
                scoring = _hist_gradient_boosting_scoring(self.early_stopping_metric)
                if scoring is not None and "scoring" in est_params:
                    updates["scoring"] = scoring
                estimator.set_params(**updates)
        return estimator

    def _fit_estimator(self, estimator: Any, X: Any, y: Any) -> None:
        with warnings.catch_warnings():
            # sklearn 1.9+ deprecates SVC(probability=True) in favour of
            # CalibratedClassifierCV, but still supports it and it keeps the
            # hyperparameter surface simple (C, gamma, kernel, ...).
            warnings.filterwarnings(
                "ignore",
                message=".*probability.*deprecated.*",
                category=FutureWarning,
            )
            warnings.filterwarnings(
                "ignore",
                message=".*'C' was deprecated.*",
                category=FutureWarning,
            )
            estimator.fit(X, y)

    def _finalize_early_stopping(self, estimator: Any) -> None:
        info: dict[str, Any] = {
            "applicable": bool(self.supports_early_stopping),
            "enabled": bool(self.early_stopping and self.supports_early_stopping),
            "rounds": self.early_stopping_rounds,
            "validation_fraction": self.validation_fraction,
            "metric": self.early_stopping_metric or "loss",
            "stopped_early": False,
        }
        if not self.supports_early_stopping:
            self.early_stopping_info_ = info
            return
        requested = None
        actual = None
        estimator_params = estimator.get_params(deep=False)
        if "n_iter" in estimator_params:  # HistGradientBoosting
            requested = estimator_params.get("n_iter")
            actual = getattr(estimator, "n_iter_", None)
        elif "n_estimators" in estimator_params:
            requested = estimator_params.get("n_estimators")
            actual = getattr(estimator, "n_estimators_", None)
        if actual is not None:
            try:
                actual = int(actual)
            except Exception:
                actual = None
        if info["enabled"] and requested is not None and actual is not None:
            try:
                info["stopped_early"] = bool(int(actual) < int(requested))
            except Exception:
                pass
        if actual is not None:
            info["n_iterations_run"] = int(actual)
            info["best_iteration"] = int(actual)
        if requested is not None:
            info["max_iterations"] = int(requested)
        if (
            self.estimator_class.__name__
            in ("GradientBoostingClassifier", "GradientBoostingRegressor")
            and self.early_stopping_metric
            and self.early_stopping_metric not in ("loss", "deviance", "val_loss")
        ):
            info["metric"] = "loss"
            info["metric_note"] = (
                "scikit-learn GradientBoosting early stopping monitors the "
                "training loss only."
            )
        self.early_stopping_info_ = info

    def fit(self, X: Any, y: Any, **fit_kwargs: Any) -> "SklearnModel":
        estimator = self._build_estimator()
        try:
            self._fit_estimator(estimator, X, y)
        except Exception as exc:
            raise TrainingError(
                f"Fitting model {self.name!r} failed: {exc}", cause=exc
            ) from exc
        self.estimator_ = estimator
        self.is_fitted_ = True
        self._finalize_early_stopping(estimator)
        return self

    # ----------------------------------------------------------- prediction
    def predict(self, X: Any) -> np.ndarray:
        self._require_fitted()
        return np.asarray(self.estimator_.predict(X))

    def predict_proba(self, X: Any) -> np.ndarray:
        self._require_fitted()
        if not hasattr(self.estimator_, "predict_proba"):
            raise NotImplementedError(
                f"Model {self.name!r} does not support predict_proba."
            )
        return np.asarray(self.estimator_.predict_proba(X))

    def decision_function(self, X: Any) -> np.ndarray:
        self._require_fitted()
        return np.asarray(self.estimator_.decision_function(X))

    def feature_importance_values(self) -> np.ndarray | None:
        if not self.is_fitted:
            values = getattr(self._template, "feature_importances_", None)
            if values is not None:
                return np.asarray(values, dtype=float)
            coef = getattr(self._template, "coef_", None)
        else:
            estimator = self.estimator_
            values = getattr(estimator, "feature_importances_", None)
            coef = getattr(estimator, "coef_", None)
            if values is not None:
                return np.asarray(values, dtype=float)
        if coef is not None:
            coef = np.asarray(coef, dtype=float)
            if coef.ndim == 1:
                return np.abs(coef)
            return np.abs(coef).mean(axis=0)
        return None

    def __getattr__(self, item: str) -> Any:
        # Delegate fitted estimator attributes such as classes_, coef_,
        # feature_importances_, n_features_in_, etc.
        if item.startswith("__") and item.endswith("__"):
            raise AttributeError(item)
        estimator = self.__dict__.get("estimator_")
        if estimator is not None and hasattr(estimator, item):
            return getattr(estimator, item)
        template = self.__dict__.get("_template")
        if template is not None and hasattr(template, item):
            return getattr(template, item)
        raise AttributeError(item)


def _hist_gradient_boosting_scoring(metric: str | None) -> str | None:
    if not metric:
        return None
    mapping = {
        "accuracy": "accuracy",
        "precision": "precision_weighted",
        "recall": "recall_weighted",
        "f1": "f1_weighted",
        "roc_auc": "roc_auc",
        "r2": "r2",
        "rmse": "neg_root_mean_squared_error",
        "mse": "neg_mean_squared_error",
        "mae": "neg_mean_absolute_error",
    }
    return mapping.get(metric.lower())


def _xgboost_eval_metric(metric: str | None, task: str | None) -> str | None:
    if not metric:
        return None
    key = metric.lower()
    if key in ("loss", "val_loss", "deviance"):
        return None
    if task == "classification":
        mapping = {
            "accuracy": "error",
            "precision": "logloss",
            "recall": "logloss",
            "f1": "logloss",
            "roc_auc": "auc",
        }
    else:
        mapping = {
            "r2": "rmse",
            "rmse": "rmse",
            "mse": "rmse",
            "mae": "mae",
        }
    return mapping.get(key, key)


def _lightgbm_eval_metric(
    metric: str | None, task: str | None, n_classes: int | None = None
) -> str | None:
    if not metric:
        return None
    key = metric.lower()
    if key in ("loss", "val_loss", "deviance"):
        return None
    if task == "classification":
        binary = n_classes in (None, 2)
        mapping = {
            "accuracy": "binary_error" if binary else "multi_error",
            "precision": "binary_logloss" if binary else "multi_logloss",
            "recall": "binary_logloss" if binary else "multi_logloss",
            "f1": "binary_logloss" if binary else "multi_logloss",
            "roc_auc": "auc",
        }
    else:
        mapping = {
            "r2": "l2",
            "rmse": "rmse",
            "mse": "l2",
            "mae": "l1",
        }
    return mapping.get(key, key)


def _split_early_stopping_validation(
    X: Any,
    y: Any,
    *,
    task: str,
    validation_fraction: float,
    random_state: int | None,
):
    from sklearn.model_selection import train_test_split

    n_samples = len(y)
    if n_samples < 4:
        return None
    fraction = float(validation_fraction)
    if not 0 < fraction < 1:
        fraction = 0.1
    n_val = max(1, int(round(n_samples * fraction)))
    n_val = min(n_val, n_samples - 2)
    if n_val < 1:
        return None
    stratify = None
    if task == "classification":
        y_arr = np.asarray(y)
        _, counts = np.unique(y_arr, return_counts=True)
        n_train = n_samples - n_val
        if len(counts) >= 2 and counts.min() >= 2 and n_train >= len(counts) and n_val >= len(counts):
            stratify = y_arr
    X_fit, X_val, y_fit, y_val = train_test_split(
        X,
        y,
        test_size=n_val,
        random_state=random_state,
        stratify=stratify,
    )
    return X_fit, X_val, y_fit, y_val


class XGBoostModel(SklearnModel):
    """XGBoost classifier/regressor wrapper with early stopping support."""

    backend = "xgboost"

    def _detect_early_stopping_support(self) -> bool:
        return True

    def _fit_estimator(self, estimator: Any, X: Any, y: Any) -> None:
        if not self.early_stopping:
            try:
                estimator.fit(X, y, verbose=False)
            except TypeError:
                estimator.fit(X, y)
            return

        split = _split_early_stopping_validation(
            X,
            y,
            task=self.task or "classification",
            validation_fraction=self.validation_fraction,
            random_state=self.random_state,
        )
        if split is None:
            try:
                estimator.fit(X, y, verbose=False)
            except TypeError:
                estimator.fit(X, y)
            return
        X_fit, X_val, y_fit, y_val = split
        params = estimator.get_params(deep=False)
        if "early_stopping_rounds" in params:
            try:
                estimator.set_params(early_stopping_rounds=self.early_stopping_rounds)
            except Exception:
                pass
        eval_metric = _xgboost_eval_metric(
            self.early_stopping_metric, self.task
        )
        if eval_metric is not None:
            try:
                estimator.set_params(eval_metric=eval_metric)
            except Exception:
                pass
        fit_kwargs: dict[str, Any] = {"eval_set": [(X_val, y_val)], "verbose": False}
        try:
            estimator.fit(X_fit, y_fit, **fit_kwargs)
        except TypeError:
            fit_kwargs.pop("verbose", None)
            try:
                estimator.fit(
                    X_fit,
                    y_fit,
                    eval_set=[(X_val, y_val)],
                    early_stopping_rounds=self.early_stopping_rounds,
                )
            except TypeError:
                estimator.fit(X_fit, y_fit)

    def _finalize_early_stopping(self, estimator: Any) -> None:
        super()._finalize_early_stopping(estimator)
        info = dict(self.early_stopping_info_)
        best_iteration = getattr(estimator, "best_iteration", None)
        if best_iteration is not None:
            try:
                best_iteration = int(best_iteration)
                info["best_iteration"] = best_iteration
                info["n_iterations_run"] = best_iteration + 1
                requested = info.get("max_iterations")
                if info.get("enabled") and requested:
                    info["stopped_early"] = bool(best_iteration + 1 < int(requested))
            except Exception:
                pass
        self.early_stopping_info_ = info


class LightGBMModel(SklearnModel):
    """LightGBM classifier/regressor wrapper with early stopping support."""

    backend = "lightgbm"

    def _detect_early_stopping_support(self) -> bool:
        return True

    def _fit_estimator(self, estimator: Any, X: Any, y: Any) -> None:
        if not self.early_stopping:
            try:
                estimator.fit(X, y)
            except TypeError:
                estimator.fit(X, y)
            return

        split = _split_early_stopping_validation(
            X,
            y,
            task=self.task or "classification",
            validation_fraction=self.validation_fraction,
            random_state=self.random_state,
        )
        if split is None:
            estimator.fit(X, y)
            return
        X_fit, X_val, y_fit, y_val = split
        n_classes = None
        if self.task == "classification":
            try:
                n_classes = len(np.unique(y))
            except Exception:
                n_classes = None
        eval_metric = _lightgbm_eval_metric(
            self.early_stopping_metric, self.task, n_classes=n_classes
        )
        if eval_metric is not None:
            try:
                estimator.set_params(eval_metric=eval_metric)
            except Exception:
                pass
        fit_kwargs: dict[str, Any] = {"eval_set": [(X_val, y_val)]}
        use_new_eval_api = False
        try:
            import inspect
            import lightgbm as lgb

            fit_kwargs["callbacks"] = [
                lgb.early_stopping(self.early_stopping_rounds, verbose=False)
            ]
            use_new_eval_api = (
                "eval_X" in inspect.signature(estimator.fit).parameters
                and "eval_y" in inspect.signature(estimator.fit).parameters
            )
        except Exception:
            pass
        if use_new_eval_api:
            new_kwargs = dict(fit_kwargs)
            new_kwargs.pop("eval_set", None)
            new_kwargs["eval_X"] = (X_val,)
            new_kwargs["eval_y"] = (y_val,)
            try:
                estimator.fit(X_fit, y_fit, **new_kwargs)
                return
            except TypeError:
                pass
        try:
            estimator.fit(X_fit, y_fit, **fit_kwargs)
        except TypeError:
            try:
                estimator.fit(X_fit, y_fit, eval_set=[(X_val, y_val)])
            except TypeError:
                estimator.fit(X_fit, y_fit)

    def _finalize_early_stopping(self, estimator: Any) -> None:
        super()._finalize_early_stopping(estimator)
        info = dict(self.early_stopping_info_)
        best_iteration = getattr(estimator, "best_iteration_", None)
        if best_iteration is not None:
            try:
                best_iteration = int(best_iteration)
                info["best_iteration"] = best_iteration
                info["n_iterations_run"] = best_iteration + 1
                requested = info.get("max_iterations")
                if info.get("enabled") and requested:
                    info["stopped_early"] = bool(best_iteration + 1 < int(requested))
            except Exception:
                pass
        self.early_stopping_info_ = info
