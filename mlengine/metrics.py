"""Metric registry, built-in metrics and custom evaluation metrics."""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Any, Callable, Iterable, Mapping

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
)

from .errors import ConfigurationError, EvaluationError

CLASSIFICATION_METRICS = ("accuracy", "precision", "recall", "f1", "roc_auc")
REGRESSION_METRICS = ("r2", "rmse", "mae", "mse")


@dataclass(frozen=True)
class MetricSpec:
    """Description of an evaluation metric.

    Custom callables use the signature ``func(y_true, y_pred)``. Metrics with
    ``requires_proba=True`` receive the predicted probabilities as the second
    argument instead.
    """

    name: str
    func: Callable[..., float]
    greater_is_better: bool = True
    task: str | None = None
    requires_proba: bool = False
    kwargs: dict[str, Any] = field(default_factory=dict)
    builtin: bool = False

    def __call__(self, y_true: Any, y_pred: Any = None, **kwargs: Any) -> float:
        return self.compute(y_true, y_pred, **kwargs)

    def compute(
        self,
        y_true: Any,
        y_pred: Any = None,
        *,
        proba: Any = None,
        classes: Any = None,
    ) -> float:
        if self.requires_proba:
            if proba is None:
                raise EvaluationError(
                    f"Metric {self.name!r} requires predicted probabilities."
                )
            value = self.func(y_true, np.asarray(proba), **self.kwargs)
        else:
            value = self.func(y_true, np.asarray(y_pred), **self.kwargs)
        return float(value)

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "greater_is_better": self.greater_is_better,
            "task": self.task,
            "requires_proba": self.requires_proba,
            "builtin": self.builtin,
        }


# --------------------------------------------------------------------------- #
# Built-in metric implementations
# --------------------------------------------------------------------------- #
def _accuracy(y_true: Any, y_pred: Any) -> float:
    return float(accuracy_score(y_true, y_pred))


def _precision(y_true: Any, y_pred: Any) -> float:
    return float(
        precision_score(y_true, y_pred, average="weighted", zero_division=0)
    )


def _recall(y_true: Any, y_pred: Any) -> float:
    return float(recall_score(y_true, y_pred, average="weighted", zero_division=0))


def _f1(y_true: Any, y_pred: Any) -> float:
    return float(f1_score(y_true, y_pred, average="weighted", zero_division=0))


def _roc_auc(y_true: Any, proba: Any) -> float:
    y_true = np.asarray(y_true)
    proba = np.asarray(proba, dtype=float)
    if proba.ndim == 2:
        if proba.shape[1] == 2:
            return float(roc_auc_score(y_true, proba[:, 1]))
        return float(
            roc_auc_score(
                y_true, proba, multi_class="ovr", average="weighted"
            )
        )
    return float(roc_auc_score(y_true, proba))


def _r2(y_true: Any, y_pred: Any) -> float:
    return float(r2_score(y_true, y_pred))


def _mse(y_true: Any, y_pred: Any) -> float:
    return float(mean_squared_error(y_true, y_pred))


def _rmse(y_true: Any, y_pred: Any) -> float:
    return float(np.sqrt(mean_squared_error(y_true, y_pred)))


def _mae(y_true: Any, y_pred: Any) -> float:
    return float(mean_absolute_error(y_true, y_pred))


class MetricRegistry:
    """Mutable registry mapping metric names to :class:`MetricSpec` objects."""

    def __init__(self) -> None:
        self._metrics: dict[str, MetricSpec] = {}

    def register(
        self,
        name: str | MetricSpec,
        func: Callable[..., float] | None = None,
        *,
        greater_is_better: bool = True,
        task: str | None = None,
        requires_proba: bool = False,
        kwargs: dict[str, Any] | None = None,
        replace: bool = True,
    ):
        """Register a metric.

        Can be called as ``register("name", func, ...)`` or used as a
        decorator: ``@register("name", greater_is_better=False)``.
        """
        if isinstance(name, MetricSpec):
            spec = name
            if not replace and spec.name in self._metrics:
                raise ConfigurationError(f"Metric {spec.name!r} is already registered.")
            self._metrics[spec.name.lower()] = spec
            return spec

        if callable(name) and func is None:
            # Support bare @register_metric decorator usage.
            fn = name
            inferred = getattr(fn, "__name__", "custom_metric")
            if inferred in ("<lambda>", ""):
                inferred = "custom_metric"
            return self.register(
                inferred,
                fn,
                greater_is_better=greater_is_better,
                task=task,
                requires_proba=requires_proba,
                kwargs=kwargs,
                replace=replace,
            )

        if func is None:
            def decorator(fn: Callable[..., float]) -> Callable[..., float]:
                self.register(
                    name,
                    fn,
                    greater_is_better=greater_is_better,
                    task=task,
                    requires_proba=requires_proba,
                    kwargs=kwargs,
                    replace=replace,
                )
                return fn

            return decorator

        if not isinstance(name, str) or not name.strip():
            raise ConfigurationError("Metric name must be a non-empty string.")
        if not callable(func):
            raise ConfigurationError(f"Metric {name!r} must be callable.")
        spec = MetricSpec(
            name=name.strip().lower(),
            func=func,
            greater_is_better=bool(greater_is_better),
            task=task.lower() if isinstance(task, str) else task,
            requires_proba=bool(requires_proba),
            kwargs=dict(kwargs or {}),
            builtin=False,
        )
        if not replace and spec.name in self._metrics:
            raise ConfigurationError(f"Metric {spec.name!r} is already registered.")
        self._metrics[spec.name] = spec
        return spec

    def unregister(self, name: str) -> None:
        key = str(name).strip().lower()
        if key in self._metrics and not self._metrics[key].builtin:
            del self._metrics[key]

    def get_spec(self, name: str) -> MetricSpec:
        key = str(name).strip().lower()
        if key not in self._metrics:
            raise ConfigurationError(
                f"Unknown metric {name!r}. Available metrics: {sorted(self._metrics)}."
            )
        return self._metrics[key]

    # Short alias
    get = get_spec

    def __contains__(self, name: object) -> bool:
        return str(name).strip().lower() in self._metrics

    def list(self, task: str | None = None) -> list[str]:
        names = []
        for key, spec in self._metrics.items():
            if task is not None and spec.task is not None and spec.task != task:
                continue
            names.append(key)
        return sorted(names)

    def all_specs(self) -> dict[str, MetricSpec]:
        return dict(self._metrics)


metric_registry = MetricRegistry()

# Register built-in metrics.
for _name, _func, _greater, _task, _proba in (
    ("accuracy", _accuracy, True, "classification", False),
    ("precision", _precision, True, "classification", False),
    ("recall", _recall, True, "classification", False),
    ("f1", _f1, True, "classification", False),
    ("roc_auc", _roc_auc, True, "classification", True),
    ("r2", _r2, True, "regression", False),
    ("rmse", _rmse, False, "regression", False),
    ("mae", _mae, False, "regression", False),
    ("mse", _mse, False, "regression", False),
):
    metric_registry._metrics[_name] = MetricSpec(
        name=_name,
        func=_func,
        greater_is_better=_greater,
        task=_task,
        requires_proba=_proba,
        builtin=True,
    )


def register_metric(
    name: str | MetricSpec,
    func: Callable[..., float] | None = None,
    *,
    greater_is_better: bool = True,
    task: str | None = None,
    requires_proba: bool = False,
    kwargs: dict[str, Any] | None = None,
    replace: bool = True,
):
    """Register a metric in the global metric registry."""
    return metric_registry.register(
        name,
        func,
        greater_is_better=greater_is_better,
        task=task,
        requires_proba=requires_proba,
        kwargs=kwargs,
        replace=replace,
    )


def unregister_metric(name: str) -> None:
    metric_registry.unregister(name)


def get_metric_spec(
    name: str | MetricSpec | Callable[..., float],
    custom_metrics: Mapping[str, MetricSpec] | None = None,
) -> MetricSpec:
    """Resolve a metric name, callable or spec into a :class:`MetricSpec`."""
    if isinstance(name, MetricSpec):
        return name
    if callable(name):
        return _spec_from_callable(name)
    if not isinstance(name, str) or not name.strip():
        raise ConfigurationError("metric must be a non-empty string or callable.")
    key = name.strip().lower()
    normalized_custom = (
        custom_metrics
        if custom_metrics is not None
        and all(isinstance(v, MetricSpec) for v in custom_metrics.values())
        else normalize_custom_metrics(custom_metrics)
        if custom_metrics is not None
        else {}
    )
    if key in normalized_custom:
        return normalized_custom[key]
    return metric_registry.get_spec(key)


# More explicit alias
get_metric = get_metric_spec


def list_metrics(task: str | None = None, *, custom_metrics: Any = None) -> list[str]:
    names = set(metric_registry.list(task=task))
    if custom_metrics:
        normalized = normalize_custom_metrics(custom_metrics, task=task)
        names.update(normalized)
    return sorted(names)


def _spec_from_callable(func: Callable[..., float], name: str | None = None) -> MetricSpec:
    if hasattr(func, "__name__"):
        inferred = getattr(func, "__name__")
    else:
        inferred = type(func).__name__
    if inferred in ("<lambda>", ""):
        inferred = "custom_metric"
    task = getattr(func, "task", None)
    if isinstance(task, str):
        task = task.lower()
    return MetricSpec(
        name=(name or inferred).lower(),
        func=func,
        greater_is_better=bool(getattr(func, "greater_is_better", True)),
        task=task,
        requires_proba=bool(getattr(func, "requires_proba", False)),
        kwargs=dict(getattr(func, "metric_kwargs", {}) or {}),
        builtin=False,
    )


def _normalize_metric_value(
    name: str, value: Any, task: str | None = None
) -> MetricSpec:
    if isinstance(value, MetricSpec):
        return replace(
            value,
            name=name.lower(),
            task=value.task or task,
        )
    if callable(value):
        spec = _spec_from_callable(value, name)
        return replace(spec, task=spec.task or task)
    if isinstance(value, (tuple, list)):
        if len(value) == 0 or not callable(value[0]):
            raise ConfigurationError(
                f"Custom metric {name!r} tuple must start with a callable."
            )
        func = value[0]
        greater = bool(value[1]) if len(value) > 1 else True
        requires_proba = bool(value[2]) if len(value) > 2 else False
        return MetricSpec(
            name=name.lower(),
            func=func,
            greater_is_better=greater,
            task=task,
            requires_proba=requires_proba,
            builtin=False,
        )
    if isinstance(value, Mapping):
        func = value.get("func") or value.get("callable") or value.get("function")
        if not callable(func):
            raise ConfigurationError(
                f"Custom metric {name!r} mapping must contain a callable 'func'."
            )
        return MetricSpec(
            name=name.lower(),
            func=func,
            greater_is_better=bool(value.get("greater_is_better", True)),
            task=(value.get("task") or task),
            requires_proba=bool(value.get("requires_proba", False)),
            kwargs=dict(value.get("kwargs", {}) or {}),
            builtin=False,
        )
    if isinstance(value, str):
        key = value.strip().lower()
        if key in metric_registry:
            spec = metric_registry.get_spec(key)
            if task is not None and spec.task is not None and spec.task != task:
                raise ConfigurationError(
                    f"Metric {key!r} is for task {spec.task!r}, not {task!r}."
                )
            return replace(spec, name=name.lower())
        raise ConfigurationError(f"Unknown metric {value!r} referenced in custom_metrics.")
    raise ConfigurationError(
        f"Invalid custom metric for {name!r}: expected callable, tuple, dict or name."
    )


def normalize_custom_metrics(
    custom_metrics: Any, task: str | None = None
) -> dict[str, MetricSpec]:
    """Normalize diverse custom metric declarations into name -> MetricSpec."""
    if custom_metrics is None:
        return {}
    if isinstance(custom_metrics, MetricSpec):
        return {custom_metrics.name: custom_metrics}
    if isinstance(custom_metrics, Mapping):
        if all(isinstance(v, MetricSpec) for v in custom_metrics.values()):
            return {
                str(k).strip().lower(): replace(v, name=str(k).strip().lower())
                for k, v in custom_metrics.items()
            }
        result: dict[str, MetricSpec] = {}
        for key, value in custom_metrics.items():
            result[str(key).strip().lower()] = _normalize_metric_value(
                str(key), value, task=task
            )
        return result
    if isinstance(custom_metrics, str):
        items: Iterable[Any] = [custom_metrics]
    elif callable(custom_metrics):
        items = [custom_metrics]
    elif isinstance(custom_metrics, Iterable):
        items = list(custom_metrics)
    else:
        raise ConfigurationError(
            "custom_metrics must be a mapping, callable, or iterable of callables/names."
        )

    result = {}
    for item in items:
        if isinstance(item, str):
            spec = metric_registry.get_spec(item)
            result[spec.name] = spec
        elif isinstance(item, MetricSpec):
            result[item.name] = item
        elif callable(item):
            spec = _spec_from_callable(item)
            if task is not None and spec.task is not None and spec.task != task:
                raise ConfigurationError(
                    f"Custom metric {spec.name!r} is for task {spec.task!r}, not {task!r}."
                )
            result[spec.name] = spec
        elif isinstance(item, (tuple, list)) and len(item) >= 2 and isinstance(item[0], str):
            result[item[0].lower()] = _normalize_metric_value(item[0], item[1:], task=task)
        else:
            raise ConfigurationError(
                "Each custom metric must be a callable, metric name, MetricSpec or mapping."
            )
    return result


def resolve_metric(
    metric: str | Callable[..., float] | MetricSpec | None,
    *,
    custom_metrics: Any = None,
    task: str | None = None,
    default: str | None = None,
) -> MetricSpec:
    """Resolve a configured metric (name/callable/spec) into a MetricSpec."""
    if metric is None:
        if default is None:
            raise ConfigurationError("No metric configured.")
        metric = default
    custom = normalize_custom_metrics(custom_metrics, task=task)
    if isinstance(metric, MetricSpec):
        spec = metric
    elif callable(metric):
        spec = _spec_from_callable(metric)
    elif isinstance(metric, str):
        key = metric.strip().lower()
        if key in custom:
            spec = custom[key]
        else:
            spec = metric_registry.get_spec(key)
    else:
        raise ConfigurationError(
            f"Invalid metric {metric!r}; expected a string or callable."
        )
    if task is not None and spec.task is not None and spec.task != task:
        raise ConfigurationError(
            f"Metric {spec.name!r} is not valid for task {task!r} "
            f"(expected task {spec.task!r})."
        )
    return spec


def compute_metric(
    metric: str | Callable[..., float] | MetricSpec,
    y_true: Any,
    y_pred: Any = None,
    *,
    proba: Any = None,
    classes: Any = None,
    custom_metrics: Any = None,
    task: str | None = None,
) -> float:
    """Compute one metric value, raising EvaluationError on failure."""
    spec = resolve_metric(metric, custom_metrics=custom_metrics, task=task)
    try:
        value = spec.compute(y_true, y_pred, proba=proba, classes=classes)
    except EvaluationError:
        raise
    except Exception as exc:
        raise EvaluationError(
            f"Custom metric {spec.name!r} failed: {exc}", cause=exc
        ) from exc
    return float(value)


def metric_greater_is_better(
    metric: str | Callable[..., float] | MetricSpec,
    *,
    custom_metrics: Any = None,
    task: str | None = None,
) -> bool:
    return resolve_metric(metric, custom_metrics=custom_metrics, task=task).greater_is_better


def make_sklearn_scorer(
    metric: str | Callable[..., float] | MetricSpec,
    *,
    custom_metrics: Any = None,
    task: str | None = None,
):
    """Return a scikit-learn compatible scorer callable for a metric.

    The scorer follows scikit-learn conventions (higher is always better).
    """
    from sklearn.metrics import make_scorer

    spec = resolve_metric(metric, custom_metrics=custom_metrics, task=task)
    sign = 1.0 if spec.greater_is_better else -1.0

    if spec.requires_proba:
        def _score(estimator, X, y_true):
            proba = estimator.predict_proba(X)
            return sign * spec.compute(y_true, proba=proba)
    else:
        def _score(estimator, X, y_true):
            y_pred = estimator.predict(X)
            return sign * spec.compute(y_true, y_pred)

    _score.__name__ = f"scorer_{spec.name}"
    return _score


# Backwards friendly exports
HIGHER_IS_BETTER = {
    name: spec.greater_is_better
    for name, spec in metric_registry.all_specs().items()
}
