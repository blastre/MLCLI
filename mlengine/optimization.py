"""Hyperparameter optimization built on cross-validation and the model registry."""

from __future__ import annotations

import itertools
import random
from typing import Any, Mapping

import numpy as np

from .errors import TrainingError
from .metrics import MetricSpec, resolve_metric
from .result import OptimizationResult, TrialResult
from .validation import cross_validate_model

VALID_SEARCH_STRATEGIES = ("none", "grid", "random")
_STRATEGY_ALIASES = {
    "none": "none",
    "off": "none",
    "disabled": "none",
    "grid": "grid",
    "grid_search": "grid",
    "gridsearch": "grid",
    "exhaustive": "grid",
    "random": "random",
    "random_search": "random",
    "randomized": "random",
    "randomized_search": "random",
    "randomsearch": "random",
}


def normalize_strategy(strategy: str | None) -> str:
    if strategy is None:
        return "none"
    key = str(strategy).strip().lower().replace("-", "_").replace(" ", "_")
    if key not in _STRATEGY_ALIASES:
        raise TrainingError(
            f"Unknown optimization strategy {strategy!r}. "
            f"Expected one of {VALID_SEARCH_STRATEGIES}."
        )
    return _STRATEGY_ALIASES[key]


def _normalize_grid(grid: Mapping[str, Any] | None) -> dict[str, list[Any]]:
    if grid is None:
        return {}
    if not isinstance(grid, Mapping):
        raise TrainingError("Hyperparameter grid must be a mapping of parameter -> values.")
    normalized: dict[str, list[Any]] = {}
    for key, values in grid.items():
        if isinstance(values, (str, bytes)):
            normalized[str(key)] = [values]
        elif isinstance(values, np.ndarray):
            normalized[str(key)] = list(values.tolist())
        elif isinstance(values, (list, tuple, range, set)):
            normalized[str(key)] = list(values)
        else:
            normalized[str(key)] = [values]
        if not normalized[str(key)]:
            raise TrainingError(f"Hyperparameter grid for {key!r} cannot be empty.")
    return normalized


def expand_param_grid(
    grid: Mapping[str, Any] | None,
    *,
    strategy: str = "grid",
    n_iter: int = 10,
    random_state: int | None = 42,
) -> list[dict[str, Any]]:
    """Expand a parameter grid into concrete parameter dictionaries."""
    strategy = normalize_strategy(strategy)
    normalized = _normalize_grid(grid)
    if strategy == "none" or not normalized:
        return [{}]
    keys = list(normalized)
    value_lists = [normalized[k] for k in keys]
    total = 1
    for values in value_lists:
        total *= len(values)

    if strategy == "grid":
        return [
            dict(zip(keys, combo))
            for combo in itertools.product(*value_lists)
        ]

    # Random search: deterministic sampling without replacement when feasible.
    iterations = max(1, int(n_iter))
    rng = random.Random(int(random_state) if random_state is not None else 42)
    if total <= 100_000:
        all_combos = [
            dict(zip(keys, combo))
            for combo in itertools.product(*value_lists)
        ]
        if len(all_combos) <= iterations:
            return all_combos
        return rng.sample(all_combos, iterations)

    # Huge search space: sample directly.
    sampled: list[dict[str, Any]] = []
    seen: set[tuple[Any, ...]] = set()
    attempts = 0
    while len(sampled) < iterations and attempts < iterations * 20:
        attempts += 1
        combo = {key: rng.choice(normalized[key]) for key in keys}
        signature = tuple(repr(combo[key]) for key in keys)
        if signature in seen:
            continue
        seen.add(signature)
        sampled.append(combo)
    if not sampled:
        sampled = [{key: rng.choice(normalized[key]) for key in keys}]
    return sampled


def _is_better(score: float, best: float | None, greater_is_better: bool) -> bool:
    if best is None:
        return True
    return score > best if greater_is_better else score < best


class HyperparameterOptimizer:
    """Grid / random hyperparameter search using cross-validation."""

    def __init__(
        self,
        strategy: str = "grid",
        n_iter: int = 10,
        random_state: int = 42,
        cv_folds: int = 5,
        task: str | None = None,
        metric: str | Any | MetricSpec | None = None,
        custom_metrics: Any = None,
        shuffle: bool = True,
    ) -> None:
        self.strategy = normalize_strategy(strategy)
        self.n_iter = int(n_iter)
        if self.n_iter < 1:
            raise TrainingError("n_iter must be a positive integer.")
        self.random_state = random_state
        self.cv_folds = cv_folds
        self.task = task
        self.metric = metric
        self.custom_metrics = custom_metrics
        self.shuffle = shuffle

    def optimize(
        self,
        model: Any,
        X: Any,
        y: Any,
        param_grid: Mapping[str, Any] | None,
        *,
        model_name: str | None = None,
    ) -> OptimizationResult:
        task = self.task or getattr(model, "task", None) or "classification"
        metric = self.metric
        if metric is None:
            metric = "r2" if task == "regression" else "f1"
        spec = (
            metric
            if isinstance(metric, MetricSpec)
            else resolve_metric(metric, custom_metrics=self.custom_metrics, task=task)
        )
        normalized_grid = _normalize_grid(param_grid)
        combos = expand_param_grid(
            normalized_grid,
            strategy=self.strategy,
            n_iter=self.n_iter,
            random_state=self.random_state,
        )

        trials: list[TrialResult] = []
        best_params: dict[str, Any] = {}
        best_score: float | None = None
        failed = 0
        for combo in combos:
            try:
                if hasattr(model, "clone") and callable(getattr(model, "clone")):
                    trial_model = model.clone()
                else:
                    from sklearn.base import clone as sklearn_clone

                    trial_model = sklearn_clone(model)
            except Exception as exc:
                failed += 1
                trials.append(
                    TrialResult(
                        params=dict(combo),
                        score=None,
                        mean_score=None,
                        std_score=None,
                        fold_scores=[],
                        error=f"{type(exc).__name__}: {exc}",
                    )
                )
                continue
            try:
                if combo:
                    trial_model.set_params(**combo)
                cv_result = cross_validate_model(
                    trial_model,
                    X,
                    y,
                    task=task,
                    spec=spec,
                    cv_folds=self.cv_folds,
                    random_state=self.random_state,
                    custom_metrics=self.custom_metrics,
                    shuffle=self.shuffle,
                )
                score = float(cv_result.mean_score)
                trials.append(
                    TrialResult(
                        params=dict(combo),
                        score=score,
                        mean_score=score,
                        std_score=float(cv_result.std_score),
                        fold_scores=[float(s) for s in cv_result.scores],
                        error=None,
                    )
                )
                if _is_better(score, best_score, spec.greater_is_better):
                    best_score = score
                    best_params = dict(combo)
            except Exception as exc:
                failed += 1
                trials.append(
                    TrialResult(
                        params=dict(combo),
                        score=None,
                        mean_score=None,
                        std_score=None,
                        fold_scores=[],
                        error=f"{type(exc).__name__}: {exc}",
                    )
                )
        successful = len(trials) - failed
        if successful == 0:
            errors = "; ".join(
                f"{t['params']}: {t['error']}" for t in trials if t["error"]
            )
            raise TrainingError(
                f"All {len(combos)} hyperparameter trials failed for model "
                f"{model_name or getattr(model, 'name', '?')!r}. {errors}"
            )
        return OptimizationResult(
            model_name=model_name or getattr(model, "name", None),
            strategy=self.strategy,
            metric=spec.name,
            greater_is_better=bool(spec.greater_is_better),
            best_params=best_params,
            best_score=best_score,
            trials=trials,
            n_trials=len(combos),
            successful_trials=successful,
            failed_trials=failed,
            search_space=normalized_grid,
        )

    optimize_model = optimize


def optimize_hyperparameters(
    model: Any,
    X: Any,
    y: Any,
    param_grid: Mapping[str, Any] | None,
    *,
    strategy: str = "grid",
    n_iter: int = 10,
    random_state: int = 42,
    cv_folds: int = 5,
    task: str | None = None,
    metric: str | Any | MetricSpec | None = None,
    custom_metrics: Any = None,
    shuffle: bool = True,
) -> OptimizationResult:
    optimizer = HyperparameterOptimizer(
        strategy=strategy,
        n_iter=n_iter,
        random_state=random_state,
        cv_folds=cv_folds,
        task=task,
        metric=metric,
        custom_metrics=custom_metrics,
        shuffle=shuffle,
    )
    return optimizer.optimize(model, X, y, param_grid)


def grid_search(
    model: Any,
    X: Any,
    y: Any,
    param_grid: Mapping[str, Any] | None,
    **kwargs: Any,
) -> OptimizationResult:
    kwargs["strategy"] = "grid"
    return optimize_hyperparameters(model, X, y, param_grid, **kwargs)


def random_search(
    model: Any,
    X: Any,
    y: Any,
    param_grid: Mapping[str, Any] | None,
    **kwargs: Any,
) -> OptimizationResult:
    kwargs["strategy"] = "random"
    return optimize_hyperparameters(model, X, y, param_grid, **kwargs)
