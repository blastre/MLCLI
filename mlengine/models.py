"""Model registry, built-in catalog and selection helpers."""

from __future__ import annotations

import importlib
import importlib.util
from dataclasses import dataclass, field
from typing import Any, Callable

from .errors import TrainingError
from .model_interface import (
    BaseModel,
    LightGBMModel,
    SklearnModel,
    XGBoostModel,
)
from .pytorch_model import PyTorchModel, is_torch_available


def _normalize_model_key(name: str) -> str:
    return str(name).strip().lower().replace("-", "_").replace(" ", "_")


@dataclass
class ModelInfo:
    name: str
    factory: Callable[..., BaseModel]
    tasks: tuple[str, ...] = ("classification", "regression")
    categories: dict[str, str] = field(default_factory=dict)
    backend: str = "sklearn"
    aliases: tuple[str, ...] = ()
    requires: str | None = None
    description: str = ""

    def supports_task(self, task: str) -> bool:
        return task in self.tasks

    def category_for(self, task: str | None = None) -> str:
        if task and task in self.categories:
            return self.categories[task]
        if self.categories:
            return next(iter(self.categories.values()))
        return "classification"

    def is_available(self) -> bool:
        if self.requires is None:
            return True
        return importlib.util.find_spec(self.requires) is not None

    def create(self, task: str | None = None, **params: Any) -> BaseModel:
        selected_task = task or (self.tasks[0] if self.tasks else "classification")
        if selected_task not in self.tasks:
            raise TrainingError(
                f"Model {self.name!r} is not available for task {selected_task!r}. "
                f"Supported tasks: {list(self.tasks)}."
            )
        random_state = params.pop("random_state", None)
        if random_state is None:
            random_state = 42
        # Accept nested model_params/hyperparameters convenience mappings.
        for nested_key in ("model_params", "hyperparameters"):
            nested = params.pop(nested_key, None)
            if isinstance(nested, dict):
                params.update(nested)
        # Prevent duplicate keyword arguments for factory helper call.
        params.pop("task", None)
        try:
            model = self.factory(
                task=selected_task,
                random_state=random_state,
                **params,
            )
        except TrainingError:
            raise
        except TypeError as exc:
            raise TrainingError(
                f"Invalid parameters for model {self.name!r}: {exc}", cause=exc
            ) from exc
        if not isinstance(model, BaseModel):
            if hasattr(model, "fit") and hasattr(model, "predict"):
                model = SklearnModel(
                    model,
                    name=self.name,
                    task=selected_task,
                    category=self.category_for(selected_task),
                )
            else:
                raise TrainingError(
                    f"Factory for model {self.name!r} did not return a BaseModel "
                    "or scikit-learn compatible estimator."
                )
        return model


class ModelRegistry:
    """Registry mapping model names (and aliases) to factories and metadata."""

    def __init__(self) -> None:
        self._models: dict[str, ModelInfo] = {}
        self._aliases: dict[str, str] = {}

    def register(
        self,
        name: str | ModelInfo,
        factory: Callable[..., BaseModel] | type | None = None,
        *,
        tasks: tuple[str, ...] = ("classification", "regression"),
        category: str | dict[str, str] | None = None,
        backend: str = "custom",
        aliases: tuple[str, ...] = (),
        requires: str | None = None,
        description: str = "",
        replace: bool = True,
    ) -> ModelInfo:
        if isinstance(name, ModelInfo):
            info = name
            key = _normalize_model_key(info.name)
        else:
            key = _normalize_model_key(name)
            if factory is None:
                raise TrainingError(f"Model {name!r} requires a factory or class.")
            if isinstance(factory, type) and issubclass(factory, BaseModel):
                model_cls = factory

                def factory(task, random_state=42, early_stopping=False,
                            early_stopping_rounds=10, validation_fraction=0.1,
                            **params):
                    kwargs: dict[str, Any] = dict(params)
                    try:
                        model = model_cls(
                            task=task,
                            random_state=random_state,
                            early_stopping=early_stopping,
                            early_stopping_rounds=early_stopping_rounds,
                            validation_fraction=validation_fraction,
                            **kwargs,
                        )
                    except TypeError:
                        model = model_cls(**kwargs)
                        if getattr(model, "task", None) is None:
                            model.task = task
                    return model

            if isinstance(category, dict):
                categories = {str(k): str(v) for k, v in category.items()}
            else:
                default_category = category or (
                    "classification" if "classification" in tasks else "regression"
                )
                categories = {t: (
                    default_category if default_category in ("advanced", "deep_learning")
                    else t
                ) for t in tasks}
            info = ModelInfo(
                name=key,
                factory=factory,
                tasks=tuple(tasks),
                categories=categories,
                backend=backend,
                aliases=tuple(aliases),
                requires=requires,
                description=description,
            )
        if not replace and key in self._models:
            raise TrainingError(f"Model {key!r} is already registered.")
        self._models[key] = info
        for alias in info.aliases:
            self._aliases[_normalize_model_key(alias)] = key
        return info

    # Alias used by some callers
    register_model = register

    def unregister(self, name: str) -> None:
        key = self.resolve_name(name)
        info = self._models.pop(key, None)
        if info is None:
            return
        for alias in list(self._aliases):
            if self._aliases[alias] == key:
                del self._aliases[alias]

    def resolve_name(self, name: str) -> str:
        key = _normalize_model_key(name)
        if key in self._models:
            return key
        if key in self._aliases:
            return self._aliases[key]
        raise TrainingError(
            f"Unknown model {name!r}. Available models: {self.list()}"
        )

    def get_info(self, name: str) -> ModelInfo:
        key = self.resolve_name(name)
        return self._models[key]

    def create(self, name: str, task: str | None = None, **params: Any) -> BaseModel:
        info = self.get_info(name)
        if task is not None and not info.supports_task(task):
            raise TrainingError(
                f"Model {name!r} is not available for task {task!r}. "
                f"Supported tasks: {list(info.tasks)}."
            )
        return info.create(task=task, **params)

    # Common method names
    get = create
    get_model = create

    def is_available(self, name: str) -> bool:
        try:
            return self.get_info(name).is_available()
        except TrainingError:
            return False

    def list(
        self,
        task: str | None = None,
        category: str | None = None,
        *,
        include_unavailable: bool = True,
    ) -> list[str]:
        names: list[str] = []
        for key in sorted(self._models):
            info = self._models[key]
            if task is not None and task not in info.tasks:
                continue
            if category is not None:
                if task is not None:
                    if info.category_for(task) != category:
                        continue
                else:
                    if category not in info.categories.values():
                        continue
            if not include_unavailable and not info.is_available():
                continue
            names.append(key)
        return names

    def available(self, task: str | None = None, category: str | None = None) -> list[str]:
        return self.list(task=task, category=category, include_unavailable=False)

    def catalog(self, task: str | None = None) -> list[dict[str, Any]]:
        items = []
        for key in self.list(task=task):
            info = self._models[key]
            items.append(
                {
                    "name": info.name,
                    "tasks": list(info.tasks),
                    "category": info.category_for(task),
                    "categories": dict(info.categories),
                    "backend": info.backend,
                    "aliases": list(info.aliases),
                    "requires": info.requires,
                    "available": info.is_available(),
                    "description": info.description,
                }
            )
        return items


model_registry = ModelRegistry()
MODEL_REGISTRY = model_registry


# --------------------------------------------------------------------------- #
# Built-in factories
# --------------------------------------------------------------------------- #
def _wrapper_kwargs(early_stopping: bool, early_stopping_rounds: int, validation_fraction: float):
    return {
        "early_stopping": early_stopping,
        "early_stopping_rounds": early_stopping_rounds,
        "validation_fraction": validation_fraction,
    }


def _make_logistic(
    task: str,
    random_state: int = 42,
    early_stopping: bool = False,
    early_stopping_rounds: int = 10,
    validation_fraction: float = 0.1,
    **params: Any,
) -> BaseModel:
    from sklearn.linear_model import LogisticRegression

    estimator = LogisticRegression(max_iter=2000, random_state=random_state)
    return SklearnModel(
        estimator,
        name="logistic_regression",
        task=task,
        category="classification",
        **_wrapper_kwargs(early_stopping, early_stopping_rounds, validation_fraction),
        **params,
    )


def _make_svm(
    task: str,
    random_state: int = 42,
    early_stopping: bool = False,
    early_stopping_rounds: int = 10,
    validation_fraction: float = 0.1,
    **params: Any,
) -> BaseModel:
    from sklearn.svm import SVC

    estimator = SVC(probability=True, random_state=random_state)
    return SklearnModel(
        estimator,
        name="svm",
        task=task,
        category="classification",
        **_wrapper_kwargs(early_stopping, early_stopping_rounds, validation_fraction),
        **params,
    )


def _make_random_forest(
    task: str,
    random_state: int = 42,
    early_stopping: bool = False,
    early_stopping_rounds: int = 10,
    validation_fraction: float = 0.1,
    **params: Any,
) -> BaseModel:
    from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor

    if task == "classification":
        estimator = RandomForestClassifier(
            n_estimators=100, random_state=random_state, n_jobs=1
        )
    else:
        estimator = RandomForestRegressor(
            n_estimators=100, random_state=random_state, n_jobs=1
        )
    return SklearnModel(
        estimator,
        name="random_forest",
        task=task,
        category=task,
        **_wrapper_kwargs(early_stopping, early_stopping_rounds, validation_fraction),
        **params,
    )


def _make_extra_trees(
    task: str,
    random_state: int = 42,
    early_stopping: bool = False,
    early_stopping_rounds: int = 10,
    validation_fraction: float = 0.1,
    **params: Any,
) -> BaseModel:
    from sklearn.ensemble import ExtraTreesClassifier, ExtraTreesRegressor

    if task == "classification":
        estimator = ExtraTreesClassifier(
            n_estimators=100, random_state=random_state, n_jobs=1
        )
    else:
        estimator = ExtraTreesRegressor(
            n_estimators=100, random_state=random_state, n_jobs=1
        )
    return SklearnModel(
        estimator,
        name="extra_trees",
        task=task,
        category=task,
        **_wrapper_kwargs(early_stopping, early_stopping_rounds, validation_fraction),
        **params,
    )


def _make_linear_regression(
    task: str,
    random_state: int = 42,
    early_stopping: bool = False,
    early_stopping_rounds: int = 10,
    validation_fraction: float = 0.1,
    **params: Any,
) -> BaseModel:
    from sklearn.linear_model import LinearRegression

    estimator = LinearRegression()
    return SklearnModel(
        estimator,
        name="linear_regression",
        task=task,
        category="regression",
        **_wrapper_kwargs(early_stopping, early_stopping_rounds, validation_fraction),
        **params,
    )


def _make_ridge(
    task: str,
    random_state: int = 42,
    early_stopping: bool = False,
    early_stopping_rounds: int = 10,
    validation_fraction: float = 0.1,
    **params: Any,
) -> BaseModel:
    from sklearn.linear_model import Ridge

    estimator = Ridge(random_state=random_state)
    return SklearnModel(
        estimator,
        name="ridge",
        task=task,
        category="regression",
        **_wrapper_kwargs(early_stopping, early_stopping_rounds, validation_fraction),
        **params,
    )


def _make_gradient_boosting(
    task: str,
    random_state: int = 42,
    early_stopping: bool = False,
    early_stopping_rounds: int = 10,
    validation_fraction: float = 0.1,
    **params: Any,
) -> BaseModel:
    from sklearn.ensemble import (
        GradientBoostingClassifier,
        GradientBoostingRegressor,
    )

    if task == "classification":
        estimator = GradientBoostingClassifier(random_state=random_state)
    else:
        estimator = GradientBoostingRegressor(random_state=random_state)
    return SklearnModel(
        estimator,
        name="gradient_boosting",
        task=task,
        category=task,
        **_wrapper_kwargs(early_stopping, early_stopping_rounds, validation_fraction),
        **params,
    )


def _make_hist_gradient_boosting(
    task: str,
    random_state: int = 42,
    early_stopping: bool = False,
    early_stopping_rounds: int = 10,
    validation_fraction: float = 0.1,
    **params: Any,
) -> BaseModel:
    from sklearn.ensemble import (
        HistGradientBoostingClassifier,
        HistGradientBoostingRegressor,
    )

    if task == "classification":
        estimator = HistGradientBoostingClassifier(random_state=random_state)
    else:
        estimator = HistGradientBoostingRegressor(random_state=random_state)
    return SklearnModel(
        estimator,
        name="hist_gradient_boosting",
        task=task,
        category=task,
        **_wrapper_kwargs(early_stopping, early_stopping_rounds, validation_fraction),
        **params,
    )


def _import_xgboost():
    try:
        return importlib.import_module("xgboost")
    except ImportError as exc:
        raise TrainingError(
            "XGBoost is required for the 'xgboost' model but is not installed. "
            "Install it with `pip install xgboost`."
        ) from exc


def _make_xgboost(
    task: str,
    random_state: int = 42,
    early_stopping: bool = False,
    early_stopping_rounds: int = 10,
    validation_fraction: float = 0.1,
    **params: Any,
) -> BaseModel:
    xgboost = _import_xgboost()
    if task == "classification":
        estimator_cls = xgboost.XGBClassifier
    else:
        estimator_cls = xgboost.XGBRegressor
    estimator = estimator_cls(
        random_state=random_state,
        n_jobs=1,
        verbosity=0,
    )
    return XGBoostModel(
        estimator,
        name="xgboost",
        task=task,
        category="advanced",
        **_wrapper_kwargs(early_stopping, early_stopping_rounds, validation_fraction),
        **params,
    )


def _import_lightgbm():
    try:
        return importlib.import_module("lightgbm")
    except ImportError as exc:
        raise TrainingError(
            "LightGBM is required for the 'lightgbm' model but is not installed. "
            "Install it with `pip install lightgbm`."
        ) from exc


def _make_lightgbm(
    task: str,
    random_state: int = 42,
    early_stopping: bool = False,
    early_stopping_rounds: int = 10,
    validation_fraction: float = 0.1,
    **params: Any,
) -> BaseModel:
    lightgbm = _import_lightgbm()
    if task == "classification":
        estimator_cls = lightgbm.LGBMClassifier
    else:
        estimator_cls = lightgbm.LGBMRegressor
    estimator = estimator_cls(
        random_state=random_state,
        n_jobs=1,
        verbosity=-1,
    )
    return LightGBMModel(
        estimator,
        name="lightgbm",
        task=task,
        category="advanced",
        **_wrapper_kwargs(early_stopping, early_stopping_rounds, validation_fraction),
        **params,
    )


def _make_pytorch(
    task: str,
    random_state: int = 42,
    early_stopping: bool = False,
    early_stopping_rounds: int = 10,
    validation_fraction: float = 0.15,
    **params: Any,
) -> BaseModel:
    return PyTorchModel(
        name="pytorch_mlp",
        task=task,
        category="deep_learning",
        early_stopping=early_stopping,
        early_stopping_rounds=early_stopping_rounds,
        validation_fraction=validation_fraction,
        random_state=random_state,
        **params,
    )


# --------------------------------------------------------------------------- #
# Register built-in models
# --------------------------------------------------------------------------- #
def _register_builtin_models() -> None:
    both = ("classification", "regression")
    model_registry.register(
        "logistic_regression",
        _make_logistic,
        tasks=("classification",),
        category={"classification": "classification"},
        backend="sklearn",
        aliases=(
            "logreg",
            "logistic",
            "logisticregression",
            "logistic_regression_classifier",
        ),
        description="Regularized logistic regression classifier",
    )
    model_registry.register(
        "random_forest",
        _make_random_forest,
        tasks=both,
        category={"classification": "classification", "regression": "regression"},
        backend="sklearn",
        aliases=(
            "rf",
            "randomforest",
            "random_forest_classifier",
            "random_forest_regressor",
            "randomforestclassifier",
            "randomforestregressor",
        ),
        description="Random forest classifier/regressor",
    )
    model_registry.register(
        "svm",
        _make_svm,
        tasks=("classification",),
        category={"classification": "classification"},
        backend="sklearn",
        aliases=(
            "svc",
            "support_vector_machine",
            "support_vector_classifier",
            "supportvectormachine",
        ),
        description="Support vector machine classifier (RBF kernel)",
    )
    model_registry.register(
        "extra_trees",
        _make_extra_trees,
        tasks=both,
        category={"classification": "classification", "regression": "regression"},
        backend="sklearn",
        aliases=("et", "extremely_randomized_trees"),
        description="Extremely randomized trees ensemble",
    )
    model_registry.register(
        "linear_regression",
        _make_linear_regression,
        tasks=("regression",),
        category={"regression": "regression"},
        backend="sklearn",
        aliases=("ols", "linear", "linearregression"),
        description="Ordinary least squares linear regression",
    )
    model_registry.register(
        "ridge",
        _make_ridge,
        tasks=("regression",),
        category={"regression": "regression"},
        backend="sklearn",
        aliases=("ridge_regression",),
        description="L2-regularized linear regression",
    )
    model_registry.register(
        "gradient_boosting",
        _make_gradient_boosting,
        tasks=both,
        category={"classification": "classification", "regression": "regression"},
        backend="sklearn",
        aliases=(
            "gb",
            "gbm",
            "gbr",
            "gbc",
            "gradientboost",
            "gradient_boosting_classifier",
            "gradient_boosting_regressor",
        ),
        description="Gradient boosted decision trees (scikit-learn)",
    )
    model_registry.register(
        "hist_gradient_boosting",
        _make_hist_gradient_boosting,
        tasks=both,
        category={"classification": "classification", "regression": "regression"},
        backend="sklearn",
        aliases=("hist_gb", "hgb"),
        description="Histogram-based gradient boosting (scikit-learn)",
    )
    model_registry.register(
        "xgboost",
        _make_xgboost,
        tasks=both,
        category={"classification": "advanced", "regression": "advanced"},
        backend="xgboost",
        requires="xgboost",
        aliases=(
            "xgb",
            "xgboost_classifier",
            "xgboost_regressor",
            "xgb_classifier",
            "xgb_regressor",
        ),
        description="Extreme Gradient Boosting (XGBoost)",
    )
    model_registry.register(
        "lightgbm",
        _make_lightgbm,
        tasks=both,
        category={"classification": "advanced", "regression": "advanced"},
        backend="lightgbm",
        requires="lightgbm",
        aliases=(
            "lgbm",
            "lgb",
            "light_gbm",
            "lightgbm_classifier",
            "lightgbm_regressor",
        ),
        description="Light Gradient Boosting Machine (LightGBM)",
    )
    model_registry.register(
        "pytorch_mlp",
        _make_pytorch,
        tasks=both,
        category={"classification": "deep_learning", "regression": "deep_learning"},
        backend="pytorch",
        requires="torch",
        aliases=(
            "pytorch",
            "torch",
            "pytorch_model",
            "pytorch_nn",
            "torch_mlp",
            "mlp",
            "neural_network",
            "deep_learning",
        ),
        description="PyTorch multi-layer perceptron (deep learning)",
    )


_register_builtin_models()


# --------------------------------------------------------------------------- #
# Public helper functions
# --------------------------------------------------------------------------- #
def register_model(
    name: str | ModelInfo,
    factory: Callable[..., BaseModel] | type | None = None,
    **kwargs: Any,
) -> ModelInfo:
    return model_registry.register(name, factory, **kwargs)


def unregister_model(name: str) -> None:
    model_registry.unregister(name)


def get_model_info(name: str) -> ModelInfo:
    return model_registry.get_info(name)


def get_model(name: str, task: str | None = None, **params: Any) -> BaseModel:
    return model_registry.create(name, task=task, **params)


def create_model(name: str, task: str | None = None, **params: Any) -> BaseModel:
    return get_model(name, task=task, **params)


def list_models(
    task: str | None = None,
    category: str | None = None,
    *,
    include_unavailable: bool = True,
) -> list[str]:
    return model_registry.list(
        task=task, category=category, include_unavailable=include_unavailable
    )


def available_models(task: str | None = None, category: str | None = None) -> list[str]:
    return model_registry.available(task=task, category=category)


def list_model_info(task: str | None = None) -> list[dict[str, Any]]:
    return model_registry.catalog(task=task)


def model_catalog(task: str | None = None) -> list[dict[str, Any]]:
    return model_registry.catalog(task=task)


def is_model_available(name: str) -> bool:
    return model_registry.is_available(name)


def pytorch_available() -> bool:
    return is_torch_available()


__all__ = [
    "BaseModel",
    "SklearnModel",
    "XGBoostModel",
    "LightGBMModel",
    "PyTorchModel",
    "ModelInfo",
    "ModelRegistry",
    "model_registry",
    "MODEL_REGISTRY",
    "register_model",
    "unregister_model",
    "get_model",
    "create_model",
    "get_model_info",
    "list_models",
    "available_models",
    "list_model_info",
    "model_catalog",
    "is_model_available",
    "pytorch_available",
]
