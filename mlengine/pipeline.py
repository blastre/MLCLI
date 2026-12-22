"""The central MLCLI pipeline engine."""

from __future__ import annotations

import os
import pickle
from collections.abc import Mapping
from contextlib import contextmanager
from datetime import datetime
from typing import Any, Iterator

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

from .config import ExperimentConfig
from .data import DataLoader
from .datasets import (
    DatasetStore,
    is_valid_dataset_name,
    parse_dataset_reference,
    parse_version,
)
from .errors import (
    ConfigurationError,
    DatasetError,
    DatasetNotFoundError,
    MLCLIError,
    PipelineError,
    PredictionError,
)
from .evaluation import ModelEvaluator
from .imbalance import ClassImbalanceHandler
from .logging_utils import StageLogger
from .metrics import resolve_metric
from .prediction import Predictor, coerce_prediction_input
from .reproducibility import set_random_seed
from .preprocessing import (
    DataPreprocessor,
    build_preprocessor_from_config,
    handle_duplicates,
)
from .result import ExecutionTimer, PipelineResult, PreprocessingResult
from .training import ModelTrainer, extract_feature_importance


def _is_picklable(value: Any) -> bool:
    try:
        pickle.dumps(value)
        return True
    except Exception:
        return False


def _sanitize_picklable(value: Any) -> Any:
    """Recursively make a value picklable for artifact storage."""
    if _is_picklable(value):
        return value
    if isinstance(value, Mapping):
        sanitized: dict[Any, Any] = {}
        for key, item in value.items():
            safe_key = key if _is_picklable(key) else _sanitize_picklable(key)
            sanitized[safe_key] = _sanitize_picklable(item)
        return sanitized
    if isinstance(value, list):
        return [_sanitize_picklable(item) for item in value]
    if isinstance(value, tuple):
        return tuple(_sanitize_picklable(item) for item in value)
    if isinstance(value, (set, frozenset)):
        return type(value)(_sanitize_picklable(item) for item in value)
    if callable(value):
        return getattr(value, "__name__", type(value).__name__)
    return repr(value)


def _sanitize_artifact_config(
    config: ExperimentConfig, task: str
) -> dict[str, Any]:
    """Return a picklable config dict that still validates on reload."""
    data = config.to_dict()
    default_metric = "f1" if task == "classification" else "r2"
    custom = data.get("custom_metrics")
    if isinstance(custom, Mapping):
        safe_custom = {
            key: value
            for key, value in custom.items()
            if _is_picklable(key) and _is_picklable(value)
        }
        data["custom_metrics"] = safe_custom or None
    elif custom is not None and not _is_picklable(custom):
        data["custom_metrics"] = None

    metric = data.get("metric")
    if metric is not None:
        if not _is_picklable(metric):
            metric = None
        else:
            try:
                resolve_metric(
                    metric,
                    custom_metrics=data.get("custom_metrics"),
                    task=task if task in ("classification", "regression") else None,
                )
            except Exception:
                metric = None
        data["metric"] = metric if metric is not None else default_metric

    data = _sanitize_picklable(data)
    try:
        ExperimentConfig(**data)
        if not _is_picklable(data):
            raise ValueError("Sanitized configuration is not picklable.")
    except Exception:
        data["custom_metrics"] = None
        data["metric"] = default_metric
        data = _sanitize_picklable(data)
    return data


class MLCLIPipeline:
    """Execute a complete ML experiment end-to-end from an ExperimentConfig.

    Example
    -------
    >>> config = ExperimentConfig(task="classification", dataset="data.csv",
    ...                           target="churn", test_size=0.2, metric="recall")
    >>> result = MLCLIPipeline(config).run()  # doctest: +SKIP
    >>> result.metrics, result.status  # doctest: +SKIP
    """

    def __init__(self, config: ExperimentConfig):
        if not isinstance(config, ExperimentConfig):
            raise ConfigurationError(
                "MLCLIPipeline expects an ExperimentConfig instance, "
                f"got {type(config).__name__}."
            )
        self.config = config
        self.logger = StageLogger(config.log_file, config.log_level)
        self.preprocessor: DataPreprocessor | None = None
        self.model: Any = None
        self.label_encoder: LabelEncoder | None = None
        self.task: str | None = None
        self.feature_names: list[str] = []
        self.model_name: str | None = None
        self.metrics: dict[str, Any] = {}
        self.best_params: dict[str, Any] = {}
        self.result: PipelineResult | None = None
        self._predictor: Predictor | None = None

    # --------------------------------------------------------------- internals
    @contextmanager
    def _stage(self, name: str, timer: ExecutionTimer, **fields: Any) -> Iterator[None]:
        self.logger.stage_start(name, **fields)
        timer.start_stage(name)
        try:
            yield
        except Exception as exc:
            duration = timer.stop_stage(name)
            self.logger.stage_end(
                name,
                status="failed",
                duration_seconds=duration,
                error=str(exc),
                error_type=type(exc).__name__,
            )
            raise
        else:
            duration = timer.stop_stage(name)
            self.logger.stage_end(name, status="success", duration_seconds=duration)

    def _resolve_dataset_path(self) -> str:
        """Resolve a plain CSV path or a managed dataset reference."""
        dataset = str(self.config.dataset)
        version = getattr(self.config, "dataset_version", None)
        explicit_version = parse_version(version) if version is not None else None

        if os.path.isfile(dataset):
            if explicit_version is not None:
                raise ConfigurationError(
                    "dataset_version can only be used with a managed dataset name, "
                    "not a direct file path."
                )
            return dataset

        ref_name, ref_version = parse_dataset_reference(dataset)
        requested_version = explicit_version if explicit_version is not None else ref_version

        # Only consult the managed store when the reference could be a managed
        # dataset name. Missing plain paths still flow through DataLoader so
        # the familiar "Dataset file not found" error is preserved.
        if not is_valid_dataset_name(ref_name):
            if requested_version is not None:
                raise DatasetNotFoundError(
                    f"Managed dataset {dataset!r} not found."
                )
            return dataset

        try:
            record = DatasetStore().get(ref_name, requested_version)
        except DatasetNotFoundError:
            if requested_version is not None:
                raise
            return dataset
        self.logger.log(
            "managed_dataset_resolved",
            dataset=record.name,
            version=record.version,
            path=record.path,
        )
        return record.path

    def _resolve_task(self, target_series: pd.Series, numeric_target: bool) -> str:
        task = self.config.task
        if task == "auto":
            task = DataLoader.infer_task(target_series)
            self.logger.log("task_inferred", task=task)
        if task == "classification":
            if target_series.nunique() < 2:
                raise DatasetError(
                    f"Classification requires at least 2 target classes, "
                    f"found {target_series.nunique()} in {self.config.target!r}.",
                    stage="task_detection",
                )
        elif task == "regression":
            if not numeric_target:
                raise DatasetError(
                    f"Regression requires a numeric target, but {self.config.target!r} "
                    f"has dtype {target_series.dtype}.",
                    stage="task_detection",
                )
            if target_series.nunique() < 2:
                raise DatasetError(
                    f"Regression requires a non-constant target, but {self.config.target!r} "
                    "has a single unique value.",
                    stage="task_detection",
                )
        else:
            raise DatasetError(f"Unsupported task {task!r}.", stage="task_detection")
        return task

    def _split(self, features: pd.DataFrame, target: pd.Series, task: str):
        X_train, X_test, y_train, y_test = None, None, None, None
        stratify = None
        if task == "classification":
            counts = target.value_counts()
            n_test_expected = max(1, int(np.ceil(len(target) * self.config.test_size)))
            n_train_expected = len(target) - n_test_expected
            if (
                len(counts) >= 2
                and counts.min() >= 2
                and n_train_expected >= len(counts)
                and n_test_expected >= len(counts)
            ):
                stratify = target
        try:
            X_train, X_test, y_train, y_test = train_test_split(
                features,
                target,
                test_size=self.config.test_size,
                random_state=self.config.random_state,
                stratify=stratify,
            )
        except ValueError as exc:
            raise DatasetError(
                f"Could not split the dataset into train/test: {exc}",
                stage="data_splitting",
                cause=exc,
            ) from exc
        if len(X_train) == 0 or len(X_test) == 0:
            raise DatasetError(
                "Train/test split produced an empty partition; reduce test_size or "
                "provide more rows.",
                stage="data_splitting",
            )
        split_info = {
            "test_size": float(self.config.test_size),
            "train_rows": int(len(X_train)),
            "test_rows": int(len(X_test)),
            "random_state": int(self.config.random_state),
            "stratified": bool(stratify is not None),
            "strategy": "stratified" if stratify is not None else "random",
        }
        return X_train, X_test, y_train, y_test, split_info

    # --------------------------------------------------------------------- API
    def run(self) -> PipelineResult:
        """Run data loading, preprocessing, training, evaluation and saving."""
        config = self.config
        timer = ExecutionTimer()
        set_random_seed(config.random_state)
        self.logger.log(
            "pipeline_started",
            task=config.task,
            dataset=config.dataset,
            target=config.target,
            test_size=config.test_size,
            metric=config.resolved_metric,
        )

        try:
            with self._stage("data_loading", timer, dataset=config.dataset):
                dataset_path = self._resolve_dataset_path()
                loaded = DataLoader(config.target).load(dataset_path)
                loaded.summary["resolved_dataset_path"] = dataset_path
                self.logger.log(
                    "dataset_loaded",
                    rows=loaded.summary["n_rows_used"],
                    columns=loaded.summary["n_columns"],
                )

            with self._stage(
                "duplicate_handling",
                timer,
                strategy=config.duplicate_strategy,
            ):
                original_summary = dict(loaded.summary)
                cleaned_frame, duplicate_info = handle_duplicates(
                    loaded.frame, config.duplicate_strategy
                )
                if duplicate_info["removed"]:
                    loaded = DataLoader(config.target).validate(cleaned_frame)
                    loaded.summary["n_rows_raw"] = original_summary["n_rows_raw"]
                    loaded.summary["missing_values"] = original_summary[
                        "missing_values"
                    ]
                    loaded.summary["dtypes"] = original_summary["dtypes"]
                loaded.summary["resolved_dataset_path"] = dataset_path
                loaded.summary["duplicate_rows_detected"] = duplicate_info["detected"]
                loaded.summary["duplicate_rows_removed"] = duplicate_info["removed"]
                loaded.summary["duplicate_strategy"] = duplicate_info["strategy"]
                self.logger.log("duplicate_handling_completed", **duplicate_info)

            with self._stage("task_detection", timer, requested_task=config.task):
                task = self._resolve_task(
                    loaded.target_series,
                    pd.api.types.is_numeric_dtype(loaded.target_series),
                )
                self.task = task

            try:
                metric_spec = resolve_metric(
                    config.metric,
                    custom_metrics=config.custom_metric_specs,
                    task=task,
                    default="r2" if task == "regression" else "f1",
                )
            except ConfigurationError:
                raise
            except Exception as exc:
                raise ConfigurationError(
                    f"Metric {config.metric!r} is not valid for task {task!r}: {exc}"
                ) from exc
            metric = metric_spec.name
            self.logger.log(
                "task_resolved",
                task=task,
                metric=metric,
                greater_is_better=metric_spec.greater_is_better,
            )

            with self._stage("data_splitting", timer, test_size=config.test_size):
                X_train, X_test, y_train, y_test, split_info = self._split(
                    loaded.features, loaded.target_series, task
                )
                self.logger.log(
                    "data_split",
                    train_rows=int(len(X_train)),
                    test_rows=int(len(X_test)),
                    stratified=split_info["stratified"],
                )

            label_encoder = None
            if task == "classification":
                label_encoder = LabelEncoder()
                label_encoder.fit(y_train)
                y_train_enc = label_encoder.transform(y_train)
                try:
                    y_test_enc = label_encoder.transform(y_test)
                except ValueError as exc:
                    unseen = sorted(
                        set(y_test.astype(str)).difference(y_train.astype(str))
                    )
                    raise DatasetError(
                        "Test split contains target classes not present in the "
                        f"training split: {unseen}. Adjust test_size or provide "
                        "more samples per class.",
                        stage="data_splitting",
                        cause=exc,
                    ) from exc
            else:
                y_train_enc = np.asarray(y_train, dtype=float)
                y_test_enc = np.asarray(y_test, dtype=float)

            with self._stage(
                "preprocessing",
                timer,
                numeric_strategy=config.numeric_strategy,
                categorical_strategy=config.categorical_strategy,
                scale_numeric=config.scale_numeric,
                categorical_encoding=config.categorical_encoding,
                numeric_scaler=config.numeric_scaler,
                outlier_method=config.outlier_method,
                outlier_action=config.outlier_action,
                feature_selection=config.feature_selection,
            ):
                preprocessor = build_preprocessor_from_config(config, task=task)
                X_train_processed = preprocessor.fit_transform(X_train, y_train_enc)
                X_test_processed = preprocessor.transform(X_test)
                feature_names = [
                    str(name) for name in preprocessor.get_feature_names_out()
                ]
                self.preprocessor = preprocessor
                self.feature_names = feature_names

            with self._stage(
                "imbalance_handling",
                timer,
                strategy=config.imbalance_strategy,
            ):
                imbalance_handler = ClassImbalanceHandler(
                    strategy=config.imbalance_strategy,
                    random_state=config.random_state,
                )
                X_train_fit, y_train_fit, imbalance_info = imbalance_handler.apply(
                    X_train_processed, y_train_enc, task=task
                )
                self.logger.log(
                    "imbalance_handling_completed", **imbalance_info
                )

            leakage_info = {
                "fit_on": "training_split_only",
                "apply_to": ["train", "test"],
                "shared_pipeline": True,
                "duplicates_removed_before_split": bool(
                    duplicate_info["strategy"] == "drop"
                ),
                "imbalance_handling_after_split": True,
                "model_evaluated_on_untouched_test_split": True,
            }
            preprocessing_result: PreprocessingResult = preprocessor.describe(
                duplicates=duplicate_info,
                split=split_info,
                imbalance_handling=imbalance_info,
                leakage_prevention=leakage_info,
            )
            self.logger.log(
                "preprocessing_completed",
                n_features_in=preprocessing_result.n_features_in,
                n_features_out=preprocessing_result.n_features_out,
                steps=preprocessing_result.steps,
                checklist=preprocessing_result.checklist,
            )

            with self._stage(
                "training",
                timer,
                task=task,
                cv_folds=config.cv_folds,
                metric=metric,
                candidates=config.model_names,
                hpo_strategy=config.hpo_strategy,
                early_stopping=config.early_stopping,
            ):
                trainer = ModelTrainer(
                    task=task,
                    metric=metric_spec,
                    cv_folds=config.cv_folds,
                    random_state=config.random_state,
                    model_names=config.model_names,
                    class_weight=(
                        "balanced"
                        if imbalance_info.get("use_class_weight")
                        else None
                    ),
                    model_params=config.model_params,
                    param_grid=config.param_grid,
                    hpo_strategy=config.hpo_strategy,
                    hpo_iterations=config.hpo_iterations,
                    early_stopping=config.early_stopping,
                    early_stopping_rounds=config.early_stopping_rounds,
                    early_stopping_metric=config.early_stopping_metric,
                    early_stopping_validation_fraction=(
                        config.early_stopping_validation_fraction
                    ),
                    custom_metrics=config.custom_metric_specs,
                    cv_shuffle=config.cv_shuffle,
                )
                trainer_result = trainer.train(X_train_fit, y_train_fit)
                self.model = trainer_result.model
                self.model_name = trainer_result.model_name
                self.best_params = dict(trainer_result.best_params)
                self.label_encoder = label_encoder
                self.logger.log(
                    "training_completed",
                    model_name=trainer_result.model_name,
                    best_cv_score=trainer_result.best_cv_score,
                    candidate_scores=trainer_result.candidate_scores,
                    best_params=trainer_result.best_params,
                    model_category=trainer_result.model_category,
                    backend=trainer_result.backend,
                    early_stopping=trainer_result.early_stopping,
                    training_rows=int(len(y_train_fit)),
                )

            with self._stage("evaluation", timer, metric=metric):
                evaluator = ModelEvaluator(
                    task=task,
                    primary_metric=metric_spec,
                    custom_metrics=config.custom_metric_specs,
                )
                metrics = evaluator.evaluate(
                    trainer_result.model, X_test_processed, y_test_enc
                )
                self.metrics = metrics
                self.logger.log("evaluation_completed", metrics=metrics.to_dict())

            with self._stage("feature_importance", timer):
                feature_importance = extract_feature_importance(
                    trainer_result.model, feature_names
                )
                self.logger.log(
                    "feature_importance_completed",
                    top_features=list(feature_importance.items())[:5],
                )

            artifact_path: str | None = None
            if config.save_model:
                with self._stage(
                    "model_saving", timer, output_dir=config.output_dir
                ):
                    artifact_path = self._save_artifact(
                        trainer_result, task, metrics, feature_importance, label_encoder
                    )
                    self.logger.log("model_saved", artifact_path=artifact_path)

            self._predictor = Predictor(
                model=trainer_result.model,
                preprocessor=preprocessor,
                label_encoder=label_encoder,
                task=task,
            )

            timer.finish()
            self.logger.log(
                "pipeline_finished",
                status="success",
                duration_ms=round(timer.total_seconds * 1000, 3),
            )
            custom_metric_names = sorted(config.custom_metric_specs)
            if not metric_spec.builtin and metric not in custom_metric_names:
                custom_metric_names.append(metric)
            result = PipelineResult(
                status="success",
                task=task,
                metrics=metrics,
                model=trainer_result.model,
                preprocessing=preprocessing_result,
                feature_importance=feature_importance,
                execution_time=timer,
                config=config,
                model_name=trainer_result.model_name,
                feature_names=feature_names,
                candidate_scores=dict(trainer_result.candidate_scores),
                data_summary=loaded.summary,
                artifact_path=artifact_path,
                logs=list(self.logger.events),
                best_params=dict(trainer_result.best_params),
                cv_results=dict(trainer_result.cv_results),
                cv_scores=dict(trainer_result.cv_scores),
                optimization_result=trainer_result.optimization_result,
                early_stopping=dict(trainer_result.early_stopping),
                model_category=trainer_result.model_category,
                backend=trainer_result.backend,
                custom_metrics=custom_metric_names,
                random_state=config.random_state,
            )
            self.result = result
            return result
        except MLCLIError as exc:
            timer.finish()
            self.logger.log(
                "pipeline_finished",
                status="failed",
                stage=exc.stage,
                error=str(exc),
                duration_ms=round(timer.total_seconds * 1000, 3),
            )
            raise
        except Exception as exc:
            timer.finish()
            stage = getattr(exc, "stage", None) or "pipeline"
            wrapped = PipelineError(
                f"Unexpected pipeline failure: {exc}", stage=stage, cause=exc
            )
            self.logger.log(
                "pipeline_finished",
                status="failed",
                stage=stage,
                error=str(wrapped),
                duration_ms=round(timer.total_seconds * 1000, 3),
            )
            raise wrapped from exc

    def _save_artifact(
        self,
        trainer_result: Any,
        task: str,
        metrics: Any,
        feature_importance: dict[str, float],
        label_encoder: LabelEncoder | None,
    ) -> str:
        try:
            os.makedirs(self.config.output_dir, exist_ok=True)
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
            path = os.path.join(
                self.config.output_dir, f"mlcli_{task}_{timestamp}.joblib"
            )
            artifact = {
                "model": trainer_result.model,
                "preprocessor": self.preprocessor,
                "label_encoder": label_encoder,
                "task": task,
                "model_name": trainer_result.model_name,
                "feature_names": list(self.feature_names),
                "metrics": metrics.to_dict() if hasattr(metrics, "to_dict") else dict(metrics),
                "feature_importance": feature_importance,
                "config": _sanitize_artifact_config(self.config, task),
                "candidate_scores": dict(trainer_result.candidate_scores),
                "best_params": dict(trainer_result.best_params),
                "cv_results": dict(trainer_result.cv_results),
                "early_stopping": dict(trainer_result.early_stopping),
                "model_category": trainer_result.model_category,
                "backend": trainer_result.backend,
                "random_state": self.config.random_state,
            }
            if trainer_result.optimization_result is not None:
                optimization = trainer_result.optimization_result
                artifact["optimization_result"] = (
                    optimization.to_dict()
                    if hasattr(optimization, "to_dict")
                    else optimization
                )
            joblib.dump(artifact, path)
            return path
        except Exception as exc:
            raise PipelineError(
                f"Failed to save model artifact: {exc}", stage="model_saving", cause=exc
            ) from exc

    # --------------------------------------------------------------- inference
    def predict(self, data: Any) -> np.ndarray:
        """Predict on new data (DataFrame, CSV path, dict or records)."""
        if self._predictor is None:
            raise PredictionError(
                "Pipeline is not fitted. Call run() before predict()."
            )
        return self._predictor.predict(data)

    def predict_proba(self, data: Any) -> pd.DataFrame:
        """Return class probabilities for classification pipelines."""
        if self._predictor is None:
            raise PredictionError(
                "Pipeline is not fitted. Call run() before predict_proba()."
            )
        if self.task != "classification":
            raise PredictionError("predict_proba is only available for classification.")
        return self._predictor.predict_proba(data)

    @classmethod
    def from_artifact(cls, path: str) -> "MLCLIPipeline":
        """Load a pipeline saved by a previous run."""
        if not os.path.exists(path):
            raise PipelineError(f"Model artifact not found: {path}")
        try:
            artifact = joblib.load(path)
        except Exception as exc:
            raise PipelineError(
                f"Failed to load model artifact {path}: {exc}", cause=exc
            ) from exc
        if not isinstance(artifact, dict) or "model" not in artifact or "preprocessor" not in artifact:
            raise PipelineError(f"Invalid artifact format in {path}.")
        try:
            config = ExperimentConfig(**artifact.get("config", {}))
        except Exception:
            config = ExperimentConfig(
                task=artifact.get("task", "classification"),
                dataset="",
                target="",
                save_model=False,
            )
        pipeline = cls(config)
        pipeline.model = artifact["model"]
        pipeline.preprocessor = artifact["preprocessor"]
        pipeline.label_encoder = artifact.get("label_encoder")
        pipeline.task = artifact.get("task")
        pipeline.model_name = artifact.get("model_name")
        pipeline.best_params = dict(artifact.get("best_params", {}))
        pipeline.metrics = artifact.get("metrics", {})
        pipeline.feature_names = list(
            artifact.get("feature_names")
            or getattr(pipeline.preprocessor, "feature_names_out_", [])
        )
        pipeline._predictor = Predictor(
            model=pipeline.model,
            preprocessor=pipeline.preprocessor,
            label_encoder=pipeline.label_encoder,
            task=pipeline.task,
        )
        return pipeline

    # Backwards-friendly alias
    load = from_artifact
