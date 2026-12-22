"""PyTorch-backed deep learning model implementing the common model interface."""

from __future__ import annotations

import importlib.util
from typing import Any

import numpy as np

from .errors import TrainingError
from .metrics import resolve_metric
from .model_interface import BaseModel, _split_early_stopping_validation
from .reproducibility import set_random_seed

DEFAULT_PYTORCH_PARAMS: dict[str, Any] = {
    "hidden_layers": (64, 32),
    "dropout": 0.1,
    "activation": "relu",
    "learning_rate": 5e-3,
    "weight_decay": 1e-4,
    "batch_size": 32,
    "epochs": 50,
    "optimizer": "adam",
    "device": "cpu",
    "shuffle": True,
}


def is_torch_available() -> bool:
    """Return True when PyTorch can be imported."""
    if importlib.util.find_spec("torch") is None:
        return False
    try:  # pragma: no cover - environment dependent
        import torch  # noqa: F401

        return True
    except Exception:
        return False


def torch_available() -> bool:
    return is_torch_available()


def _require_torch():
    try:
        import torch
        import torch.nn as nn
    except ImportError as exc:
        raise TrainingError(
            "PyTorch is required for deep learning models but is not installed. "
            "Install it with `pip install torch`."
        ) from exc
    return torch, nn


class PyTorchModel(BaseModel):
    """Fully-connected neural network (MLP) powered by PyTorch.

    Supports binary/multiclass classification and regression with mini-batch
    training, validation-based early stopping and reproducible random seeds.
    """

    name = "pytorch_mlp"
    task: str = "classification"
    category: str = "deep_learning"
    backend = "pytorch"
    supports_proba = True
    supports_feature_importance = True
    supports_early_stopping = True

    def __init__(
        self,
        *,
        name: str | None = None,
        task: str | None = None,
        category: str | None = None,
        early_stopping: bool = False,
        early_stopping_rounds: int = 10,
        early_stopping_metric: str | None = None,
        validation_fraction: float = 0.15,
        random_state: int | None = 42,
        **params: Any,
    ) -> None:
        task_value = (task or "classification").lower()
        if task_value not in ("classification", "regression"):
            raise TrainingError(f"Unsupported task {task_value!r} for PyTorchModel.")
        super().__init__(
            name=name or "pytorch_mlp",
            task=task_value,
            category=category or "deep_learning",
            early_stopping=early_stopping,
            early_stopping_rounds=early_stopping_rounds,
            early_stopping_metric=early_stopping_metric,
            validation_fraction=validation_fraction,
            random_state=random_state if random_state is not None else 42,
        )
        merged = dict(DEFAULT_PYTORCH_PARAMS)
        # Common aliases
        if "lr" in params and "learning_rate" not in params:
            params["learning_rate"] = params.pop("lr")
        if "hidden_dims" in params and "hidden_layers" not in params:
            params["hidden_layers"] = params.pop("hidden_dims")
        if "hidden_dim" in params and "hidden_layers" not in params:
            hidden_dim = params.pop("hidden_dim")
            merged["hidden_layers"] = (int(hidden_dim), int(hidden_dim))
        merged.update(params)
        merged = self._normalize_params(merged)
        self.params = merged
        self.supports_proba = task_value == "classification"
        self.early_stopping_info_ = {
            "applicable": True,
            "enabled": bool(self.early_stopping),
            "rounds": self.early_stopping_rounds,
            "metric": self.early_stopping_metric or "loss",
            "validation_fraction": self.validation_fraction,
            "stopped_early": False,
        }
        self.training_history_: dict[str, Any] = {}

    # -------------------------------------------------------------- params
    @staticmethod
    def _normalize_params(params: dict[str, Any]) -> dict[str, Any]:
        normalized = dict(params)
        hidden = normalized.get("hidden_layers", (64, 32))
        if hidden is None:
            hidden = ()
        elif isinstance(hidden, int):
            hidden = (hidden,)
        elif isinstance(hidden, str):
            hidden = tuple(
                int(part.strip()) for part in hidden.split(",") if part.strip()
            )
        else:
            hidden = tuple(int(h) for h in hidden)
        if any(int(h) < 1 for h in hidden):
            raise TrainingError("hidden_layers must contain positive integers.")
        normalized["hidden_layers"] = hidden
        normalized["dropout"] = float(normalized.get("dropout", 0.1))
        if normalized["dropout"] < 0 or normalized["dropout"] >= 1:
            raise TrainingError("dropout must be in [0, 1).")
        normalized["activation"] = str(normalized.get("activation", "relu")).lower()
        if normalized["activation"] not in (
            "relu",
            "tanh",
            "sigmoid",
            "gelu",
            "leaky_relu",
            "elu",
        ):
            raise TrainingError(
                f"Unknown activation {normalized['activation']!r}."
            )
        normalized["learning_rate"] = float(
            normalized.get("learning_rate", 1e-3)
        )
        if normalized["learning_rate"] <= 0:
            raise TrainingError("learning_rate must be greater than 0.")
        normalized["weight_decay"] = float(normalized.get("weight_decay", 1e-4))
        normalized["batch_size"] = int(normalized.get("batch_size", 32))
        if normalized["batch_size"] < 1:
            raise TrainingError("batch_size must be a positive integer.")
        normalized["epochs"] = int(normalized.get("epochs", 50))
        if normalized["epochs"] < 1:
            raise TrainingError("epochs must be a positive integer.")
        normalized["optimizer"] = str(normalized.get("optimizer", "adam")).lower()
        if normalized["optimizer"] not in ("adam", "adamw", "sgd", "rmsprop"):
            raise TrainingError(
                f"Unknown optimizer {normalized['optimizer']!r}."
            )
        normalized["device"] = str(normalized.get("device", "cpu"))
        normalized["shuffle"] = bool(normalized.get("shuffle", True))
        return normalized

    def get_params(self, deep: bool = True) -> dict[str, Any]:
        params = dict(self.params)
        params["random_state"] = self.random_state
        params["early_stopping"] = self.early_stopping
        params["early_stopping_rounds"] = self.early_stopping_rounds
        params["early_stopping_metric"] = self.early_stopping_metric
        params["validation_fraction"] = self.validation_fraction
        return params

    def set_params(self, **params: Any) -> "PyTorchModel":
        updates: dict[str, Any] = {}
        for key, value in params.items():
            if key == "random_state":
                self.random_state = value
            elif key == "early_stopping":
                self.early_stopping = bool(value)
            elif key == "early_stopping_rounds":
                self.early_stopping_rounds = int(value)
            elif key == "early_stopping_metric":
                self.early_stopping_metric = (
                    str(value).strip().lower() or None if value is not None else None
                )
            elif key == "validation_fraction":
                self.validation_fraction = float(value)
            elif key == "lr":
                updates["learning_rate"] = value
            elif key == "hidden_dims":
                updates["hidden_layers"] = value
            elif key in DEFAULT_PYTORCH_PARAMS:
                updates[key] = value
            else:
                raise ValueError(
                    f"Invalid parameter {key!r} for model {self.name!r}. "
                    f"Valid parameters include {sorted(DEFAULT_PYTORCH_PARAMS)}"
                )
        if updates:
            merged = dict(self.params)
            merged.update(updates)
            self.params = self._normalize_params(merged)
        self.early_stopping_info_["enabled"] = bool(
            self.early_stopping and self.supports_early_stopping
        )
        self.early_stopping_info_["rounds"] = self.early_stopping_rounds
        self.early_stopping_info_["metric"] = self.early_stopping_metric or "loss"
        return self

    def clone(self) -> "PyTorchModel":
        return type(self)(
            name=self.name,
            task=self.task,
            category=self.category,
            early_stopping=self.early_stopping,
            early_stopping_rounds=self.early_stopping_rounds,
            early_stopping_metric=self.early_stopping_metric,
            validation_fraction=self.validation_fraction,
            random_state=self.random_state,
            **dict(self.params),
        )

    # --------------------------------------------------------------- network
    def _make_activation(self, nn):
        name = self.params["activation"]
        return {
            "relu": nn.ReLU,
            "tanh": nn.Tanh,
            "sigmoid": nn.Sigmoid,
            "gelu": nn.GELU,
            "leaky_relu": nn.LeakyReLU,
            "elu": nn.ELU,
        }[name]()

    def _build_network(self, input_dim: int, output_dim: int):
        _torch, nn = _require_torch()
        layers: list[Any] = []
        previous = input_dim
        for hidden in self.params["hidden_layers"]:
            layers.append(nn.Linear(previous, int(hidden)))
            layers.append(self._make_activation(nn))
            if self.params["dropout"] > 0:
                layers.append(nn.Dropout(self.params["dropout"]))
            previous = int(hidden)
        layers.append(nn.Linear(previous, output_dim))
        return nn.Sequential(*layers)

    def _build_optimizer(self, torch, network):
        opt_name = self.params["optimizer"]
        lr = self.params["learning_rate"]
        wd = self.params["weight_decay"]
        if opt_name == "adam":
            return torch.optim.Adam(network.parameters(), lr=lr, weight_decay=wd)
        if opt_name == "adamw":
            return torch.optim.AdamW(network.parameters(), lr=lr, weight_decay=wd)
        if opt_name == "sgd":
            return torch.optim.SGD(
                network.parameters(), lr=lr, weight_decay=wd, momentum=0.9
            )
        return torch.optim.RMSprop(network.parameters(), lr=lr, weight_decay=wd)

    def _loss_fn(self, torch, y_tensor):
        if self.task == "regression":
            return torch.nn.MSELoss()
        n_classes = len(getattr(self, "classes_", []))
        if n_classes == 2:
            return torch.nn.BCEWithLogitsLoss()
        return torch.nn.CrossEntropyLoss()

    # ------------------------------------------------------------------- fit
    def fit(
        self,
        X: Any,
        y: Any,
        *,
        eval_set: Any = None,
        **fit_kwargs: Any,
    ) -> "PyTorchModel":
        torch, _nn = _require_torch()
        from sklearn.preprocessing import LabelEncoder
        from torch.utils.data import DataLoader, TensorDataset

        X_arr = np.asarray(X, dtype=np.float32)
        if X_arr.ndim == 1:
            X_arr = X_arr.reshape(-1, 1)
        if X_arr.ndim != 2 or X_arr.shape[0] == 0:
            raise TrainingError("X must be a non-empty 2D array.")
        if len(y) != X_arr.shape[0]:
            raise TrainingError("X and y have mismatched row counts.")

        seed = int(self.random_state if self.random_state is not None else 42)
        set_random_seed(seed)

        early_stop_spec = None
        if self.early_stopping and self.early_stopping_metric not in (
            None,
            "",
            "loss",
            "val_loss",
        ):
            try:
                early_stop_spec = resolve_metric(
                    self.early_stopping_metric, task=self.task
                )
            except Exception as exc:
                raise TrainingError(
                    f"Invalid early_stopping_metric "
                    f"{self.early_stopping_metric!r}: {exc}",
                    cause=exc,
                ) from exc

        if self.task == "classification":
            label_encoder = LabelEncoder()
            y_encoded = label_encoder.fit_transform(np.asarray(y))
            self.label_encoder_ = label_encoder
            self.classes_ = label_encoder.classes_
            n_classes = len(self.classes_)
            if n_classes < 2:
                raise TrainingError(
                    "Classification requires at least 2 classes in the training data."
                )
            output_dim = 1 if n_classes == 2 else n_classes
            if n_classes == 2:
                y_tensor = torch.tensor(
                    y_encoded.astype(np.float32).reshape(-1, 1),
                    dtype=torch.float32,
                )
            else:
                y_tensor = torch.tensor(y_encoded, dtype=torch.long)
        else:
            self.label_encoder_ = None
            self.classes_ = None
            y_arr = np.asarray(y, dtype=np.float32).reshape(-1)
            output_dim = 1
            y_tensor = torch.tensor(y_arr.reshape(-1, 1), dtype=torch.float32)

        device = torch.device(self.params["device"])
        input_dim = int(X_arr.shape[1])
        network = self._build_network(input_dim, output_dim).to(device)
        self.network_ = network
        self.model_ = network
        optimizer = self._build_optimizer(torch, network)
        criterion = self._loss_fn(torch, y_tensor)

        # Prepare optional validation data for early stopping.
        X_train = torch.tensor(X_arr, dtype=torch.float32)
        y_train = y_tensor
        X_val, y_val = None, None
        y_val_for_metric: np.ndarray | None = None
        if eval_set is not None:
            try:
                val_pair = eval_set[0] if isinstance(eval_set, (list, tuple)) else eval_set
                X_val_raw, y_val_raw = val_pair
                X_val_np = np.asarray(X_val_raw, dtype=np.float32)
                if self.task == "classification":
                    y_val_enc = self.label_encoder_.transform(np.asarray(y_val_raw))
                    if len(self.classes_) == 2:
                        y_val_t = torch.tensor(
                            y_val_enc.astype(np.float32).reshape(-1, 1),
                            dtype=torch.float32,
                        )
                    else:
                        y_val_t = torch.tensor(y_val_enc, dtype=torch.long)
                else:
                    y_val_t = torch.tensor(
                        np.asarray(y_val_raw, dtype=np.float32).reshape(-1, 1),
                        dtype=torch.float32,
                    )
                X_val = torch.tensor(X_val_np, dtype=torch.float32)
                y_val = y_val_t
                y_val_for_metric = np.asarray(y_val_raw)
            except Exception:
                X_val = None
                y_val = None
                y_val_for_metric = None
        elif self.early_stopping:
            split = _split_early_stopping_validation(
                X_arr,
                np.asarray(y),
                task=self.task,
                validation_fraction=self.validation_fraction,
                random_state=seed,
            )
            if split is not None:
                X_fit_np, X_val_np, y_fit_raw, y_val_raw = split
                y_val_for_metric = np.asarray(y_val_raw)
                X_train = torch.tensor(X_fit_np, dtype=torch.float32)
                X_val = torch.tensor(
                    np.asarray(X_val_np, dtype=np.float32), dtype=torch.float32
                )
                if self.task == "classification":
                    y_fit_enc = self.label_encoder_.transform(np.asarray(y_fit_raw))
                    y_val_enc = self.label_encoder_.transform(np.asarray(y_val_raw))
                    if len(self.classes_) == 2:
                        y_train = torch.tensor(
                            y_fit_enc.astype(np.float32).reshape(-1, 1),
                            dtype=torch.float32,
                        )
                        y_val = torch.tensor(
                            y_val_enc.astype(np.float32).reshape(-1, 1),
                            dtype=torch.float32,
                        )
                    else:
                        y_train = torch.tensor(y_fit_enc, dtype=torch.long)
                        y_val = torch.tensor(y_val_enc, dtype=torch.long)
                else:
                    y_train = torch.tensor(
                        np.asarray(y_fit_raw, dtype=np.float32).reshape(-1, 1),
                        dtype=torch.float32,
                    )
                    y_val = torch.tensor(
                        np.asarray(y_val_raw, dtype=np.float32).reshape(-1, 1),
                        dtype=torch.float32,
                    )
            else:
                X_train = torch.tensor(X_arr, dtype=torch.float32)
                y_train = y_tensor

        generator = torch.Generator()
        generator.manual_seed(seed)
        dataset = TensorDataset(X_train, y_train)
        loader = DataLoader(
            dataset,
            batch_size=self.params["batch_size"],
            shuffle=bool(self.params["shuffle"]),
            generator=generator,
        )

        epochs = self.params["epochs"]
        train_losses: list[float] = []
        val_losses: list[float] = []
        val_metrics: list[float] = []
        best_val_loss = float("inf")
        best_state: dict[str, Any] | None = None
        best_epoch: int | None = None
        wait = 0
        stopped_early = False
        epochs_run = 0
        monitor_greater = (
            bool(early_stop_spec.greater_is_better)
            if early_stop_spec is not None
            else False
        )
        monitor_name = early_stop_spec.name if early_stop_spec is not None else "loss"
        best_monitor = float("-inf") if monitor_greater else float("inf")

        def _evaluate_loss(data_tensor, target_tensor) -> float:
            network.eval()
            with torch.no_grad():
                out = network(data_tensor.to(device))
                loss = criterion(out, target_tensor.to(device))
            return float(loss.detach().cpu().item())

        def _validation_metric_value() -> float:
            network.eval()
            with torch.no_grad():
                out = (
                    network(X_val.to(device))
                    .detach()
                    .cpu()
                    .numpy()
                )
            if self.task == "classification":
                n_classes = len(self.classes_)
                if n_classes == 2:
                    flat = out.reshape(-1)
                    probs = 1.0 / (1.0 + np.exp(-flat))
                    proba = np.column_stack([1.0 - probs, probs])
                    encoded = (flat >= 0.0).astype(int)
                else:
                    shifted = out - out.max(axis=1, keepdims=True)
                    exp = np.exp(shifted)
                    proba = exp / exp.sum(axis=1, keepdims=True)
                    encoded = np.argmax(out, axis=1).astype(int)
                if self.label_encoder_ is not None:
                    y_pred = self.label_encoder_.inverse_transform(encoded)
                else:
                    y_pred = encoded
            else:
                proba = None
                y_pred = out.reshape(-1)
            assert y_val_for_metric is not None
            if early_stop_spec.requires_proba:
                return float(
                    early_stop_spec.compute(y_val_for_metric, proba=proba)
                )
            return float(early_stop_spec.compute(y_val_for_metric, y_pred))

        try:
            for epoch in range(1, epochs + 1):
                network.train()
                running_loss = 0.0
                seen = 0
                for xb, yb in loader:
                    xb = xb.to(device)
                    yb = yb.to(device)
                    optimizer.zero_grad()
                    out = network(xb)
                    loss = criterion(out, yb)
                    loss.backward()
                    optimizer.step()
                    batch_size = int(xb.shape[0])
                    running_loss += float(loss.detach().cpu().item()) * batch_size
                    seen += batch_size
                train_loss = running_loss / max(1, seen)
                train_losses.append(train_loss)
                epochs_run = epoch
                if X_val is not None and y_val is not None:
                    val_loss = _evaluate_loss(X_val, y_val)
                    val_losses.append(val_loss)
                    if early_stop_spec is not None:
                        try:
                            monitor_value = _validation_metric_value()
                        except Exception as exc:
                            raise TrainingError(
                                f"Early stopping metric {monitor_name!r} "
                                f"failed: {exc}",
                                cause=exc,
                            ) from exc
                        val_metrics.append(monitor_value)
                    else:
                        monitor_value = val_loss
                    improved = (
                        monitor_value > best_monitor + 1e-12
                        if monitor_greater
                        else monitor_value < best_monitor - 1e-12
                    )
                    if improved:
                        best_monitor = monitor_value
                        best_val_loss = val_loss
                        best_epoch = epoch
                        wait = 0
                        best_state = {
                            key: value.detach().cpu().clone()
                            for key, value in network.state_dict().items()
                        }
                    else:
                        wait += 1
                    if self.early_stopping and wait >= self.early_stopping_rounds:
                        stopped_early = True
                        break
        except Exception as exc:
            raise TrainingError(
                f"PyTorch training for model {self.name!r} failed: {exc}",
                cause=exc,
            ) from exc

        if (
            self.early_stopping
            and best_state is not None
            and X_val is not None
        ):
            network.load_state_dict(best_state)
        network.eval()
        self.is_fitted_ = True
        self.model_ = network
        history: dict[str, Any] = {
            "train_loss": train_losses,
            "val_loss": val_losses,
            "epochs_run": epochs_run,
            "best_epoch": best_epoch,
            "stopped_early": stopped_early,
            "early_stopping_metric": monitor_name,
        }
        if val_metrics:
            history["val_metric"] = val_metrics
        self.training_history_ = history
        info: dict[str, Any] = {
            "applicable": True,
            "enabled": bool(self.early_stopping),
            "rounds": self.early_stopping_rounds,
            "metric": monitor_name,
            "greater_is_better": monitor_greater,
            "validation_fraction": self.validation_fraction,
            "stopped_early": bool(stopped_early),
            "best_epoch": best_epoch,
            "epochs_run": epochs_run,
            "n_iterations_run": epochs_run,
            "max_iterations": epochs,
            "train_loss": train_losses,
            "val_loss": val_losses,
        }
        if best_epoch is not None:
            info["best_metric"] = (
                best_monitor if np.isfinite(best_monitor) else None
            )
        if val_metrics:
            info["val_metric"] = val_metrics
        self.early_stopping_info_ = info
        return self

    # ------------------------------------------------------------ prediction
    def _forward(self, X: Any) -> Any:
        torch, _nn = _require_torch()
        self._require_fitted()
        network = getattr(self, "network_", getattr(self, "model_", None))
        if network is None:
            raise TrainingError("PyTorch model has no fitted network.")
        X_arr = np.asarray(X, dtype=np.float32)
        if X_arr.ndim == 1:
            X_arr = X_arr.reshape(-1, 1)
        device = torch.device(self.params["device"])
        network.eval()
        with torch.no_grad():
            tensor = torch.tensor(X_arr, dtype=torch.float32, device=device)
            return network(tensor).detach().cpu().numpy()

    def predict_proba(self, X: Any) -> np.ndarray:
        if self.task != "classification":
            raise NotImplementedError(
                f"Model {self.name!r} does not support predict_proba."
            )
        output = self._forward(X)
        n_classes = len(self.classes_)
        if n_classes == 2:
            probs = 1.0 / (1.0 + np.exp(-output.reshape(-1)))
            return np.column_stack([1.0 - probs, probs])
        output = output - output.max(axis=1, keepdims=True)
        exp = np.exp(output)
        return exp / exp.sum(axis=1, keepdims=True)

    def predict(self, X: Any) -> np.ndarray:
        self._require_fitted()
        if self.task == "regression":
            return self._forward(X).reshape(-1).astype(float)
        output = self._forward(X)
        n_classes = len(self.classes_)
        if n_classes == 2:
            logits = output.reshape(-1)
            encoded = (logits >= 0.0).astype(int)
        else:
            encoded = np.argmax(output, axis=1).astype(int)
        if self.label_encoder_ is not None:
            return self.label_encoder_.inverse_transform(encoded)
        return encoded

    def feature_importance_values(self) -> np.ndarray | None:
        network = getattr(self, "network_", getattr(self, "model_", None))
        if network is None:
            return None
        try:
            for layer in network:
                weight = getattr(layer, "weight", None)
                if weight is not None:
                    arr = weight.detach().cpu().numpy()
                    return np.abs(arr).sum(axis=0)
        except Exception:
            return None
        return None


PyTorchMLP = PyTorchModel
TorchModel = PyTorchModel
