"""Central helpers for reproducible random seeds across backends."""

from __future__ import annotations

import os
import random
from typing import Any

import numpy as np


def set_random_seed(seed: int = 42, *, deterministic: bool = False) -> int:
    """Seed Python, NumPy and (when installed) PyTorch.

    Parameters
    ----------
    seed:
        Integer seed to apply.
    deterministic:
        When ``True``, also request deterministic PyTorch algorithms. This is
        best-effort and silently ignored when PyTorch is unavailable or a
        deterministic kernel is not implemented for the selected op.

    Returns
    -------
    int
        The seed that was applied, convenient for chaining.
    """
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError("seed must be an integer")
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)

    try:  # Optional PyTorch backend
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        if deterministic:
            try:
                torch.use_deterministic_algorithms(True, warn_only=True)
            except Exception:
                pass
    except Exception:
        pass
    return seed


# Friendly aliases used by different conventions.
set_seed = set_random_seed
seed_everything = set_random_seed


def seed_worker(worker_id: int) -> None:
    """Seed function compatible with ``torch.utils.data.DataLoader``."""
    worker_seed = (np.random.get_state()[1][0] + worker_id) % 2**32
    np.random.seed(int(worker_seed))
    random.seed(int(worker_seed))


def backend_versions() -> dict[str, Any]:
    """Return versions of optional execution backends for diagnostics."""
    versions: dict[str, Any] = {}
    for module_name in ("sklearn", "torch", "xgboost", "lightgbm", "numpy", "scipy"):
        try:
            module = __import__(module_name)
            versions[module_name] = getattr(module, "__version__", "unknown")
        except Exception:
            versions[module_name] = None
    return versions
