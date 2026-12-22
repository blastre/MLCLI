"""Backwards-compatible import surface for the MLCLI engine.

All pipeline functionality now lives in the modular :mod:`mlengine` package.
Existing code importing ``MLCLIPipeline`` from ``MLtool`` keeps working:

    from MLtool import ExperimentConfig, MLCLIPipeline
"""

try:  # imported as package (mlcli.MLtool)
    from mlcli.mlengine import *  # noqa: F401,F403
    from mlcli.mlengine import __all__ as _engine_all
except ImportError:  # imported with mlcli/ on sys.path (legacy usage)
    from mlengine import *  # noqa: F401,F403
    from mlengine import __all__ as _engine_all

__all__ = list(_engine_all)
