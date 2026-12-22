"""Structured logging helpers for pipeline stages."""

from __future__ import annotations

import json
import logging
import os
import sys
import time
from contextlib import contextmanager
from datetime import datetime, timezone
from typing import Any, Iterator

LOGGER_NAME = "mlcli.engine"


class _JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        payload = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }
        extra_fields = getattr(record, "fields", None)
        if extra_fields:
            payload.update(extra_fields)
        if record.exc_info:
            payload["exception"] = self.formatException(record.exc_info)
        return json.dumps(payload, default=str)


class StageLogger:
    """Emits structured JSON logs for every pipeline stage.

    Each event is written both to the Python logger (file handler configured
    from :class:`ExperimentConfig`) and kept in-memory in ``events`` so callers
    can inspect structured logs without reading a file.
    """

    def __init__(self, log_file: str | None = "mlcli_logs/mlcli.log", level: str = "INFO"):
        self.events: list[dict[str, Any]] = []
        self.logger = logging.getLogger(f"{LOGGER_NAME}.{id(self)}")
        self.logger.setLevel(getattr(logging, str(level).upper(), logging.INFO))
        self.logger.propagate = False
        # Never stack handlers if a logger with the same id is reused.
        for handler in list(self.logger.handlers):
            self.logger.removeHandler(handler)
            handler.close()

        if log_file:
            log_path = os.path.abspath(os.path.expanduser(str(log_file)))
            parent = os.path.dirname(log_path)
            if parent:
                os.makedirs(parent, exist_ok=True)
            file_handler = logging.FileHandler(log_path, encoding="utf-8")
            file_handler.setFormatter(_JsonFormatter())
            self.logger.addHandler(file_handler)

    def log(self, event: str, level: str = "INFO", **fields: Any) -> dict[str, Any]:
        record = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "event": event,
            **fields,
        }
        self.events.append(record)
        log_method = getattr(self.logger, level.lower(), self.logger.info)
        log_method(event, extra={"fields": {"event": event, **fields}})
        return record

    def stage_start(self, stage: str, **fields: Any) -> None:
        self.log("stage_started", stage=stage, status="running", **fields)

    def stage_end(
        self,
        stage: str,
        *,
        status: str = "success",
        duration_seconds: float | None = None,
        **fields: Any,
    ) -> None:
        payload: dict[str, Any] = {"stage": stage, "status": status, **fields}
        if duration_seconds is not None:
            payload["duration_ms"] = round(duration_seconds * 1000, 3)
        self.log("stage_finished", **payload)

    @contextmanager
    def stage(self, stage: str, **fields: Any) -> Iterator[None]:
        self.stage_start(stage, **fields)
        started = time.perf_counter()
        try:
            yield
        except Exception as exc:
            self.stage_end(
                stage,
                status="failed",
                duration_seconds=time.perf_counter() - started,
                error=str(exc),
                error_type=type(exc).__name__,
            )
            raise
        else:
            self.stage_end(
                stage,
                status="success",
                duration_seconds=time.perf_counter() - started,
            )

    def close(self) -> None:
        for handler in list(self.logger.handlers):
            handler.flush()
            handler.close()
            self.logger.removeHandler(handler)
