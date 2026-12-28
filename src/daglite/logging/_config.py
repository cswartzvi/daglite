"""Explicit application and CLI logging configuration."""

from __future__ import annotations

import json
import logging
import logging.config
import os
from copy import copy
from pathlib import Path
from typing import Any


class TaskFormatter(logging.Formatter):
    """Include the task key only when a task supplied one."""

    def formatMessage(self, record: logging.LogRecord) -> str:
        """Keep the original record available to other handlers."""
        key = vars(record).get("daglite_task_key")
        if key:
            prefix = f"Task '{key}' - "
            if not record.message.startswith(prefix):
                record = copy(record)
                record.message = prefix + record.message
        return super().formatMessage(record)


def configure_logging(config: dict[str, Any] | None = None) -> None:
    """
    Configure process-wide Python logging for a CLI or application.

    Args:
        config: Settings for `logging.config.dictConfig`. When omitted, apply
            Daglite's bundled console and rotating file handlers.
    """
    if config is None:
        with Path(__file__).with_name("logging.json").open(encoding="utf-8") as stream:
            preset: dict[str, Any] = json.load(stream)
        if os.environ.get("DAGLITE_DEBUG"):
            loggers = preset["loggers"]
            loggers["daglite"]["handlers"] = loggers["daglite.lifecycle"]["handlers"]
        config = preset
    logging.config.dictConfig(config)
