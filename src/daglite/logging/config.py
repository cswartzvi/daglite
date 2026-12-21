"""Coordinator and standalone logging configuration."""

from __future__ import annotations

import json
import logging
import logging.config
import os
from copy import copy
from logging.handlers import RotatingFileHandler
from pathlib import Path
from typing import Any, Literal

from rich.logging import RichHandler

from daglite.logging.core import TaskContextFilter


class _TaskFormatter(logging.Formatter):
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


def configure_logging(
    *,
    console: Literal["rich", "plain", "none"] = "rich",
    console_level: int | str = logging.INFO,
    log_file: str | Path | None = None,
    file_level: int | str = logging.DEBUG,
) -> None:
    """
    Set up application logging before starting work or creating a process pool.

    Choose Rich, plain stderr, or no console output and optionally a rotating file.
    Levels accept logging constants or level names. This sets the root level to
    the lowest selected level and replaces only handlers installed by this helper.
    Existing application handlers keep their own formatters and filters.
    """
    if console not in ("rich", "plain", "none"):
        raise ValueError(f"Invalid console mode: {console!r}")

    handlers: list[logging.Handler] = []
    detailed = _TaskFormatter("%(asctime)s | %(levelname)-8s | %(name)s - %(message)s")
    if console != "none":
        stream: logging.Handler
        if console == "rich":
            stream = RichHandler(rich_tracebacks=True)
            stream.setFormatter(_TaskFormatter("%(message)s"))
        else:
            stream = logging.StreamHandler()
            stream.setFormatter(detailed)
        stream.setLevel(console_level)
        handlers.append(stream)
    if log_file is not None:
        file = RotatingFileHandler(
            log_file, maxBytes=10 * 1024 * 1024, backupCount=3, encoding="utf-8", delay=True
        )
        file.setLevel(file_level)
        file.setFormatter(detailed)
        handlers.append(file)

    root = logging.getLogger()
    for previous in _managed_handlers():
        root.removeHandler(previous)
        previous.close()
    for handler in handlers:
        handler.addFilter(TaskContextFilter())
        setattr(handler, "_daglite_managed", True)
        root.addHandler(handler)
    if handlers:
        root.setLevel(min(handler.level for handler in handlers))


def _managed_handlers() -> list[logging.Handler]:
    return [
        handler
        for handler in logging.getLogger().handlers
        if getattr(handler, "_daglite_managed", False)
    ]


def _configure_lifecycle_logging(config: dict[str, Any] | None) -> None:
    """Honor explicit application setup before falling back to the CLI preset."""
    if config is None:
        if _managed_handlers():
            return
        with Path(__file__).with_name("logging.json").open(encoding="utf-8") as stream:
            preset: dict[str, Any] = json.load(stream)
        if os.environ.get("DAGLITE_DEBUG"):
            loggers = preset["loggers"]
            loggers["daglite"]["handlers"] = loggers["daglite.lifecycle"]["handlers"]
        config = preset
    logging.config.dictConfig(config)
