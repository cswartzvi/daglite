"""
Logging plugin for cross-process/thread execution.

This module provides logging that works seamlessly across different execution backends
(threading, multiprocessing, distributed) by leveraging the event reporter system to
send log records from workers back to the coordinator/main process.
"""

import logging
import threading
from collections.abc import MutableMapping
from dataclasses import dataclass
from typing import Any
from uuid import UUID

from daglite._resolvers import resolve_task_metadata
from daglite.plugins.reporters import _TRANSPORT_DIAGNOSTIC
from daglite.plugins.reporters import EventReporter

LOGGER_EVENT = "daglite.logging"  # Event name for log records sent via reporter

DEFAULT_LOGGER_NAME_COORD = "daglite.lifecycle"  # Coordinator-side default logger
DEFAULT_LOGGER_NAME_TASKS = "daglite.tasks"  # Worker-side default logger

TASK_EXTRA_ID = "daglite_task_id"  # LogRecord extra field for task ID
TASK_EXTRA_NAME = "daglite_task_name"  # LogRecord extra field for task name
TASK_EXTRA_KEY = "daglite_task_key"  # LogRecord extra field for task key (name + map index)


def get_logger(name: str | None = None) -> logging.LoggerAdapter:
    """
    Get a logger instance that works across process/thread/machine boundaries.

    This is the main entry point into daglite logging for user code. It returns a standard
    Python `logging.LoggerAdapter` that automatically:
    - Injects task context (`daglite_task_name`, `daglite_task_id`, and `daglite_task_key`) into
      all log records
    - Uses the same standard logging configuration as other loggers.

    Args:
        name: Logger name for code organization. If None, uses "daglite.tasks". Typically use
            `__name__` for module-based naming. Note: Task context (daglite_task_name,
            daglite_task_id, daglite_task_key) is automatically added to log records
            regardless of logger name and can be used in formatters.

    Returns:
        A LoggerAdapter that adds the current task context.

    Examples:
        >>> from daglite import task
        >>> from daglite.logging import get_logger

        Simple usage - automatic task context in logs
        >>> @task
        ... def my_task(x):
        ...     logger = get_logger()  # Uses "daglite.tasks" logger
        ...     logger.info(f"Processing {x}")  # Output: "Node: my_task - ..."
        ...     return x * 2

        Module-based naming for code organization
        >>> @task
        ... def custom_logging(x):
        ...     logger = get_logger(__name__)  # Uses module name
        ...     logger.info(f"Custom log for {x}")  # Still has task_name in output
        ...     return x

        Configure logging with custom format
        >>> import logging
        >>> logging.basicConfig(
        ...     format="%(daglite_task_name)s [%(levelname)s] %(message)s", level=logging.INFO
        ... )
    """
    if name is None and resolve_task_metadata() is not None:
        name = DEFAULT_LOGGER_NAME_TASKS

    if name is None:
        name = DEFAULT_LOGGER_NAME_COORD

    return _TaskLoggerAdapter(logging.getLogger(name), {})


@dataclass(frozen=True)
class _WorkerLogLevels:
    root: int
    named: dict[str, tuple[int, bool]]
    disabled_through: int
    minimum: int


def _snapshot_worker_log_levels(minimum: int) -> _WorkerLogLevels:
    root = logging.getLogger()
    return _WorkerLogLevels(
        root=root.level,
        named={
            name: (logger.level, logger.disabled)
            for name, logger in root.manager.loggerDict.copy().items()
            if isinstance(logger, logging.Logger) and (logger.level or logger.disabled)
        },
        disabled_through=root.manager.disable,
        minimum=minimum,
    )


def _install_worker_log_forwarding(reporter: EventReporter, levels: _WorkerLogLevels) -> None:
    """Route process worker loggers to the coordinator from worker startup."""
    root = logging.getLogger()
    root.filters.clear()
    logging.basicConfig(
        level=levels.root, handlers=[_ReporterHandler(reporter, minimum=levels.minimum)], force=True
    )
    # A fork can inherit named file handlers and non-propagating loggers.
    for logger in root.manager.loggerDict.copy().values():
        if isinstance(logger, logging.Logger):
            logger.handlers.clear()
            logger.filters.clear()
            logger.setLevel(logging.NOTSET)
            logger.disabled = False
            logger.propagate = True
    for name, (level, disabled) in levels.named.items():
        logger = logging.getLogger(name)
        logger.setLevel(level)
        logger.disabled = disabled
    logging.disable(levels.disabled_through)


class _ReporterHandler(logging.Handler):
    """Send process worker log records through the event reporter."""

    def __init__(self, reporter: EventReporter, *, minimum: int = logging.NOTSET):
        """
        Initialize handler with event reporter.

        Args:
            reporter: PluginEvent reporter for sending logs to coordinator
            minimum: Minimum severity accepted by the coordinator's log receiver.
        """
        super().__init__()
        self._reporter = reporter
        self._minimum = minimum
        self._emitting = threading.local()

    def emit(self, record: logging.LogRecord) -> None:
        """
        Emit a log record by sending it via the reporter system.

        Args:
            record: Log record to emit
        """
        # Skip records that were already forwarded (re-emitted by coordinator)
        if getattr(record, "_daglite_already_forwarded", False):
            return

        if getattr(record, _TRANSPORT_DIAGNOSTIC, False):
            # Transport failures must escape the forwarding path that produced them.
            fallback = logging.lastResort
            if (
                fallback is not None
                and not isinstance(fallback, _ReporterHandler)
                and record.levelno >= fallback.level
            ):
                fallback.handle(record)
            return

        # IPC and record serialization can themselves produce log records.
        if record.levelno < self._minimum or getattr(self._emitting, "active", False):
            return

        self._emitting.active = True
        try:
            payload = {**_task_log_extra(), **vars(record)}
            payload["msg"] = record.getMessage()
            payload["args"] = ()
            if record.exc_info and not record.exc_text:
                payload["exc_text"] = logging.Formatter().formatException(record.exc_info)
            payload["exc_info"] = None
            self._reporter.report(LOGGER_EVENT, payload)
        except Exception:  # pragma: no cover
            self.handleError(record)
        finally:
            self._emitting.active = False


class _TaskLoggerAdapter(logging.LoggerAdapter):
    """
    Logger adapter that automatically injects task context into log records.

    The task context is automatically derived from the current execution context when available,
    requiring no manual setup from users.
    """

    def process(self, msg: Any, kwargs: MutableMapping[str, Any]) -> tuple[Any, dict[str, Any]]:
        """
        Process log call to inject task context.

        Injects ``daglite_task_id``, ``daglite_task_name``, and ``daglite_task_key`` into the log
        record's extra dict. When a :class:`TaskContext` is active (inside a task), values are
        derived automatically. Otherwise, safe empty defaults are set so formatters using
        ``%(daglite_task_key)s`` never crash. Callers can always override via explicit
        ``extra=build_task_extra(...)`` — ``setdefault`` ensures explicit values take priority.

        Args:
            msg: Log message
            kwargs: Keyword arguments from log call

        Returns:
            Tuple of (message, modified kwargs with task context)
        """
        kwargs["extra"] = {**_task_log_extra(), **(kwargs.get("extra") or {})}
        return msg, dict(kwargs)


def _task_log_extra() -> dict[str, str]:
    meta = resolve_task_metadata()
    if meta is None:
        return {TASK_EXTRA_ID: "", TASK_EXTRA_NAME: "", TASK_EXTRA_KEY: ""}

    return build_task_extra(meta.id, meta.name)


def build_task_extra(task_id: UUID, task_name: str) -> dict[str, str]:
    """Build task context dict for logging extra fields."""
    return {TASK_EXTRA_ID: str(task_id), TASK_EXTRA_NAME: task_name, TASK_EXTRA_KEY: task_name}


def format_duration(duration: float) -> str:
    """Format duration in seconds to human-readable string."""
    if duration < 1:
        return f"{duration * 1000:.0f} ms"
    elif duration < 60:
        return f"{duration:.2f} s"
    else:
        minutes = int(duration // 60)
        seconds = duration % 60
        return f"{minutes} min {seconds:.2f} s"
