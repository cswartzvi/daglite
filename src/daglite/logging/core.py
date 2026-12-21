"""Task context and process worker log forwarding."""

import logging
import threading
from dataclasses import dataclass
from uuid import UUID

from daglite._resolvers import resolve_task_metadata
from daglite.plugins.reporters import _TRANSPORT_DIAGNOSTIC
from daglite.plugins.reporters import EventReporter

LOGGER_EVENT = "daglite.logging"  # Event name for log records sent via reporter

TASK_EXTRA_ID = "daglite_task_id"  # LogRecord extra field for task ID
TASK_EXTRA_NAME = "daglite_task_name"  # LogRecord extra field for task name
TASK_EXTRA_KEY = "daglite_task_key"  # LogRecord extra field for task key (name + map index)


class TaskContextFilter(logging.Filter):
    """
    Fill missing task fields on a log record before a handler formats or queues it.

    Attach to a handler in the emitting thread. Explicit fields and forwarded task
    metadata take precedence. Outside a task each missing field defaults to "".
    """

    def filter(self, record: logging.LogRecord) -> bool:
        """Enrich the record without suppressing it."""
        fields = vars(record)
        for key, value in _task_log_extra().items():
            fields.setdefault(key, value)
        return True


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
