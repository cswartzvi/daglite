"""Process worker log forwarding and coordinator replay."""

import logging
import threading
from collections.abc import Hashable
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any

from daglite.logging.core import LOGGER_EVENT
from daglite.logging.core import TaskContextFilter
from daglite.plugins.events import EventRegistry
from daglite.plugins.reporters import TRANSPORT_DIAGNOSTIC
from daglite.plugins.reporters import EventReporter


class CentralizedLoggingPlugin:
    """
    Set a minimum level for process worker log forwarding.

    Sessions already forward worker logs. When multiple logging plugins are
    registered, the lowest requested level applies to the shared receiver.

    Args:
        level: Minimum log level to handle on coordinator side (default: WARNING).
    """

    def __init__(self, level: int = logging.WARNING):
        self._level = level

    def _handle_log_event(self, event_type: Hashable, event_data: dict[str, Any]) -> None:
        """Replay one worker record through the coordinator's logging configuration."""
        record = logging.makeLogRecord(event_data)
        logger = logging.getLogger(record.name)
        if record.levelno >= self._level and logger.isEnabledFor(record.levelno):
            record._daglite_already_forwarded = True  # type: ignore[attr-defined]
            logger.handle(record)


def _worker_log_receiver(plugins: Iterable[object]) -> CentralizedLoggingPlugin:
    """Select one log receiver, honoring the lowest requested plugin threshold."""
    receivers = (plugin for plugin in plugins if isinstance(plugin, CentralizedLoggingPlugin))
    receiver = min(receivers, key=lambda plugin: plugin._level, default=None)
    return receiver if receiver is not None else CentralizedLoggingPlugin(level=logging.NOTSET)


def register_worker_log_receiver(registry: EventRegistry, plugins: Iterable[object]) -> None:
    """Register one receiver at the lowest configured threshold."""
    registry.register(LOGGER_EVENT, _worker_log_receiver(plugins)._handle_log_event)


@dataclass(frozen=True)
class WorkerLogLevels:
    root: int
    named: dict[str, tuple[int, bool]]
    disabled_through: int
    minimum: int


def snapshot_worker_log_levels(plugins: Iterable[object]) -> WorkerLogLevels:
    """Capture logger settings and the coordinator threshold for process workers."""
    minimum = _worker_log_receiver(plugins)._level
    root = logging.getLogger()
    return WorkerLogLevels(
        root=root.level,
        named={
            name: (logger.level, logger.disabled)
            for name, logger in root.manager.loggerDict.copy().items()
            if isinstance(logger, logging.Logger) and (logger.level or logger.disabled)
        },
        disabled_through=root.manager.disable,
        minimum=minimum,
    )


def install_worker_log_forwarding(reporter: EventReporter, levels: WorkerLogLevels) -> None:
    """Route process worker loggers to the coordinator from worker startup."""
    root = logging.getLogger()
    root.filters.clear()
    logging.basicConfig(
        level=levels.root, handlers=[ReporterHandler(reporter, minimum=levels.minimum)], force=True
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


class ReporterHandler(logging.Handler):
    """Send process worker log records through the event reporter."""

    def __init__(self, reporter: EventReporter, *, minimum: int = logging.NOTSET):
        """
        Initialize handler with event reporter.

        Args:
            reporter: PluginEvent reporter for sending logs to coordinator
            minimum: Minimum severity accepted by the coordinator's log receiver.
        """
        super().__init__()
        self.addFilter(TaskContextFilter())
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

        if getattr(record, TRANSPORT_DIAGNOSTIC, False):
            # Transport failures must escape the forwarding path that produced them.
            fallback = logging.lastResort
            if (
                fallback is not None
                and not isinstance(fallback, ReporterHandler)
                and record.levelno >= fallback.level
            ):
                fallback.handle(record)
            return

        # IPC and record serialization can themselves produce log records.
        if record.levelno < self._minimum or getattr(self._emitting, "active", False):
            return

        self._emitting.active = True
        try:
            payload = vars(record).copy()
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
