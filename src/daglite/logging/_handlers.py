"""Capture local and process log records for ordered coordinator delivery."""

import logging
import threading
from collections.abc import Callable
from copy import copy
from dataclasses import dataclass
from typing import Any

from daglite._context import SessionContext
from daglite._transport import TRANSPORT_DIAGNOSTIC
from daglite.logging.core import TaskContextFilter


def _snapshot(record: logging.LogRecord) -> logging.LogRecord:
    """Freeze the formatted arguments and release traceback frames before queuing."""
    prepared = copy(record)
    prepared.msg = record.getMessage()
    prepared.args = ()
    if record.exc_info and not record.exc_text:
        prepared.exc_text = logging.Formatter().formatException(record.exc_info)
    prepared.exc_info = None
    return prepared


@dataclass(frozen=True, slots=True)
class LocalLog:
    """A coordinator-local record and destination, neither of which needs pickling."""

    target: logging.Handler
    record: logging.LogRecord


class SessionLogHandler(logging.Handler):
    """
    Route a Python handler through the active session's ordered log stream.

    Attach this wrapper in place of the target on a logger. Outside a session
    and during coordinator replay it delegates directly to the target. The
    application retains ownership of the target, its filters and formatter.
    """

    def __init__(self, target: logging.Handler) -> None:
        super().__init__()
        self.target = target
        self.addFilter(TaskContextFilter())

    def handle(self, record: logging.LogRecord) -> bool:
        """Leave locking to the target so its writes cannot block session producers."""
        filtered = self.filter(record)
        if not filtered:
            return False
        # Handler filters can replace the record starting with Python 3.12.
        self.emit(filtered if isinstance(filtered, logging.LogRecord) else record)
        return True

    def emit(self, record: logging.LogRecord) -> None:
        """Capture local output once and preserve the target's level threshold."""
        if record.levelno < self.target.level:
            return
        ctx = SessionContext.get()
        if ctx is not None and not getattr(record, TRANSPORT_DIAGNOSTIC, False):
            try:
                if ctx._transport.try_dispatch(LocalLog(self.target, _snapshot(record))):
                    return
            except Exception:
                self.handleError(record)
                return
        self.target.handle(record)


@dataclass(frozen=True, slots=True)
class WorkerLog:
    """Record fields prepared in a worker for replay through the original named logger."""

    fields: dict[str, Any]


@dataclass(frozen=True)
class WorkerLogLevels:
    root: int
    named: dict[str, tuple[int, bool]]
    disabled_through: int
    minimum: int


def install_worker_log_forwarding(
    send_log: Callable[[WorkerLog], None], levels: WorkerLogLevels
) -> None:
    """Route process worker loggers to the coordinator from worker startup."""
    root = logging.getLogger()
    root.filters.clear()
    logging.basicConfig(
        level=levels.root, handlers=[WorkerLogHandler(send_log, minimum=levels.minimum)], force=True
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


class WorkerLogHandler(logging.Handler):
    """Send process worker log records to the coordinator."""

    def __init__(
        self, send_log: Callable[[WorkerLog], None], *, minimum: int = logging.NOTSET
    ) -> None:
        super().__init__()
        self.addFilter(TaskContextFilter())
        self._send_log = send_log
        self._minimum = minimum
        self._emitting = threading.local()

    def emit(self, record: logging.LogRecord) -> None:
        """Render messages and exceptions before crossing the process boundary."""
        # Skip records that were already forwarded (re-emitted by coordinator)
        if getattr(record, "_daglite_already_forwarded", False):
            return

        if getattr(record, TRANSPORT_DIAGNOSTIC, False):
            # Transport failures must escape the forwarding path that produced them.
            fallback = logging.lastResort
            if (
                fallback is not None
                and not isinstance(fallback, WorkerLogHandler)
                and record.levelno >= fallback.level
            ):
                fallback.handle(record)
            return

        # IPC and record serialization can themselves produce log records.
        if record.levelno < self._minimum or getattr(self._emitting, "active", False):
            return

        self._emitting.active = True
        try:
            self._send_log(WorkerLog(vars(_snapshot(record))))
        except Exception:
            self.handleError(record)
        finally:
            self._emitting.active = False
