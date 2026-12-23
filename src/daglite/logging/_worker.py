"""Process worker log forwarding and coordinator replay."""

from __future__ import annotations

import logging
import pickle
import threading
from asyncio import CancelledError
from collections.abc import Callable
from collections.abc import Generator
from collections.abc import Iterable
from contextlib import contextmanager
from contextlib import suppress
from contextvars import Context
from dataclasses import dataclass
from logging.handlers import QueueListener
from queue import Empty
from queue import Full
from queue import Queue
from typing import TYPE_CHECKING, Any

from typing_extensions import override

from daglite._transport import TRANSPORT_DIAGNOSTIC
from daglite._transport import WorkerSender
from daglite.logging.core import TaskContextFilter

if TYPE_CHECKING:
    from multiprocessing.managers import SyncManager


logger = logging.getLogger(__name__)
LOG_QUEUE_SIZE = 1024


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


def _minimum_log_level(plugins: Iterable[object]) -> int:
    levels = (plugin._level for plugin in plugins if isinstance(plugin, CentralizedLoggingPlugin))
    return min(levels, default=logging.NOTSET)


def replay_worker_log(fields: dict[str, Any], *, minimum: int = logging.NOTSET) -> None:
    """Replay one record through the coordinator's current logger and handlers."""
    record = logging.makeLogRecord(fields)
    target = logging.getLogger(record.name)
    if record.levelno >= minimum and target.isEnabledFor(record.levelno):
        record._daglite_already_forwarded = True  # type: ignore[attr-defined]
        target.handle(record)


@dataclass(frozen=True)
class WorkerLogLevels:
    root: int
    named: dict[str, tuple[int, bool]]
    disabled_through: int
    minimum: int


def snapshot_worker_log_levels(plugins: Iterable[object]) -> WorkerLogLevels:
    """Capture logger settings and the coordinator threshold for process workers."""
    minimum = _minimum_log_level(plugins)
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


@dataclass(frozen=True)
class WorkerLogging:
    """Only the queue sender and logger levels cross the process boundary."""

    sender: WorkerSender
    levels: WorkerLogLevels

    def install(self) -> None:
        """Forward process logs from startup, including during plugin reconstruction."""
        levels = self.levels
        root = logging.getLogger()
        root.filters.clear()
        logging.basicConfig(
            level=levels.root,
            handlers=[WorkerLogHandler(self.sender.send, minimum=levels.minimum)],
            force=True,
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


@contextmanager
def setup_worker_logging(
    manager: SyncManager, plugins: Iterable[object]
) -> Generator[WorkerLogging, None, None]:
    """Run one listener for this pool until its last accepted log record has been replayed."""
    levels = snapshot_worker_log_levels(plugins)
    queue = manager.Queue(maxsize=LOG_QUEUE_SIZE)
    listener = _LogListener(queue, levels.minimum)
    # A pool can start inside a task on a build where threads inherit context variables.
    Context().run(listener.start)
    try:
        yield WorkerLogging(WorkerSender(queue, "log"), levels)
    finally:
        listener.stop()


class _LogListener(QueueListener):
    """Replay through the original named logger, isolating failures per record."""

    def __init__(self, queue: Queue[bytes | None], minimum: int) -> None:
        super().__init__(queue)
        self._messages = queue
        self._minimum = minimum

    @override
    def handle(self, record: object) -> None:
        try:
            if not isinstance(record, bytes):
                raise TypeError("Expected serialized worker log fields")
            fields = pickle.loads(record)
            if not isinstance(fields, dict):
                raise TypeError("Expected a dictionary of worker log fields")
            replay_worker_log(fields, minimum=self._minimum)
        except (Exception, CancelledError):
            # A coordinator logging handler can fail during replay and again on diagnostics.
            with suppress(Exception, CancelledError):
                logger.exception("Could not replay a worker log record")

    @override
    def enqueue_sentinel(self) -> None:
        # QueueListener.stop normally uses put_nowait. A full queue still needs draining.
        while self._thread is not None and self._thread.is_alive():
            try:
                self._messages.put(None, timeout=0.1)
                return
            except Full:
                continue
            except (EOFError, OSError):
                return

    @override
    def dequeue(self, block: bool) -> Any:
        try:
            return self._messages.get(block)
        except (EOFError, OSError) as exc:
            with suppress(Exception, CancelledError):
                logger.exception("Worker log queue closed before it drained")
            # QueueListener terminates its monitoring loop on Empty.
            raise Empty from exc


class WorkerLogHandler(logging.Handler):
    """Send process worker log records to the coordinator."""

    def __init__(
        self, send_log: Callable[[dict[str, Any]], None], *, minimum: int = logging.NOTSET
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
            payload = vars(record).copy()
            payload["msg"] = record.getMessage()
            payload["args"] = ()
            if record.exc_info and not record.exc_text:
                payload["exc_text"] = logging.Formatter().formatException(record.exc_info)
            payload["exc_info"] = None
            self._send_log(payload)
        except Exception:
            self.handleError(record)
        finally:
            self._emitting.active = False
