"""Logging plugins for the session coordinator."""

import logging
from asyncio import CancelledError
from contextlib import suppress
from typing import Any
from uuid import UUID

from daglite.logging._config import configure_logging
from daglite.logging.core import build_task_extra
from daglite.logging.core import format_duration
from daglite.plugins import TaskEvent
from daglite.plugins import event
from daglite.plugins import hook

logger = logging.getLogger(__name__)

_TERMINAL_MESSAGES = {
    "completed": "Completed task successfully",
    "failed": "Failed",
    "cancelled": "Cancelled",
    "closed": "Closed early",
}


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


class LifecycleLoggingPlugin(CentralizedLoggingPlugin):
    """
    Plugin that logs session and task lifecycle events.

    Args:
        name: Optional logger name to use (default: "daglite.lifecycle").
        level: Minimum level for lifecycle messages and forwarded worker logs.
        config: Optional Python dictConfig settings applied at session setup.
            By default, the application owns logging configuration.
    """

    def __init__(
        self,
        name: str | None = None,
        level: int = logging.INFO,
        config: dict[str, Any] | None = None,
    ):
        super().__init__(level=level)
        self._logger = logging.getLogger(name if name is not None else "daglite.lifecycle")
        self._config = config

    def _configure(self) -> None:
        """Apply an explicitly supplied configuration before worker levels are captured."""
        if self._config is not None:
            # Support incremental configs without silencing another plugin on this logger.
            if self._logger.getEffectiveLevel() > self._level:
                self._logger.setLevel(self._level)
            configure_logging(self._config)

    def _log_session(self, message: str) -> None:
        """Keep reporting failures out of the synchronous session hooks."""
        if logging.INFO < self._level:
            return
        try:
            self._logger.info(message)
        except (Exception, CancelledError, SystemExit):
            with suppress(Exception, CancelledError, SystemExit):
                logger.exception("Could not log session boundary")

    @hook.before_session_start
    def before_session_start(self, session_id: UUID) -> None:
        """Log the start of the session."""
        self._log_session(f"Starting session {session_id}")

    @hook.after_session_end
    def after_session_end(self, session_id: UUID, duration: float) -> None:
        """Log the session duration after accepted notifications have drained."""
        self._log_session(f"Session {session_id} ended after {format_duration(duration)}")

    @event.task
    def log_task(self, event: TaskEvent) -> None:
        """Log a task transition on the coordinator with its original task context."""
        level = logging.INFO
        match event.phase:
            case "started":
                message = f"Starting task using {event.backend} backend"
            case "retrying":
                level = logging.WARNING
                message = f"Retrying after failure (attempt {event.attempt})"
            case "retry_finished":
                if event.succeeded:
                    message = f"Retry succeeded on attempt {event.attempt}"
                else:
                    level = logging.DEBUG
                    message = f"Retry attempt {event.attempt} failed"
            case "cache_hit":
                message = "Using cached result"
            case _:
                message = _TERMINAL_MESSAGES[event.phase]
                if event.phase == "failed":
                    level = logging.ERROR
                if event.duration is not None:
                    preposition = "in" if event.phase == "completed" else "after"
                    message += f" {preposition} {format_duration(event.duration)}"

        if level < self._level or not self._logger.isEnabledFor(level):
            return
        if event.failure_stage is not None:
            message += f" ({event.failure_stage})"
        if event.error_type is not None:
            message += f": {event.error_type}"
        path, line, function, _ = self._logger.findCaller()
        record = self._logger.makeRecord(
            self._logger.name,
            level,
            path,
            line,
            f"Task '{event.name}' - {message}",
            (),
            None,
            func=function,
            extra=build_task_extra(event.task_id, event.name),
        )
        # Timestamp the transition, even if the coordinator processes it much later.
        record.relativeCreated += (event.timestamp - record.created) * 1000
        record.created = event.timestamp
        record.msecs = int(event.timestamp * 1000) % 1000
        self._logger.handle(record)
