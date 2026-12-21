import logging
from collections.abc import Hashable
from collections.abc import Iterable
from typing import Any
from uuid import UUID

from daglite._instrument import format_duration
from daglite.logging.config import _configure_lifecycle_logging
from daglite.logging.core import build_task_extra
from daglite.plugins.events import EventRegistry
from daglite.plugins.hooks.markers import hook_impl
from daglite.plugins.reporters import EventReporter
from daglite.tasks import TaskMetadata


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


class _TaskLifecycleHooks:
    """Emit task lifecycle events without installing logging handlers."""

    def __init__(self, name: str) -> None:
        self._logger = logging.getLogger(name)

    def to_config(self) -> dict[str, Any]:
        """Capture the logger name for the task hooks."""
        return {"name": self._logger.name}

    @classmethod
    def from_config(cls, config: dict[str, Any]) -> "_TaskLifecycleHooks":
        """Create task hooks without configuring logging handlers."""
        return cls(**config)

    @hook_impl
    def before_node_execute(
        self,
        metadata: TaskMetadata,
        reporter: EventReporter | None,
    ) -> None:
        if reporter:
            data = {
                "node_id": metadata.id,
                "node_key": metadata.name,
                "backend_name": metadata.backend,
            }
            reporter.report("daglite-logging-node-start", data)
        else:
            backend = metadata.backend or "inline"
            self._logger.info(
                f"Task '{metadata.name}' - Starting task using {backend} backend",
                extra=build_task_extra(metadata.id, metadata.name),
            )

    @hook_impl
    def after_node_execute(
        self,
        metadata: TaskMetadata,
        result: Any,
        duration: float,
        reporter: EventReporter | None,
    ) -> None:
        if reporter:
            data = {
                "node_id": metadata.id,
                "node_key": metadata.name,
                "duration": duration,
            }
            reporter.report("daglite-logging-node-complete", data)
        else:
            self._logger.info(
                f"Task '{metadata.name}' - Completed task successfully "
                f"in {format_duration(duration)}",
                extra=build_task_extra(metadata.id, metadata.name),
            )

    @hook_impl
    def on_node_error(
        self,
        metadata: TaskMetadata,
        error: Exception,
        duration: float,
        reporter: EventReporter | None,
    ) -> None:
        if reporter:
            data = {
                "node_id": metadata.id,
                "node_key": metadata.name,
                "error": str(error),
                "error_type": type(error).__name__,
                "duration": duration,
            }
            reporter.report("daglite-logging-node-fail", data)
        else:
            error_type = type(error).__name__
            self._logger.error(
                f"Task '{metadata.name}' - Failed after {format_duration(duration)}: "
                f"{error_type}: {error}",
                extra=build_task_extra(metadata.id, metadata.name),
            )

    @hook_impl
    def before_node_retry(
        self,
        metadata: TaskMetadata,
        attempt: int,
        error: Exception,
        reporter: EventReporter | None,
    ) -> None:
        if reporter:
            data = {
                "node_id": metadata.id,
                "node_key": metadata.name,
                "attempt": attempt,
                "error": str(error),
                "error_type": type(error).__name__,
            }
            reporter.report("daglite-logging-node-retry", data)
        else:
            error_type = type(error).__name__
            self._logger.warning(
                f"Task '{metadata.name}' - Retrying after failure (attempt {attempt}): "
                f"{error_type}: {error}",
                extra=build_task_extra(metadata.id, metadata.name),
            )

    @hook_impl
    def after_node_retry(
        self,
        metadata: TaskMetadata,
        attempt: int,
        succeeded: bool,
        reporter: EventReporter | None,
    ) -> None:
        if reporter:
            data = {
                "node_id": metadata.id,
                "node_key": metadata.name,
                "attempt": attempt,
                "succeeded": succeeded,
            }
            reporter.report("daglite-logging-node-retry-result", data)
        else:
            extra = build_task_extra(metadata.id, metadata.name)
            if succeeded:
                self._logger.info(
                    f"Task '{metadata.name}' - Retry succeeded on attempt {attempt}", extra=extra
                )
            else:
                self._logger.debug(
                    f"Task '{metadata.name}' - Retry attempt {attempt} failed", extra=extra
                )

    @hook_impl
    def on_cache_hit(
        self,
        metadata: TaskMetadata,
        key: str,
        value: Any,
        reporter: EventReporter | None,
    ) -> None:
        if reporter is not None:
            reporter.report(
                "daglite-logging-node-cache-hit",
                {"node_id": metadata.id, "node_key": metadata.name, "key": key},
            )
        else:
            self._logger.info(
                f"Task '{metadata.name}' - Using cached result (key={key})",
                extra=build_task_extra(metadata.id, metadata.name),
            )


class LifecycleLoggingPlugin(CentralizedLoggingPlugin):
    """
    Plugin that logs session and task lifecycle events.

    Args:
        name: Optional logger name to use (default: "daglite.lifecycle").
        level: Optional minimum log level to handle on coordinator side (default: INFO).
        config: Explicit dictConfig settings. By default the plugin reuses handlers
            installed by configure_logging or loads the bundled CLI preset.
    """

    def __init__(
        self,
        name: str | None = None,
        level: int = logging.INFO,
        config: dict[str, Any] | None = None,
    ):
        super().__init__(level=level)
        self._logger = logging.getLogger(name if name is not None else "daglite.lifecycle")
        self._logger.setLevel(level)
        _configure_lifecycle_logging(config)

    def create_worker_plugin(self) -> _TaskLifecycleHooks:
        """Provide task lifecycle hooks while the coordinator owns logging configuration."""
        return _TaskLifecycleHooks(self._logger.name)

    def register_event_handlers(self, registry: EventRegistry) -> None:
        """Register event handlers for task lifecycle events."""
        registry.register("daglite-logging-node-start", self._handle_node_start)
        registry.register("daglite-logging-node-complete", self._handle_node_complete)
        registry.register("daglite-logging-node-fail", self._handle_node_fail)
        registry.register("daglite-logging-node-retry", self._handle_node_retry)
        registry.register("daglite-logging-node-retry-result", self._handle_node_retry_result)
        registry.register("daglite-logging-node-cache-hit", self._handle_node_cache_hit)

    # region Session hooks

    @hook_impl
    def before_session_start(self, session_id: UUID) -> None:
        self._logger.info(f"Starting session {session_id}")

    @hook_impl
    def after_session_end(self, session_id: UUID, duration: float) -> None:
        self._logger.info(f"Session {session_id} completed in {format_duration(duration)}")

    # region Event handlers

    def _handle_node_start(self, event_type: Hashable, event_data: dict[str, Any]) -> None:
        node_id = event_data["node_id"]
        node_key = event_data["node_key"]
        backend_name = event_data.get("backend_name") or "inline"
        self._logger.info(
            f"Task '{node_key}' - Starting task using {backend_name} backend",
            extra=build_task_extra(node_id, node_key),
        )

    def _handle_node_complete(self, event_type: Hashable, event_data: dict[str, Any]) -> None:
        node_id = event_data["node_id"]
        node_key = event_data["node_key"]
        duration = event_data.get("duration", 0)
        self._logger.info(
            f"Task '{node_key}' - Completed task successfully in {format_duration(duration)}",
            extra=build_task_extra(node_id, node_key),
        )

    def _handle_node_fail(self, event_type: Hashable, event_data: dict[str, Any]) -> None:
        node_id = event_data["node_id"]
        node_key = event_data["node_key"]
        error = event_data.get("error", "unknown error")
        error_type = event_data.get("error_type", "Exception")
        duration = event_data.get("duration", 0)
        self._logger.error(
            f"Task '{node_key}' - Failed after {format_duration(duration)}: {error_type}: {error}",
            extra=build_task_extra(node_id, node_key),
        )

    def _handle_node_retry(self, event_type: Hashable, event_data: dict[str, Any]) -> None:
        node_id = event_data["node_id"]
        node_key = event_data["node_key"]
        attempt = event_data["attempt"]
        error_type = event_data.get("error_type", "Exception")
        error = event_data.get("error", "unknown error")
        self._logger.warning(
            f"Task '{node_key}' - Retrying after failure (attempt {attempt}): "
            f"{error_type}: {error}",
            extra=build_task_extra(node_id, node_key),
        )

    def _handle_node_retry_result(self, event_type: Hashable, event_data: dict[str, Any]) -> None:
        node_id = event_data["node_id"]
        node_key = event_data["node_key"]
        attempt = event_data["attempt"]
        succeeded = event_data["succeeded"]
        extra = build_task_extra(node_id, node_key)
        if succeeded:
            self._logger.info(
                f"Task '{node_key}' - Retry succeeded on attempt {attempt}", extra=extra
            )
        else:
            self._logger.debug(f"Task '{node_key}' - Retry attempt {attempt} failed", extra=extra)

    def _handle_node_cache_hit(self, event_type: Hashable, event_data: dict[str, Any]) -> None:
        node_key = event_data["node_key"]
        self._logger.info(
            f"Task '{node_key}' - Using cached result (key={event_data['key']})",
            extra=build_task_extra(event_data["node_id"], node_key),
        )
