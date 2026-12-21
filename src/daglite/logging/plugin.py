import json
import logging
import logging.config
import os
from collections.abc import Hashable
from collections.abc import Iterable
from pathlib import Path
from typing import Any
from uuid import UUID

from daglite.logging.core import build_task_extra
from daglite.logging.core import format_duration
from daglite.logging.core import get_logger
from daglite.plugins.events import EventRegistry
from daglite.plugins.hooks.markers import hook_impl
from daglite.plugins.reporters import EventReporter
from daglite.tasks import TaskMetadata


class CentralizedLoggingPlugin:
    """
    Plugin that enables centralized logging via the reporter system.

    This plugin centralizes logs from out-of-process or distributed workers to the coordinator. On
    the worker side, log records are sent to the coordinator using the reporter system. On the
    coordinator side, log records are reconstructed and emitted through the standard logging
    framework.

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

    def __init__(self, name: str | None = None) -> None:
        self._logger = get_logger(name)

    def to_config(self) -> dict[str, Any]:
        """Capture the logger name for the task hooks."""
        return {"name": self._logger.logger.name}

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
            self._logger.info(f"Task '{metadata.name}' - Starting task using {backend} backend")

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
                f"in {format_duration(duration)}"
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
                f"{error_type}: {error}"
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
                f"{error_type}: {error}"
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
            if succeeded:
                self._logger.info(f"Task '{metadata.name}' - Retry succeeded on attempt {attempt}")
            else:
                self._logger.debug(f"Task '{metadata.name}' - Retry attempt {attempt} failed")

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
        name: Optional logger name to use (default: "daglite").
        level: Optional minimum log level to handle on coordinator side (default: INFO).
    """

    def __init__(
        self,
        name: str | None = None,
        level: int = logging.INFO,
        config: dict[str, Any] | None = None,
    ):
        super().__init__(level=level)
        self._logger = get_logger(name)

        # Set logger level to ensure debug messages aren't filtered out.
        self._logger.logger.setLevel(level)

        # Load logging config if not provided
        config = config if config is not None else self._load_default_config()
        self._apply_logging_config(config)

    @property
    def _config_path(self) -> Path:
        """Path to the default logging configuration file."""
        return Path(__file__).parent / "logging.json"

    def _load_default_config(self) -> dict[str, Any]:
        """
        Load default logging configuration from :attr:`_config_path`.

        If the `DAGLITE_DEBUG` environment variable is set (any truthy value), the base `daglite`
        logger is configured with the `file` handler so that internal debug logs (logs outside of
        `daglite.lifecycle` and `daglite.tasks`) are written to `run.log`. By default these are
        suppressed.
        """
        config_path = self._config_path
        if config_path.exists():
            with open(config_path) as f:
                config = json.load(f)
        else:  # pragma: no cover
            raise FileNotFoundError(f"Default logging configuration not found at {config_path}")

        if os.environ.get("DAGLITE_DEBUG"):
            loggers = config.get("loggers", {})
            if "daglite" in loggers and "daglite.lifecycle" in loggers:  # pragma: no branch
                loggers["daglite"]["handlers"] = loggers["daglite.lifecycle"]["handlers"]

        return config

    def _apply_logging_config(self, config: dict[str, Any]) -> None:
        """Apply logging configuration using dictConfig."""
        logging.config.dictConfig(config)

    def create_worker_plugin(self) -> _TaskLifecycleHooks:
        """Provide task lifecycle hooks while the coordinator owns logging configuration."""
        return _TaskLifecycleHooks(self._logger.logger.name)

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
