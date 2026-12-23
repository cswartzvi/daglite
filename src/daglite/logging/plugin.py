"""Logging plugins for the session coordinator."""

import logging
from collections.abc import Hashable
from typing import Any
from uuid import UUID

from daglite.logging._config import configure_lifecycle_logging
from daglite.logging._hooks import TaskLifecycleHooks
from daglite.logging._worker import CentralizedLoggingPlugin as CentralizedLoggingPlugin
from daglite.logging.core import build_task_extra
from daglite.logging.core import format_duration
from daglite.plugins.events import EventRegistry
from daglite.plugins.hooks.markers import hook_impl


class LifecycleLoggingPlugin(CentralizedLoggingPlugin):
    """
    Plugin that logs session and task lifecycle events.

    Args:
        name: Optional logger name to use (default: "daglite.lifecycle").
        level: Optional minimum log level to handle on coordinator side (default: INFO).
        config: Python dictConfig settings. Defaults to the bundled CLI preset.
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
        configure_lifecycle_logging(config)

    def create_worker_plugin(self) -> TaskLifecycleHooks:
        """Provide task lifecycle hooks while the coordinator owns logging configuration."""
        return TaskLifecycleHooks(self._logger.name)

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
