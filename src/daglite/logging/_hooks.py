"""Task-side lifecycle hooks that can be reconstructed in process workers."""

import logging
from typing import Any

from daglite.logging.core import build_task_extra
from daglite.logging.core import format_duration
from daglite.plugins.hooks.markers import hook_impl
from daglite.plugins.reporters import EventReporter
from daglite.tasks import TaskMetadata


class TaskLifecycleHooks:
    """Emit task lifecycle events without installing logging handlers."""

    def __init__(self, name: str) -> None:
        self._logger = logging.getLogger(name)

    def to_config(self) -> dict[str, Any]:
        """Capture the logger name for the task hooks."""
        return {"name": self._logger.name}

    @classmethod
    def from_config(cls, config: dict[str, Any]) -> "TaskLifecycleHooks":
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
