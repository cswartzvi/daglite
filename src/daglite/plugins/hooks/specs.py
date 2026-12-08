"""Hook specifications for daglite execution lifecycle events."""

from typing import Any
from uuid import UUID

from daglite.plugins.hooks.markers import hook_spec
from daglite.plugins.reporters import EventReporter
from daglite.tasks import TaskMetadata


class SessionLifecycleSpecs:
    """Hook specifications for session and workflow lifecycle events."""

    @hook_spec
    def before_session_start(
        self,
        session_id: UUID,
    ) -> None:
        """
        Called when a session or workflow begins.

        Args:
            session_id: Unique identifier for this session.
        """

    @hook_spec
    def after_session_end(
        self,
        session_id: UUID,
        duration: float,
    ) -> None:
        """
        Called after backends have stopped and accepted notifications have been dispatched.

        Args:
            session_id: Unique identifier for this session.
            duration: Total wall-clock time in seconds.
        """


class WorkerSideNodeSpecs:
    """Hook specifications for node-level execution events on the **backend worker**."""

    @hook_spec
    def before_node_execute(self, metadata: TaskMetadata, reporter: EventReporter | None) -> None:
        """
        Called before a node begins execution.

        Args:
            metadata: Metadata for the node to be executed.
            reporter: Optional event reporter for this execution context.
        """

    @hook_spec
    def after_node_execute(
        self,
        metadata: TaskMetadata,
        result: Any,
        duration: float,
        reporter: EventReporter | None,
    ) -> None:
        """
        Called after a node completes execution successfully.

        Args:
            metadata: Metadata for the executed node.
            result: Result produced by the node execution.
            duration: Time taken to execute in seconds.
            reporter: Optional event reporter for this execution context.
        """

    @hook_spec
    def on_node_error(
        self,
        metadata: TaskMetadata,
        error: Exception,
        duration: float,
        reporter: EventReporter | None,
    ) -> None:
        """
        Called when a node execution fails.

        Args:
            metadata: Metadata for the executed node.
            error: The exception that was raised.
            duration: Time taken before failure in seconds.
            reporter: Optional event reporter for this execution context.
        """

    @hook_spec
    def node_iteration(
        self,
        metadata: TaskMetadata,
        index: int,
        reporter: EventReporter | None,
    ) -> None:
        """
        Called each time a generator task yields an item.

        Args:
            metadata: Metadata for the streaming task.
            index: Zero-based index of the yielded item.
            reporter: Optional event reporter for this execution context.
        """

    @hook_spec
    def before_node_retry(
        self,
        metadata: TaskMetadata,
        attempt: int,
        error: Exception,
        reporter: EventReporter | None,
    ) -> None:
        """
        Called before retrying a failed node execution.

        Args:
            metadata: Metadata for the node to be retried.
            attempt: Retry number (1-indexed, so attempt=1 is the first retry).
            error: The exception that caused the previous attempt to fail.
            reporter: Optional event reporter for this execution context.
        """

    @hook_spec
    def after_node_retry(
        self,
        metadata: TaskMetadata,
        attempt: int,
        succeeded: bool,
        reporter: EventReporter | None,
    ) -> None:
        """
        Called after a retry attempt completes.

        Args:
            metadata: Metadata for the retried node.
            attempt: Retry number (1-indexed).
            succeeded: True if this retry attempt succeeded, False if it failed.
            reporter: Optional event reporter for this execution context.
        """

    @hook_spec
    def on_cache_hit(
        self,
        metadata: TaskMetadata,
        key: str,
        value: Any,
        reporter: EventReporter | None,
    ) -> None:
        """
        Called when a cached result is used instead of executing the node.

        Args:
            metadata: Metadata for the node.
            key: Cache key that was looked up.
            value: Cached result that was returned.
            reporter: Optional event reporter.
        """
