"""Event reporter implementations for different backend types."""

from __future__ import annotations

import abc
import logging
import pickle
from asyncio import CancelledError
from collections.abc import Generator
from contextlib import contextmanager
from contextlib import suppress
from queue import Full
from typing import Any, Callable, Hashable, Protocol
from uuid import UUID

from typing_extensions import override

from daglite._resolvers import resolve_task_metadata
from daglite.plugins._lifecycle import TaskEvent
from daglite.plugins.events import PluginEvent

logger = logging.getLogger(__name__)
TRANSPORT_DIAGNOSTIC = "_daglite_transport_diagnostic"


class EventReporter(abc.ABC):
    """Protocol for worker → coordinator communication."""

    @property
    @abc.abstractmethod
    def is_direct(self) -> bool:
        """
        Indicates whether this reporter sends events directly via function calls.

        Non-direct reporters require serialization and IPC, while direct reporters can call
        coordinator callbacks directly (e.g., in the same process or thread).

        Returns:
            True if this reporter sends events directly, False if it uses IPC/serialization.
        """
        ...

    _session_id: UUID | None = None
    task_session_id: UUID | None = None
    """Session accepting task events, or None when there are no subscribers."""

    def report(self, event_type: Hashable, event_data: dict[str, Any]) -> None:
        """Publish a legacy topic for asynchronous delivery to coordinator handlers."""
        with self._reporting(event_type):
            self._send(_make_event(event_type, event_data, self._session_id))

    def report_task(self, event: TaskEvent) -> None:
        """Enqueue a task snapshot on the same transport as process log records."""
        with self._reporting(event.phase):
            self._send(event)

    def _send(self, event: PluginEvent | TaskEvent) -> None:
        raise NotImplementedError

    @contextmanager
    def _reporting(self, event_type: Hashable) -> Generator[None, None, None]:
        """A broken transport or diagnostic handler must never change a task outcome."""
        try:
            yield
        except (Exception, CancelledError) as exc:
            extra = None if self.is_direct else {TRANSPORT_DIAGNOSTIC: True}
            with suppress(Exception, CancelledError):
                if isinstance(exc, Full):
                    queue = "coordinator" if self.is_direct else "worker"
                    logger.warning(
                        "Dropping event %r because the %s queue is full",
                        event_type,
                        queue,
                        extra=extra,
                    )
                else:
                    logger.exception("Error reporting event %s: %s", event_type, exc, extra=extra)


def _make_event(
    event_type: Hashable, event_data: dict[str, Any], session_id: UUID | None
) -> PluginEvent:
    hash(event_type)
    metadata = resolve_task_metadata()
    return PluginEvent(
        type=event_type,
        data=dict(event_data),
        session_id=session_id,
        task_id=metadata.id if metadata is not None else None,
    )


class DirectEventReporter(EventReporter):
    """
    Direct function call reporter for Inline and threaded execution.

    No serialization is needed in the coordinator process. The session supplies a
    thread-safe callback that enqueues events for the dispatcher.

    Args:
        callback: Function that enqueues an event.
        session_id: Identifier for the originating session.
        task_events: Whether the coordinator has any task subscribers.
    """

    def __init__(
        self,
        callback: Callable[[PluginEvent | TaskEvent], None],
        *,
        session_id: UUID | None = None,
        task_events: bool = False,
    ):
        self._callback = callback
        self._session_id = session_id
        self.task_session_id = session_id if task_events else None

    @property
    @override
    def is_direct(self) -> bool:
        return True

    @override
    def _send(self, event: PluginEvent | TaskEvent) -> None:
        self._callback(event)


class _ProcessQueue(Protocol):
    def put_nowait(self, payload: bytes, /) -> None: ...


class ProcessEventReporter(EventReporter):
    """
    Queue-based reporter for ProcessPoolBackend.

    The publisher serializes each event before sending it to the local queue server.
    Both serialization errors and queue overflow are reported at the call site.

    Args:
        queue: Bounded queue for IPC with the coordinator.
        session_id: Identifier for the originating session.
        task_events: Whether the coordinator has any task subscribers.
    """

    def __init__(
        self, queue: _ProcessQueue, *, session_id: UUID | None = None, task_events: bool = False
    ):
        self._queue = queue
        self._session_id = session_id
        self.task_session_id = session_id if task_events else None

    @property
    @override
    def is_direct(self) -> bool:
        return False

    @override
    def _send(self, event: PluginEvent | TaskEvent) -> None:
        self._queue.put_nowait(pickle.dumps(event, protocol=pickle.HIGHEST_PROTOCOL))


class RemoteEventReporter(EventReporter):  # pragma: no cover
    """
    Network-based reporter for distributed backends.

    Sends events via HTTP/gRPC to coordinator.

    Args:
        endpoint: Network endpoint (e.g., URL) of coordinator's event receiver
    """

    # TODO: Initialize HTTP session or gRPC stub

    def __init__(self, endpoint: str):
        self._endpoint = endpoint

    @property
    @override
    def is_direct(self) -> bool:
        return False

    @override
    def report(self, event_type: Hashable, event_data: dict[str, Any]) -> None:
        raise NotImplementedError("RemoteReporter not yet implemented")
