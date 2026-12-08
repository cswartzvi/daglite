"""Event reporter implementations for different backend types."""

import abc
import logging
import pickle
from queue import Full
from typing import Any, Callable, Hashable, Protocol
from uuid import UUID

from typing_extensions import override

from daglite._resolvers import resolve_task_metadata
from daglite.plugins.events import PluginEvent

logger = logging.getLogger(__name__)
_TRANSPORT_DIAGNOSTIC = "_daglite_transport_diagnostic"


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

    @abc.abstractmethod
    def report(self, event_type: Hashable, event_data: dict[str, Any]) -> None:
        """
        Publish a notification for asynchronous delivery to coordinator handlers.

        Args:
            event_type: Type of event; must be hashable.
            event_data: Event data to send to coordinator. Treat values as read-only after
                publication. Process workers require a pickle-serializable type and payload.
        """
        ...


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
    """

    def __init__(self, callback: Callable[[PluginEvent], None], *, session_id: UUID | None = None):
        self._callback = callback
        self._session_id = session_id

    @property
    @override
    def is_direct(self) -> bool:
        return True

    @override
    def report(self, event_type: Hashable, event_data: dict[str, Any]) -> None:
        try:
            self._callback(_make_event(event_type, event_data, self._session_id))
        except Full:
            logger.warning("Dropping event %r because the coordinator queue is full", event_type)
        except Exception as e:
            logger.exception(f"Error reporting event {event_type}: {e}")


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
    """

    def __init__(self, queue: _ProcessQueue, *, session_id: UUID | None = None):
        self._queue = queue
        self._session_id = session_id

    @property
    @override
    def is_direct(self) -> bool:
        return False

    @override
    def report(self, event_type: Hashable, event_data: dict[str, Any]) -> None:
        try:
            event = _make_event(event_type, event_data, self._session_id)
            self._queue.put_nowait(pickle.dumps(event, protocol=pickle.HIGHEST_PROTOCOL))
        except Full:
            logger.warning(
                "Dropping event %r because the worker queue is full",
                event_type,
                extra={_TRANSPORT_DIAGNOSTIC: True},
            )
        except Exception as e:
            logger.exception(
                "Error reporting event %s: %s",
                event_type,
                e,
                extra={_TRANSPORT_DIAGNOSTIC: True},
            )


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
