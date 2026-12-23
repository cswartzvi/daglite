"""Event system for coordinator-side plugin handlers."""

from __future__ import annotations

import logging
import os
import pickle
import time
from collections.abc import Sequence
from dataclasses import dataclass
from dataclasses import field
from queue import Empty
from queue import Queue
from threading import Event
from threading import Lock
from threading import Thread
from threading import current_thread
from threading import get_ident
from typing import Any, Callable, Hashable, Protocol
from uuid import UUID
from uuid import uuid4

from daglite.plugins._lifecycle import CatalogEvent
from daglite.plugins._lifecycle import TaskEvent
from daglite.plugins._lifecycle import build_event_manager

logger = logging.getLogger(__name__)


EVENT_QUEUE_SIZE = 1024


class _EventQueue(Protocol):
    def get_nowait(self) -> object: ...


@dataclass
class _EventSource:
    queue: _EventQueue
    closing: bool = False
    drained: Event = field(default_factory=Event)


class EventProcessor:
    """Dispatch local and worker notifications on a single coordinator thread."""

    def __init__(
        self,
        registry: EventRegistry,
        *,
        plugins: Sequence[tuple[str, object]] = (),
        max_pending: int = EVENT_QUEUE_SIZE,
    ) -> None:
        self._registry = registry
        self._observers = build_event_manager(plugins)
        # A process only needs the subscription flag. Observer instances stay here.
        self.has_task_observers = bool(self._observers.hook.task.get_hookimpls())
        self._local: Queue[PluginEvent | TaskEvent | CatalogEvent] = Queue(maxsize=max_pending)
        self._sources: dict[UUID, _EventSource] = {}
        self._lock = Lock()
        self._wake = Event()
        self._thread: Thread | None = None
        self._accepting = False

    def start(self) -> None:
        """Start consuming events before opening the queues to producers."""
        with self._lock:
            if self._thread is not None:
                return
            thread = Thread(target=self._run, daemon=True, name="DagliteEvents")
            thread.start()
            self._thread = thread
            self._accepting = True

    def dispatch(self, event: PluginEvent | TaskEvent | CatalogEvent) -> None:
        """Enqueue a notification from a producer in the coordinator process."""
        with self._lock:
            if not self._accepting:
                raise RuntimeError("Event processor is closed")
            self._local.put_nowait(event)
            self._wake.set()

    def add_source(self, queue: _EventQueue) -> UUID:
        """Attach an IPC queue from a running backend."""
        source_id = uuid4()
        with self._lock:
            if not self._accepting:
                raise RuntimeError("Event processor is closed")
            self._sources[source_id] = _EventSource(queue)
            self._wake.set()
        return source_id

    def remove_source(self, source_id: UUID) -> None:
        """Wait for a stopped backend's accepted events before releasing its IPC queue."""
        with self._lock:
            source = self._sources.get(source_id)
            if source is None:
                return
            self._reject_consumer_wait()
            source.closing = True
            self._wake.set()
        source.drained.wait()

    def stop(self) -> None:
        """Close submissions and wait for the consumer to finish accepted events."""
        with self._lock:
            thread = self._thread
            if thread is None:
                return
            self._reject_consumer_wait()
            self._accepting = False
            for source in self._sources.values():
                source.closing = True
            self._wake.set()
        thread.join()
        with self._lock:
            if self._thread is thread:
                self._thread = None

    def _reject_consumer_wait(self) -> None:
        if self._thread is current_thread():
            raise RuntimeError("An event handler cannot wait for the event consumer")

    def _run(self) -> None:
        try:
            while True:
                self._wake.clear()
                with self._lock:
                    sources = tuple(self._sources.items())
                    if not self._accepting and not sources and self._local.empty():
                        return

                received = self._consume_local()
                for source_id, source in sources:
                    if self._consume_source(source_id, source):
                        received = True

                if not received:
                    # IPC arrivals cannot signal the thread's local wake event.
                    self._wake.wait(timeout=0.01 if sources else None)
        finally:
            with self._lock:
                self._accepting = False
                for source in self._sources.values():
                    source.drained.set()
                self._sources.clear()

    def _consume_local(self) -> bool:
        try:
            event = self._local.get_nowait()
        except Empty:
            return False
        self._handle(event)
        return True

    def _consume_source(self, source_id: UUID, source: _EventSource) -> bool:
        with self._lock:
            # A queue can only be declared drained if producers had stopped before this read.
            closing = source.closing
        try:
            payload = source.queue.get_nowait()
        except Empty:
            if closing:
                self._detach(source_id, source)
            return False
        except (EOFError, OSError):
            logger.exception("Event transport closed before it drained")
            self._detach(source_id, source)
            return False

        if not isinstance(payload, bytes):
            logger.warning("Ignoring an invalid plugin event envelope")
            return True
        try:
            event = pickle.loads(payload)
        except Exception:
            logger.exception("Could not decode a plugin event")
        else:
            self._handle(event)
        return True

    def _detach(self, source_id: UUID, source: _EventSource) -> None:
        with self._lock:
            del self._sources[source_id]
            source.drained.set()

    def _handle(self, event: object) -> None:
        if (
            not isinstance(event, (PluginEvent, TaskEvent, CatalogEvent))
            or event.schema_version != 1
        ):
            logger.warning("Ignoring an invalid plugin event envelope")
            return
        try:
            if isinstance(event, TaskEvent):
                self._observers.hook.task(event=event)
            elif isinstance(event, CatalogEvent):
                self._observers.hook.catalog(event=event)
            else:
                self._registry.dispatch(event.type, event.data)
        except Exception:
            logger.exception("Could not dispatch a plugin event")


class EventRegistry:
    """
    Registry for coordinator-side event handlers.

    Plugins register handlers for specific event types, which are called when events are dispatched.
    """

    def __init__(self) -> None:
        self._lock = Lock()
        self._handlers: dict[Hashable, list[Callable[[Hashable, dict[str, Any]], None]]] = {}

    # NOTE: The methods should use `event_type` and `event_data` instead of `PluginEvent` to avoid
    # requiring plugins, plugin developers, from knowing about the `PluginEvent` class.

    def register(
        self, event_type: Hashable, handler: Callable[[Hashable, dict[str, Any]], None]
    ) -> None:
        """
        Registers a handler for event type.

        Multiple handlers can be registered for the same event type and will be called in the order
        they were registered.

        Args:
            event_type: Event type used to identify the event; must be hashable.
            handler: Callable that takes event type and data dict as arguments.
        """
        with self._lock:
            self._handlers.setdefault(event_type, []).append(handler)

    def dispatch(self, event_type: Hashable, event_data: dict[str, Any]) -> None:
        """
        Dispatch event to all registered handlers.

        Handlers are called synchronously. Errors are logged but don't prevent other handlers from
        running.

        Args:
            event_type: Event type to dispatch; must be hashable.
            event_data: Optional dict of event data to pass to handlers.
        """
        with self._lock:
            handlers = tuple(self._handlers.get(event_type, ()))
        for handler in handlers:
            try:
                handler(event_type, event_data or {})
            except Exception as e:
                logger.exception(f"Error in event handler for '{event_type}': {e}")


@dataclass(frozen=True)
class PluginEvent:
    """
    Represents an event sent from a worker to the coordinator.

    This class is used to encapsulate events sent from workers to the coordinator, and should be
    considered an **internal implementation detail**. Plugins should use the `EventRegistry` to
    register handlers and dispatch events, rather than creating `PluginEvent` instances directly.

    Attributes:
        type: Event type identifier; must be hashable.
        data: Arbitrary payload data.

    Examples:
        >>> event = PluginEvent(type="progress", data={"percent": 100})
        >>> event.type
        'progress'
        >>> event.data["percent"]
        100
    """

    type: Hashable
    data: dict[str, Any] = field(default_factory=dict)
    session_id: UUID | None = None
    task_id: UUID | None = None
    process_id: int = field(default_factory=os.getpid)
    thread_id: int = field(default_factory=get_ident)
    timestamp: float = field(default_factory=time.time)
    schema_version: int = 1
