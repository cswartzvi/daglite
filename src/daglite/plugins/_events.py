"""Deliver typed lifecycle events to subscribers on one coordinator thread."""

from __future__ import annotations

import logging
import pickle
from asyncio import CancelledError
from collections.abc import Callable
from collections.abc import Generator
from collections.abc import Sequence
from contextlib import contextmanager
from contextlib import suppress
from dataclasses import dataclass
from dataclasses import field
from queue import Empty
from queue import Full
from queue import Queue
from threading import Event
from threading import Lock
from threading import Thread
from threading import current_thread
from typing import TYPE_CHECKING, Protocol
from uuid import UUID
from uuid import uuid4

from daglite._transport import WorkerSender
from daglite.plugins._lifecycle import CatalogEvent
from daglite.plugins._lifecycle import TaskEvent
from daglite.plugins._lifecycle import build_event_manager

if TYPE_CHECKING:
    from multiprocessing.managers import SyncManager

logger = logging.getLogger(__name__)

EVENT_QUEUE_SIZE = 1024


@dataclass(frozen=True, slots=True)
class TaskPublisher:
    """Bind a session ID to its local or process queue only when tasks have observers."""

    session_id: UUID
    send: Callable[[TaskEvent], None]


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
        *,
        plugins: Sequence[tuple[str, object]] = (),
        max_pending: int = EVENT_QUEUE_SIZE,
    ) -> None:
        self._observers = build_event_manager(plugins)
        self.has_task_observers = bool(self._observers.hook.task.get_hookimpls())
        self._local: Queue[TaskEvent | CatalogEvent] = Queue(maxsize=max_pending)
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

    def dispatch(self, event: TaskEvent | CatalogEvent) -> None:
        """Enqueue a notification from a producer in the coordinator process."""
        try:
            with self._lock:
                if not self._accepting:
                    raise RuntimeError("Event processor is closed")
                self._local.put_nowait(event)
                self._wake.set()
        except (Exception, CancelledError) as exc:
            with suppress(Exception, CancelledError):
                if isinstance(exc, Full):
                    logger.warning("Dropping event because the coordinator queue is full")
                else:
                    logger.exception("Could not enqueue an event")

    @contextmanager
    def worker_publisher(
        self, manager: SyncManager, session_id: UUID
    ) -> Generator[TaskPublisher | None, None, None]:
        """Attach a process queue only for subscribed tasks and drain it after pool shutdown."""
        if not self.has_task_observers:
            yield None
            return

        queue = manager.Queue(maxsize=EVENT_QUEUE_SIZE)
        source_id = self.add_source(queue)
        try:
            yield TaskPublisher(session_id, WorkerSender(queue, "event").send)
        finally:
            self.remove_source(source_id)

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
            with suppress(Exception, CancelledError):
                logger.exception("Event transport closed before it drained")
            self._detach(source_id, source)
            return False

        if not isinstance(payload, bytes):
            with suppress(Exception, CancelledError):
                logger.warning("Ignoring an invalid plugin event envelope")
            return True
        try:
            event = pickle.loads(payload)
        except (Exception, CancelledError):
            with suppress(Exception, CancelledError):
                logger.exception("Could not decode a plugin event")
        else:
            self._handle(event)
        return True

    def _detach(self, source_id: UUID, source: _EventSource) -> None:
        with self._lock:
            del self._sources[source_id]
            source.drained.set()

    def _handle(self, event: object) -> None:
        try:
            if isinstance(event, TaskEvent) and event.schema_version == 1:
                self._observers.hook.task(event=event)
            elif isinstance(event, CatalogEvent) and event.schema_version == 1:
                self._observers.hook.catalog(event=event)
            else:
                logger.warning("Ignoring an invalid plugin event envelope")
        except (Exception, CancelledError):
            with suppress(Exception, CancelledError):
                logger.exception("Could not dispatch a notification")
