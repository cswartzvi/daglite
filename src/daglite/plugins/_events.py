"""Transport typed lifecycle events and process logs to one session consumer."""

from __future__ import annotations

import logging
import pickle
from asyncio import CancelledError
from collections.abc import Callable
from collections.abc import Sequence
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
from typing import Any, Protocol
from uuid import UUID
from uuid import uuid4

from daglite.plugins._lifecycle import CatalogEvent
from daglite.plugins._lifecycle import TaskEvent
from daglite.plugins._lifecycle import build_event_manager

logger = logging.getLogger(__name__)

EVENT_QUEUE_SIZE = 1024
TRANSPORT_DIAGNOSTIC = "_daglite_transport_diagnostic"


@dataclass(frozen=True, slots=True)
class TaskPublisher:
    """Bind a session ID to its local or process queue only when tasks have observers."""

    session_id: UUID
    send: Callable[[TaskEvent], None]


@dataclass(frozen=True, slots=True)
class _WorkerLog:
    """Sanitized record fields for private replay through Python logging."""

    fields: dict[str, Any]


def _report_drop(error: BaseException, *, worker: bool) -> None:
    """Keep diagnostics out of the failing queue and out of the task outcome."""
    extra = {TRANSPORT_DIAGNOSTIC: True} if worker else None
    with suppress(Exception, CancelledError):
        if isinstance(error, Full):
            queue = "worker" if worker else "coordinator"
            logger.warning("Dropping notification because the %s queue is full", queue, extra=extra)
        else:
            logger.exception("Could not enqueue notification", extra=extra)


class _ProcessQueue(Protocol):
    def put_nowait(self, payload: bytes, /) -> None: ...


class WorkerTransport:
    """Send lifecycle snapshots and ordinary log records over the same bounded IPC queue."""

    def __init__(self, queue: _ProcessQueue) -> None:
        self._queue = queue

    def send_log(self, fields: dict[str, Any]) -> None:
        """Forward a process log record to the coordinator's single log receiver."""
        self._send(_WorkerLog(fields))

    def send_event(self, event: TaskEvent | CatalogEvent) -> None:
        """Forward a typed lifecycle snapshot to coordinator subscribers."""
        self._send(event)

    def _send(self, message: TaskEvent | CatalogEvent | _WorkerLog) -> None:
        try:
            self._queue.put_nowait(pickle.dumps(message, protocol=pickle.HIGHEST_PROTOCOL))
        except (Exception, CancelledError) as exc:
            _report_drop(exc, worker=True)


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
        log_receiver: Callable[[dict[str, Any]], None],
        plugins: Sequence[tuple[str, object]] = (),
        max_pending: int = EVENT_QUEUE_SIZE,
    ) -> None:
        self._log_receiver = log_receiver
        self._observers = build_event_manager(plugins)
        # A process only needs the subscription flag. Observer instances stay here.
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
            _report_drop(exc, worker=False)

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
            if isinstance(event, _WorkerLog):
                self._log_receiver(event.fields)
            elif isinstance(event, TaskEvent) and event.schema_version == 1:
                self._observers.hook.task(event=event)
            elif isinstance(event, CatalogEvent) and event.schema_version == 1:
                self._observers.hook.catalog(event=event)
            else:
                logger.warning("Ignoring an invalid plugin event envelope")
        except (Exception, CancelledError):
            # A coordinator logging handler can fail during replay or diagnostics.
            with suppress(Exception, CancelledError):
                logger.exception("Could not dispatch a notification")
