"""Order session notifications and drain them on one coordinator thread."""

from __future__ import annotations

import logging
import pickle
from asyncio import CancelledError
from collections.abc import Callable
from collections.abc import Generator
from contextlib import ExitStack
from contextlib import contextmanager
from contextlib import suppress
from contextvars import Context
from dataclasses import dataclass
from dataclasses import field
from queue import Empty
from queue import SimpleQueue
from threading import Event
from threading import Lock
from threading import RLock
from threading import Thread
from threading import current_thread
from typing import TYPE_CHECKING, Any, Protocol
from uuid import UUID
from uuid import uuid4

if TYPE_CHECKING:
    from ctypes import c_bool

logger = logging.getLogger(__name__)

TRANSPORT_DIAGNOSTIC = "_daglite_transport_diagnostic"
_DELIVERY_ERRORS = (Exception, CancelledError, SystemExit)
# Worker payloads are always pickles, so the empty byte string is reserved.
_LOCAL_TICKET = b""


def _report_enqueue_failure() -> None:
    """Keep diagnostics out of the failing queue and out of the task outcome."""
    with suppress(*_DELIVERY_ERRORS):
        logger.exception("Could not enqueue notification", extra={TRANSPORT_DIAGNOSTIC: True})


class _ProcessQueue(Protocol):
    def put_nowait(self, payload: bytes, /) -> None: ...


@dataclass(frozen=True, slots=True)
class WorkerSender:
    """One serializable sender shared by all process pools in a session."""

    queue: _ProcessQueue
    failed: c_bool

    def send(self, message: object) -> None:
        """Skip serialization and IPC once the consumer can no longer receive messages."""
        try:
            if self.failed.value:
                return
            self.queue.put_nowait(pickle.dumps(message, protocol=pickle.HIGHEST_PROTOCOL))
        except _DELIVERY_ERRORS:
            _report_enqueue_failure()


class _SourceQueue(Protocol):
    def get_nowait(self) -> object: ...


@dataclass
class _Source:
    queue: _SourceQueue
    failed: c_bool
    closing: bool = False
    finished: Event = field(default_factory=Event)


class Transport:
    """
    Deliver accepted notifications in a single FIFO order.

    Local sessions use an in-memory queue. Starting a process pool switches
    subsequent submissions to a shared manager queue. Local objects stay in
    memory, with one ticket per object in that FIFO. An accepted process
    notification therefore precedes a local log emitted after its result.
    Producers wait for queue acceptance, never for delivery callbacks.
    """

    def __init__(self, deliver: Callable[[object], None], *, name: str = "DagliteEvents") -> None:
        self._deliver = deliver
        self._name = name
        self._local: SimpleQueue[object] = SimpleQueue()
        self._ticketed: SimpleQueue[object] | None = None
        self._sender: WorkerSender | None = None
        self._pool_lock = Lock()
        self._resources = ExitStack()
        self._sources: dict[UUID, _Source] = {}
        self._lock = RLock()
        self._wake = Event()
        self._thread: Thread | None = None
        self._accepting = False
        self._failure: str | None = None

    def start(self) -> None:
        """Start the consumer before opening the queues to producers."""
        with self._lock:
            if self._failure is not None:
                raise RuntimeError("Cannot restart a failed transport")
            if self._thread is not None:
                return
            # Free-threaded Python can otherwise inherit the active session.
            thread = Thread(target=Context().run, args=(self._run,), daemon=True, name=self._name)
            thread.start()
            self._thread = thread
            self._accepting = True

    def dispatch(self, message: object) -> None:
        """Enqueue a notification from a producer in the coordinator process."""
        if not self.try_dispatch(message) and self._failure is None:
            with suppress(*_DELIVERY_ERRORS):
                logger.error(
                    "Could not enqueue notification (Transport is closed)",
                    extra={TRANSPORT_DIAGNOSTIC: True},
                )

    def try_dispatch(self, message: object) -> bool:
        """Return False when a caller must handle its own message outside the session."""
        try:
            with self._lock:
                if not self._accepting:
                    return False
                sender = self._sender
                if sender is None or self._ticketed is None:
                    self._local.put_nowait(message)
                else:
                    # Serialize ticket insertion and payload reservation across
                    # local producers. Callbacks run outside this lock.
                    self._ticketed.put_nowait(message)
                    if not sender.failed.value:
                        try:
                            sender.queue.put_nowait(_LOCAL_TICKET)
                        except _DELIVERY_ERRORS:
                            # A separate reader connection can still drain earlier tickets.
                            sender.failed.value = True
                            self._wake.set()
                            raise
                self._wake.set()
        except _DELIVERY_ERRORS:
            _report_enqueue_failure()
        return True

    @contextmanager
    def worker_sender(self, mp_context: Any) -> Generator[WorkerSender, None, None]:
        """Attach a shared FIFO only after the first pool is successfully constructed."""
        with self._pool_lock:
            if self._sender is not None:
                yield self._sender
                return

            from ctypes import c_bool

            with ExitStack() as cleanup:
                manager = cleanup.enter_context(mp_context.Manager())
                queue = manager.Queue()
                # Only the coordinator writes this flag. A killed worker cannot
                # leave a lock held, as it could with multiprocessing.Event.
                sender = WorkerSender(queue, mp_context.RawValue(c_bool))
                yield sender
                # The consumer must never see a process source while new
                # local records can still enter the original queue.
                with self._lock:
                    self.add_source(queue, sender.failed)
                    self._sender = sender
                    self._ticketed = SimpleQueue()
                    self._resources = cleanup.pop_all()

    def add_source(self, queue: _SourceQueue, failed: c_bool) -> UUID | None:
        """Attach a queue, or disable forwarding for pools started after consumer failure."""
        with self._lock:
            if self._failure is not None and self._thread is not None:
                failed.value = True
                return None
            if not self._accepting:
                raise RuntimeError("Transport is closed")
            source_id = uuid4()
            self._sources[source_id] = _Source(queue, failed)
            self._wake.set()
        return source_id

    def remove_source(self, source_id: UUID) -> None:
        """Wait for a stopped backend's accepted messages before releasing its IPC queue."""
        with self._lock:
            source = self._sources.get(source_id)
            if source is None:
                return
            self.check_can_wait()
            source.closing = True
            self._wake.set()
        source.finished.wait()

    def stop(self) -> None:
        """Close submissions and wait for the consumer to finish accepted messages."""
        with self._lock:
            thread = self._thread
            if thread is None:
                return
            self.check_can_wait()
            self._accepting = False
            for source in self._sources.values():
                source.closing = True
            self._wake.set()
        thread.join()
        with self._lock:
            if self._thread is not thread:
                return
            self._thread = None
            self._ticketed = None
        with self._pool_lock:
            self._resources.close()
            self._sender = None
        if self._failure is not None:
            with suppress(*_DELIVERY_ERRORS):
                logger.error(
                    "Notification delivery is incomplete after consumer failure (%s)", self._failure
                )

    def check_can_wait(self) -> None:
        """Reject reentrant shutdown before the caller starts releasing resources."""
        if self._thread is current_thread():
            raise RuntimeError("A callback cannot wait for its own transport consumer")

    def _run(self) -> None:
        try:
            while True:
                self._wake.clear()
                with self._lock:
                    sources = tuple(self._sources.items())
                    if not self._accepting and not sources and self._local.empty():
                        return

                # During IPC the original local queue contains only pre-pool messages.
                if self._consume_local():
                    continue
                received = False
                for source_id, source in sources:
                    if self._consume_source(source_id, source):
                        received = True

                if not received:
                    # IPC arrivals cannot signal the thread's local wake event.
                    self._wake.wait(timeout=0.01 if sources else None)
        except BaseException as error:
            # This is the outer boundary of the background thread. Release shutdown
            # waiters and stop every producer before invoking application logging.
            with self._lock:
                self._accepting = False
                self._failure = type(error).__name__
                pending = tuple(self._sources.values())
                self._sources.clear()
            for source in pending:
                source.failed.value = True
                source.finished.set()
            with suppress(*_DELIVERY_ERRORS):
                logger.exception("Transport consumer stopped unexpectedly")

    def _consume_local(self) -> bool:
        try:
            message = self._local.get_nowait()
        except Empty:
            return False
        self._handle(message)
        return True

    def _consume_source(self, source_id: UUID, source: _Source) -> bool:
        with self._lock:
            # A queue can only be declared drained if producers had stopped before this read.
            closing = source.closing or source.failed.value
        try:
            payload = source.queue.get_nowait()
        except Empty:
            if closing:
                self._detach(source_id, source)
            return False
        except (EOFError, OSError):
            with self._lock:
                source.failed.value = True
            with suppress(*_DELIVERY_ERRORS):
                logger.exception("Worker transport closed before it drained")
            self._detach(source_id, source)
            return False

        if not isinstance(payload, bytes):
            with suppress(*_DELIVERY_ERRORS):
                logger.warning("Ignoring an invalid worker payload")
            return True
        if (
            payload == _LOCAL_TICKET
            and self._sender is not None
            and self._sender.queue is source.queue
            and self._ticketed is not None
        ):
            try:
                message = self._ticketed.get_nowait()
            except Empty:
                return True
            self._handle(message)
            return True
        try:
            message = pickle.loads(payload)
        except _DELIVERY_ERRORS:
            with suppress(*_DELIVERY_ERRORS):
                logger.exception("Could not decode a worker message")
        else:
            self._handle(message)
        return True

    def _detach(self, source_id: UUID, source: _Source) -> None:
        with self._lock:
            del self._sources[source_id]
            if self._sender is not None and self._sender.queue is source.queue:
                # The consumer drained the original local queue before reading IPC.
                # Resume locally with any payloads whose tickets could not be delivered.
                assert self._ticketed is not None
                self._local = self._ticketed
                self._ticketed = None
                self._wake.set()
            source.finished.set()

    def _handle(self, message: object) -> None:
        try:
            self._deliver(message)
        except _DELIVERY_ERRORS:
            # Diagnostics can reach the same application handler that just failed.
            with suppress(*_DELIVERY_ERRORS):
                logger.exception("Could not deliver a notification")
