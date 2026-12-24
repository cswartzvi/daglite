"""Serialize worker messages and drain each source in order on one coordinator thread."""

from __future__ import annotations

import logging
import pickle
from asyncio import CancelledError
from collections.abc import Callable
from contextlib import suppress
from dataclasses import dataclass
from dataclasses import field
from queue import Empty
from queue import SimpleQueue
from threading import Event
from threading import Lock
from threading import Thread
from threading import current_thread
from typing import TYPE_CHECKING, Protocol
from uuid import UUID
from uuid import uuid4

if TYPE_CHECKING:
    from ctypes import c_bool

logger = logging.getLogger(__name__)

TRANSPORT_DIAGNOSTIC = "_daglite_transport_diagnostic"
_DELIVERY_ERRORS = (Exception, CancelledError, SystemExit)


def _report_enqueue_failure(*, worker: bool) -> None:
    """Keep diagnostics out of the failing queue and out of the task outcome."""
    extra = {TRANSPORT_DIAGNOSTIC: True} if worker else None
    with suppress(*_DELIVERY_ERRORS):
        logger.exception("Could not enqueue notification", extra=extra)


class _ProcessQueue(Protocol):
    def put_nowait(self, payload: bytes, /) -> None: ...


@dataclass(frozen=True, slots=True)
class WorkerSender:
    """One serializable sender per process backend, shared by all worker producers."""

    queue: _ProcessQueue
    failed: c_bool

    def send(self, message: object) -> None:
        """Skip serialization and IPC once the consumer can no longer receive messages."""
        try:
            if self.failed.value:
                return
            self.queue.put_nowait(pickle.dumps(message, protocol=pickle.HIGHEST_PROTOCOL))
        except _DELIVERY_ERRORS:
            _report_enqueue_failure(worker=True)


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
    Deliver accepted messages in producer order, interleaving independent sources.

    Local producers share an in-memory queue. Each process backend adds one
    IPC queue for logs and events. Both queues grow with the backlog so a
    slow handler never forces producers to wait for space or drop messages.
    Only the consumer calls `deliver`, including during drain.
    """

    def __init__(self, deliver: Callable[[object], None]) -> None:
        self._deliver = deliver
        self._local: SimpleQueue[object] = SimpleQueue()
        self._sources: dict[UUID, _Source] = {}
        self._lock = Lock()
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
            thread = Thread(target=self._run, daemon=True, name="DagliteEvents")
            thread.start()
            self._thread = thread
            self._accepting = True

    def dispatch(self, message: object) -> None:
        """Enqueue a notification from a producer in the coordinator process."""
        try:
            with self._lock:
                if self._failure is not None:
                    return
                if not self._accepting:
                    raise RuntimeError("Transport is closed")
                self._local.put_nowait(message)
                self._wake.set()
        except (Exception, CancelledError):
            _report_enqueue_failure(worker=False)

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

                received = self._consume_local()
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
            closing = source.closing
        try:
            payload = source.queue.get_nowait()
        except Empty:
            if closing:
                self._detach(source_id, source)
            return False
        except (EOFError, OSError):
            source.failed.value = True
            with suppress(*_DELIVERY_ERRORS):
                logger.exception("Worker transport closed before it drained")
            self._detach(source_id, source)
            return False

        if not isinstance(payload, bytes):
            with suppress(*_DELIVERY_ERRORS):
                logger.warning("Ignoring an invalid worker payload")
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
            source.finished.set()

    def _handle(self, message: object) -> None:
        try:
            self._deliver(message)
        except _DELIVERY_ERRORS:
            # Diagnostics can reach the same application handler that just failed.
            with suppress(*_DELIVERY_ERRORS):
                logger.exception("Could not deliver a notification")
