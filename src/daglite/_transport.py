"""Serialize worker messages and drain each source in order on one coordinator thread."""

from __future__ import annotations

import logging
import pickle
from asyncio import CancelledError
from collections.abc import Callable
from collections.abc import Generator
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

if TYPE_CHECKING:
    from multiprocessing.managers import SyncManager

logger = logging.getLogger(__name__)

QUEUE_SIZE = 1024
TRANSPORT_DIAGNOSTIC = "_daglite_transport_diagnostic"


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


@dataclass(frozen=True, slots=True)
class WorkerSender:
    """One serializable sender per process backend, shared by all worker producers."""

    queue: _ProcessQueue

    def send(self, message: object) -> None:
        """Serialize before enqueueing so failures stay local to the worker."""
        try:
            self.queue.put_nowait(pickle.dumps(message, protocol=pickle.HIGHEST_PROTOCOL))
        except (Exception, CancelledError) as exc:
            _report_drop(exc, worker=True)


class _SourceQueue(Protocol):
    def get_nowait(self) -> object: ...


@dataclass
class _Source:
    queue: _SourceQueue
    closing: bool = False
    drained: Event = field(default_factory=Event)


class Transport:
    """
    Deliver accepted messages in producer order, interleaving independent sources.

    Local producers share an in-memory queue. Each process backend adds one
    bounded IPC queue. Only the consumer calls `deliver`, including during drain.
    """

    def __init__(self, deliver: Callable[[object], None], *, max_pending: int = QUEUE_SIZE) -> None:
        self._deliver = deliver
        self._max_pending = max_pending
        self._local: Queue[object] = Queue(maxsize=max_pending)
        self._sources: dict[UUID, _Source] = {}
        self._lock = Lock()
        self._wake = Event()
        self._thread: Thread | None = None
        self._accepting = False

    def start(self) -> None:
        """Start the consumer before opening the queues to producers."""
        with self._lock:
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
                if not self._accepting:
                    raise RuntimeError("Transport is closed")
                self._local.put_nowait(message)
                self._wake.set()
        except (Exception, CancelledError) as exc:
            _report_drop(exc, worker=False)

    @contextmanager
    def worker_sender(self, manager: SyncManager) -> Generator[WorkerSender, None, None]:
        """Keep one IPC source attached through worker shutdown and its final drain."""
        queue = manager.Queue(maxsize=self._max_pending)
        source_id = self.add_source(queue)
        try:
            yield WorkerSender(queue)
        finally:
            self.remove_source(source_id)

    def add_source(self, queue: _SourceQueue) -> UUID:
        """Attach an IPC queue from a running backend."""
        source_id = uuid4()
        with self._lock:
            if not self._accepting:
                raise RuntimeError("Transport is closed")
            self._sources[source_id] = _Source(queue)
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
        source.drained.wait()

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
            if self._thread is thread:
                self._thread = None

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
        finally:
            with self._lock:
                self._accepting = False
                for source in self._sources.values():
                    source.drained.set()
                self._sources.clear()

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
            with suppress(Exception, CancelledError):
                logger.exception("Worker transport closed before it drained")
            self._detach(source_id, source)
            return False

        if not isinstance(payload, bytes):
            with suppress(Exception, CancelledError):
                logger.warning("Ignoring an invalid worker payload")
            return True
        try:
            message = pickle.loads(payload)
        except (Exception, CancelledError):
            with suppress(Exception, CancelledError):
                logger.exception("Could not decode a worker message")
        else:
            self._handle(message)
        return True

    def _detach(self, source_id: UUID, source: _Source) -> None:
        with self._lock:
            del self._sources[source_id]
            source.drained.set()

    def _handle(self, message: object) -> None:
        try:
            self._deliver(message)
        except (Exception, CancelledError):
            # Diagnostics can reach the same application handler that just failed.
            with suppress(Exception, CancelledError):
                logger.exception("Could not deliver a notification")
