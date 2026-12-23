"""Tests for serialized coordinator dispatch and notification draining."""

from __future__ import annotations

import pickle
from concurrent.futures import ThreadPoolExecutor
from queue import Queue
from threading import Event
from threading import get_ident
from unittest.mock import Mock
from uuid import uuid4

import pytest

from daglite._transport import WorkerSender
from daglite.plugins import TaskEvent
from daglite.plugins import event
from daglite.plugins._events import EventProcessor


def _task(name: str) -> TaskEvent:
    return TaskEvent(
        session_id=uuid4(), task_id=uuid4(), name=name, backend="thread", phase="started"
    )


class _Observer:
    def __init__(self) -> None:
        self.received: list[tuple[str, int]] = []

    @event.task
    def record(self, event: TaskEvent) -> None:
        self.received.append((event.name, get_ident()))


def test_local_and_worker_events_share_one_consumer() -> None:
    observer = _Observer()

    processor = EventProcessor(plugins=[("audit", observer)])
    worker: Queue[bytes] = Queue()
    transport = WorkerSender(worker, "event")
    producer = get_ident()

    processor.start()
    try:
        source = processor.add_source(worker)
        for name in ("local-one", "local-two"):
            processor.dispatch(_task(name))
        transport.send(_task("worker-one"))
        transport.send(_task("worker-two"))
        processor.remove_source(source)
    finally:
        processor.stop()

    threads = {thread for _, thread in observer.received}
    assert len(threads) == 1
    assert producer not in threads
    names = [name for name, _ in observer.received]
    assert [name for name in names if name.startswith("local")] == ["local-one", "local-two"]
    assert [name for name in names if name.startswith("worker")] == [
        "worker-one",
        "worker-two",
    ]


def test_overflow_drops_new_events_and_waits_for_accepted_handlers(
    caplog: pytest.LogCaptureFixture,
) -> None:
    entered, release = Event(), Event()
    handled: list[str] = []

    class BlockingObserver:
        @event.task
        def handle(self, event: TaskEvent) -> None:
            if event.name == "0":
                entered.set()
                assert release.wait(timeout=5)
            handled.append(event.name)

    processor = EventProcessor(plugins=[("blocking", BlockingObserver())], max_pending=2)
    processor.start()
    with ThreadPoolExecutor(max_workers=1) as callers:
        try:
            processor.dispatch(_task("0"))
            assert entered.wait(timeout=5)
            for value in range(1, 20):
                processor.dispatch(_task(str(value)))

            stopped = callers.submit(processor.stop)
            with pytest.raises(TimeoutError):
                stopped.result(timeout=0.05)
            assert handled == []
        finally:
            release.set()
            processor.stop()

    assert handled == ["0", "1", "2"]
    assert "coordinator queue is full" in caplog.text


def test_invalid_worker_message_does_not_interrupt_dispatch(
    caplog: pytest.LogCaptureFixture,
) -> None:
    observer = _Observer()
    processor = EventProcessor(plugins=[("audit", observer)])
    worker: Queue[object] = Queue()
    obsolete = _task("obsolete")
    object.__setattr__(obsolete, "schema_version", 2)
    processor.start()
    try:
        source = processor.add_source(worker)
        worker.put("not bytes")
        worker.put(b"invalid")
        worker.put(pickle.dumps({"msg": "not an event"}))
        worker.put(pickle.dumps(obsolete))
        WorkerSender(worker, "event").send(_task("valid"))
        processor.remove_source(source)
    finally:
        processor.stop()
    assert [name for name, _ in observer.received] == ["valid"]
    assert "Could not decode a plugin event" in caplog.text
    assert "invalid plugin event envelope" in caplog.text


def test_worker_overflow_leaves_accepted_event_intact(
    caplog: pytest.LogCaptureFixture,
) -> None:
    worker: Queue[bytes] = Queue(maxsize=1)
    transport = WorkerSender(worker, "event")
    first = _task("first")
    transport.send(first)
    transport.send(_task("dropped"))
    assert pickle.loads(worker.get_nowait()) == first
    assert worker.empty()
    assert "Worker event queue is full" in caplog.text


def test_disconnected_worker_does_not_prevent_other_sources_draining(
    caplog: pytest.LogCaptureFixture,
) -> None:
    observer = _Observer()
    processor = EventProcessor(plugins=[("audit", observer)])
    disconnected = Mock()
    disconnected.get_nowait.side_effect = EOFError
    worker: Queue[bytes] = Queue()
    processor.start()
    try:
        source = processor.add_source(disconnected)
        processor.add_source(worker)
        processor.remove_source(source)
        WorkerSender(worker, "event").send(_task("healthy"))
    finally:
        processor.stop()
    assert [name for name, _ in observer.received] == ["healthy"]
    assert "transport closed before it drained" in caplog.text


def test_no_process_queue_without_subscribers() -> None:
    manager = Mock()
    with EventProcessor().worker_publisher(manager, uuid4()) as publisher:
        assert publisher is None
    manager.Queue.assert_not_called()
