"""Tests for serialized coordinator dispatch and notification draining."""

from __future__ import annotations

import logging
import pickle
from asyncio import CancelledError
from concurrent.futures import ThreadPoolExecutor
from queue import Queue
from threading import Event
from threading import get_ident
from unittest.mock import Mock
from uuid import uuid4

import pytest

from daglite.plugins import TaskEvent
from daglite.plugins import event
from daglite.plugins._events import EventProcessor
from daglite.plugins._events import WorkerTransport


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


def test_local_tasks_worker_tasks_and_logs_share_one_consumer() -> None:
    observer = _Observer()

    def receive_log(fields: dict) -> None:
        observer.received.append((fields["msg"], get_ident()))

    processor = EventProcessor(plugins=[("audit", observer)], log_receiver=receive_log)
    worker: Queue[bytes] = Queue()
    transport = WorkerTransport(worker)
    producer = get_ident()

    processor.start()
    try:
        source = processor.add_source(worker)
        for name in ("local-one", "local-two"):
            processor.dispatch(_task(name))
        transport.send_event(_task("worker-one"))
        transport.send_log({"msg": "worker-log"})
        transport.send_event(_task("worker-two"))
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
        "worker-log",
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

    processor = EventProcessor(
        plugins=[("blocking", BlockingObserver())], log_receiver=Mock(), max_pending=2
    )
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
    observer, receive_log = _Observer(), Mock()
    processor = EventProcessor(plugins=[("audit", observer)], log_receiver=receive_log)
    worker: Queue[object] = Queue()
    obsolete = _task("obsolete")
    object.__setattr__(obsolete, "schema_version", 2)
    processor.start()
    try:
        source = processor.add_source(worker)
        worker.put("not bytes")
        worker.put(b"invalid")
        worker.put(pickle.dumps({"msg": "not a log envelope"}))
        worker.put(pickle.dumps(obsolete))
        WorkerTransport(worker).send_event(_task("valid"))
        processor.remove_source(source)
    finally:
        processor.stop()
    assert [name for name, _ in observer.received] == ["valid"]
    receive_log.assert_not_called()
    assert "Could not decode a plugin event" in caplog.text
    assert "invalid plugin event envelope" in caplog.text


def test_worker_overflow_and_unpicklable_log_leave_accepted_event_intact(
    caplog: pytest.LogCaptureFixture,
) -> None:
    worker: Queue[bytes] = Queue(maxsize=1)
    transport = WorkerTransport(worker)
    transport.send_log({"callback": lambda: None})
    first = _task("first")
    transport.send_event(first)
    transport.send_event(_task("dropped"))
    assert pickle.loads(worker.get_nowait()) == first
    assert worker.empty()
    assert "Could not enqueue notification" in caplog.text
    assert "worker queue is full" in caplog.text


def test_disconnected_worker_does_not_prevent_other_sources_draining(
    caplog: pytest.LogCaptureFixture,
) -> None:
    observer = _Observer()
    processor = EventProcessor(plugins=[("audit", observer)], log_receiver=Mock())
    disconnected = Mock()
    disconnected.get_nowait.side_effect = EOFError
    worker: Queue[bytes] = Queue()
    processor.start()
    try:
        source = processor.add_source(disconnected)
        processor.add_source(worker)
        processor.remove_source(source)
        WorkerTransport(worker).send_event(_task("healthy"))
    finally:
        processor.stop()
    assert [name for name, _ in observer.received] == ["healthy"]
    assert "transport closed before it drained" in caplog.text


@pytest.mark.parametrize("failure", [OSError, CancelledError])
def test_replay_and_diagnostic_failures_do_not_abort_drain(
    monkeypatch: pytest.MonkeyPatch, failure: type[BaseException]
) -> None:
    observer = _Observer()
    receive_log = Mock(side_effect=failure("replay failed"))
    processor = EventProcessor(plugins=[("audit", observer)], log_receiver=receive_log)
    worker: Queue[bytes] = Queue()
    transport = WorkerTransport(worker)
    diagnostics = Mock(side_effect=failure("diagnostic failed"))
    monkeypatch.setattr(logging.getLogger("daglite.plugins._events"), "exception", diagnostics)
    processor.start()
    try:
        processor.add_source(worker)
        transport.send_log({"msg": "raises"})
        transport.send_event(_task("after"))
    finally:
        processor.stop()
    receive_log.assert_called_once_with({"msg": "raises"})
    diagnostics.assert_called_once()
    assert [name for name, _ in observer.received] == ["after"]
