"""Ordering of process-worker logs and task lifecycle events on the coordinator."""

from __future__ import annotations

import logging
from concurrent.futures import Future
from ctypes import c_bool
from queue import Empty
from threading import Event
from threading import get_ident
from unittest.mock import Mock

import pytest

from daglite import map_tasks
from daglite import session
from daglite import task
from daglite.backends.manager import BackendManager
from daglite.exceptions import TaskError
from daglite.logging import LifecycleLoggingPlugin
from daglite.plugins import TaskEvent
from daglite.plugins import event
from daglite.plugins import hook
from daglite.settings import DagliteSettings
from tests.examples.tasks import broken


@task
def _log_and_double(value: int) -> int:
    logging.getLogger("example.worker").warning("worker %d", value)
    return value * 2


def test_worker_logs_follow_task_order_on_one_consumer(monkeypatch: pytest.MonkeyPatch) -> None:
    entered, release = Event(), Event()
    events: list[TaskEvent] = []
    messages: dict[str, list[str]] = {}
    consumers: set[int] = set()
    reports: list[tuple[int, int]] = []

    class Recorder(logging.Handler):
        def emit(self, record: logging.LogRecord) -> None:
            if task_id := vars(record).get("daglite_task_id"):
                # LogRecord.thread identifies the producer, not the thread replaying the log.
                consumers.add(get_ident())
                messages.setdefault(task_id, []).append(record.getMessage())

    class Observer:
        @event.task
        def observe(self, event: TaskEvent) -> None:
            if event.phase == "started":
                entered.set()
                assert release.wait(timeout=10)
            consumers.add(get_ident())
            events.append(event)

        @hook.after_session_end
        def report(self) -> None:
            reports.append((len(events), sum(map(len, messages.values()))))

    handler = Recorder()
    for name in ("example.worker", "example.lifecycle"):
        logger = logging.getLogger(name)
        monkeypatch.setattr(logger, "handlers", [handler])
        monkeypatch.setattr(logger, "propagate", False)
        monkeypatch.setattr(logger, "level", logging.INFO)
    lifecycle = LifecycleLoggingPlugin(
        name="example.lifecycle", config={"version": 1, "incremental": True}
    )

    settings = DagliteSettings(max_parallel_processes=2, cache_store=None)
    with session(backend="process", plugins=[Observer(), lifecycle], settings=settings):
        try:
            assert map_tasks(_log_and_double, [1, 2]) == [2, 4]
            # A worker log must not overtake the first pending lifecycle callback.
            assert entered.wait(timeout=5)
            assert not messages
        finally:
            release.set()

    assert reports == [(4, 6)]
    assert len(consumers) == 1 and get_ident() not in consumers
    for index, value in enumerate((1, 2)):
        start, end = [e for e in events if e.map_index == index]
        assert (start.phase, end.phase) == ("started", "completed")
        assert start.task_id == end.task_id
        first, body, last = messages[str(start.task_id)]
        assert "Starting task using process backend" in first
        assert body == f"worker {value}"
        assert "Completed task successfully" in last


def test_worker_queue_preserves_a_burst_of_logs_and_events_in_order(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Exceed the old 1,024-message limit with each kind of message on its own.
    values = range(1100)
    entered, release = Event(), Event()
    received: list[str] = []

    class Recorder(logging.Handler):
        def emit(self, record: logging.LogRecord) -> None:
            received.append(record.getMessage())

    class Observer:
        @event.task
        def observe(self, event: TaskEvent) -> None:
            received.append(event.phase)
            if event.phase == "started" and not entered.is_set():
                entered.set()
                assert release.wait(timeout=15)

    logger = logging.getLogger("example.worker")
    monkeypatch.setattr(logger, "handlers", [Recorder()])
    monkeypatch.setattr(logger, "propagate", False)
    monkeypatch.setattr(logger, "level", logging.WARNING)
    settings = DagliteSettings(max_parallel_processes=1, cache_store=None)
    with session(plugins=Observer(), settings=settings, backend="process"):
        try:
            assert map_tasks(_log_and_double, values) == [2 * i for i in values]
            assert entered.wait(timeout=5)
            assert received == ["started"]
        finally:
            release.set()

    assert received == [
        message for i in values for message in ("started", f"worker {i}", "completed")
    ]


def test_system_exit_during_replay_preserves_later_logs_and_events(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    received: list[str] = []

    class Handler(logging.Handler):
        def emit(self, record: logging.LogRecord) -> None:
            message = record.getMessage()
            received.append(message)
            if message == "worker 1":
                raise SystemExit("handler exited")

    class Observer:
        @event.task
        def observe(self, event: TaskEvent) -> None:
            received.append(event.phase)

    logger = logging.getLogger("example.worker")
    monkeypatch.setattr(logger, "handlers", [Handler()])
    monkeypatch.setattr(logger, "propagate", False)
    monkeypatch.setattr(logger, "level", logging.WARNING)
    settings = DagliteSettings(max_parallel_processes=1, cache_store=None)
    with session(plugins=Observer(), settings=settings, backend="process"):
        assert map_tasks(_log_and_double, [1, 2]) == [2, 4]

    assert received == ["started", "worker 1", "completed", "started", "worker 2", "completed"]


def test_failed_consumer_stops_worker_reporting_and_preserves_task_errors(
    caplog: pytest.LogCaptureFixture,
) -> None:
    observed: list[str] = []
    completed = Event()

    class Observer:
        @event.task
        def record(self, event: TaskEvent) -> None:
            observed.append(event.phase)
            if event.phase == "completed":
                completed.set()

        @hook.after_session_end
        def finish(self) -> None:
            observed.append("end")

    settings = DagliteSettings(max_parallel_processes=1, cache_store=None)
    with pytest.raises(TaskError, match="boom"):
        with session(plugins=Observer(), settings=settings, backend="process") as ctx:
            assert map_tasks(_log_and_double, [1]) == [2]
            assert completed.wait(timeout=5)
            (source,) = ctx._transport._sources.values()
            # A failure in the consumer loop itself, outside the callback guards.
            faulty = Mock()
            faulty.get_nowait.side_effect = RuntimeError("consumer crashed")
            consumer = ctx._transport._thread
            assert consumer is not None
            ctx._transport.add_source(faulty, c_bool())
            consumer.join(timeout=5)
            assert not consumer.is_alive()
            assert source.failed.value

            assert map_tasks(_log_and_double, [2, 3]) == [4, 6]
            with pytest.raises(Empty):
                source.queue.get_nowait()
            # A pool created after the failure should still be able to compute.
            BackendManager.get_active().stop()
            assert map_tasks(_log_and_double, [4]) == [8]
            assert not ctx._transport._sources
            broken(4)

    assert observed == ["started", "completed", "end"]
    assert "Transport consumer stopped unexpectedly" in caplog.text
    assert "consumer crashed" in caplog.text
    assert "Notification delivery is incomplete" in caplog.text


def test_replay_cannot_stop_its_own_process_backend(monkeypatch: pytest.MonkeyPatch) -> None:
    attempted: Future[None] = Future()

    class Stopper(logging.Handler):
        def emit(self, record: logging.LogRecord) -> None:
            if attempted.done():
                return
            try:
                backend.stop()
            except RuntimeError as exc:
                attempted.set_exception(exc)
            else:
                attempted.set_result(None)

    logger = logging.getLogger("example.worker")
    monkeypatch.setattr(logger, "handlers", [Stopper()])
    monkeypatch.setattr(logger, "propagate", False)
    monkeypatch.setattr(logger, "level", logging.WARNING)
    with session(settings=DagliteSettings(max_parallel_processes=1)):
        backend = BackendManager.get_active().get("process")
        assert backend.submit(_log_and_double, (1,)).result(timeout=10) == 2
        with pytest.raises(RuntimeError, match="own transport consumer"):
            attempted.result(timeout=5)
        assert backend.submit(_log_and_double, (2,)).result(timeout=10) == 4
