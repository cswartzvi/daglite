"""Ordering of process-worker logs and task lifecycle events on the coordinator."""

from __future__ import annotations

import logging
from collections.abc import Callable
from collections.abc import Sequence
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


def _capture_task_logs(
    monkeypatch: pytest.MonkeyPatch, record_message: Callable[[str, str], None]
) -> LifecycleLoggingPlugin:
    class Recorder(logging.Handler):
        def emit(self, record: logging.LogRecord) -> None:
            if task_id := vars(record).get("daglite_task_id"):
                record_message(task_id, record.getMessage())

    handler = Recorder()
    for name in ("example.worker", "example.lifecycle"):
        logger = logging.getLogger(name)
        monkeypatch.setattr(logger, "handlers", [handler])
        monkeypatch.setattr(logger, "propagate", False)
        monkeypatch.setattr(logger, "level", logging.INFO)
    return LifecycleLoggingPlugin(
        name="example.lifecycle", config={"version": 1, "incremental": True}
    )


def _assert_single_worker_order(
    values: Sequence[int], events: list[TaskEvent], logs: list[tuple[str, str]]
) -> None:
    assert len(events) == 2 * len(values)
    assert len(logs) == 3 * len(values)
    for i, value in enumerate(values):
        start, end = events[2 * i : 2 * i + 2]
        assert start.map_index == end.map_index == i
        assert (start.phase, end.phase) == ("started", "completed")
        assert start.task_id == end.task_id
        entries = logs[3 * i : 3 * i + 3]
        assert all(task_id == str(start.task_id) for task_id, _ in entries)
        first, body, last = [message for _, message in entries]
        assert "Starting task using process backend" in first
        assert body == f"worker {value}"
        assert "Completed task successfully" in last


def test_worker_logs_stay_ordered_while_an_observer_waits(monkeypatch: pytest.MonkeyPatch) -> None:
    entered, release, logged = Event(), Event(), Event()
    events: list[TaskEvent] = []
    messages: dict[str, list[str]] = {}
    log_consumers: set[int] = set()
    event_consumers: set[int] = set()
    reports: list[tuple[int, int]] = []

    def record(task_id: str, message: str) -> None:
        # LogRecord.thread identifies the producer, not the thread replaying the log.
        log_consumers.add(get_ident())
        messages.setdefault(task_id, []).append(message)
        if sum(map(len, messages.values())) == 9:
            logged.set()

    class Observer:
        @event.task
        def observe(self, event: TaskEvent) -> None:
            event_consumers.add(get_ident())
            if not events:
                entered.set()
                release.wait(timeout=15)
            events.append(event)

        @hook.after_session_end
        def report(self) -> None:
            reports.append((len(events), sum(map(len, messages.values()))))

    lifecycle = _capture_task_logs(monkeypatch, record)

    settings = DagliteSettings(max_parallel_processes=2, cache_store=None)
    with session(backend="process", plugins=[Observer(), lifecycle], settings=settings):
        try:
            # Start the mapped calls only after the first callback is blocked.
            backend = BackendManager.get_active().get("process")
            probe = backend.submit(_log_and_double, (3,), map_index=2)
            assert entered.wait(timeout=5)
            assert probe.result(timeout=5) == 6
            assert map_tasks(_log_and_double, [1, 2]) == [2, 4]
            assert logged.wait(timeout=5)
            assert not events
        finally:
            release.set()

    assert reports == [(6, 9)]
    (logger_thread,) = log_consumers
    (observer_thread,) = event_consumers
    assert len({get_ident(), logger_thread, observer_thread}) == 3
    for index, value in enumerate((1, 2, 3)):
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
    events: list[TaskEvent] = []
    logs: list[tuple[str, str]] = []

    class Observer:
        @event.task
        def observe(self, event: TaskEvent) -> None:
            events.append(event)
            if len(events) == 1:
                entered.set()
                release.wait(timeout=15)

    lifecycle = _capture_task_logs(monkeypatch, lambda task_id, msg: logs.append((task_id, msg)))
    settings = DagliteSettings(max_parallel_processes=1, cache_store=None)
    with session(plugins=[Observer(), lifecycle], settings=settings, backend="process"):
        try:
            assert map_tasks(_log_and_double, values) == [2 * i for i in values]
            assert entered.wait(timeout=5)
            assert [e.phase for e in events] == ["started"]
        finally:
            release.set()

    _assert_single_worker_order(values, events, logs)


def test_blocked_log_handler_does_not_delay_process_results(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    entered, release, timed_out = Event(), Event(), Event()
    logs: list[tuple[str, str]] = []
    events: list[TaskEvent] = []

    def record(task_id: str, message: str) -> None:
        logs.append((task_id, message))
        if message == "worker 1":
            entered.set()
            if not release.wait(timeout=15):
                timed_out.set()

    class Observer:
        @event.task
        def observe(self, event: TaskEvent) -> None:
            events.append(event)

    lifecycle = _capture_task_logs(monkeypatch, record)
    settings = DagliteSettings(max_parallel_processes=1, cache_store=None)
    with session(plugins=[Observer(), lifecycle], settings=settings, backend="process"):
        try:
            backend = BackendManager.get_active().get("process")
            first = backend.submit(_log_and_double, (1,), map_index=0)
            assert entered.wait(timeout=5)
            second = backend.submit(_log_and_double, (2,), map_index=1)
            assert first.result(timeout=5) == 2
            assert second.result(timeout=5) == 4
            assert not timed_out.is_set()
        finally:
            release.set()

    _assert_single_worker_order([1, 2], events, logs)


def test_system_exit_during_replay_preserves_later_logs_and_events(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    events: list[TaskEvent] = []
    logs: list[tuple[str, str]] = []

    def record(task_id: str, message: str) -> None:
        logs.append((task_id, message))
        if message == "worker 1":
            raise SystemExit("handler exited")

    class Observer:
        @event.task
        def observe(self, event: TaskEvent) -> None:
            events.append(event)

    lifecycle = _capture_task_logs(monkeypatch, record)
    settings = DagliteSettings(max_parallel_processes=1, cache_store=None)
    with session(plugins=[Observer(), lifecycle], settings=settings, backend="process"):
        assert map_tasks(_log_and_double, [1, 2]) == [2, 4]

    _assert_single_worker_order([1, 2], events, logs)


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
