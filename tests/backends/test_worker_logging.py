"""Ordering of process-worker logs and task lifecycle events on the coordinator."""

from __future__ import annotations

import logging
from concurrent.futures import Future
from dataclasses import replace
from queue import Queue
from threading import Event
from threading import get_ident
from unittest.mock import Mock
from uuid import uuid4

import pytest

from daglite import map_tasks
from daglite import session
from daglite import task
from daglite.backends.manager import BackendManager
from daglite.logging import LifecycleLoggingPlugin
from daglite.logging._worker import WorkerLog
from daglite.plugins import TaskEvent
from daglite.plugins import event
from daglite.plugins import hook
from daglite.settings import DagliteSettings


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


def test_log_and_event_share_capacity_when_a_subscriber_blocks(
    caplog: pytest.LogCaptureFixture,
) -> None:
    entered, release = Event(), Event()
    phases: list[str] = []

    class Observer:
        @event.task
        def observe(self, event: TaskEvent) -> None:
            phases.append(event.phase)
            if event.phase == "started":
                entered.set()
                assert release.wait(timeout=5)

    manager = Mock()
    manager.Queue.return_value = Queue(maxsize=1)
    with session(plugins=Observer()) as ctx:
        start = TaskEvent(
            session_id=ctx.session_id,
            task_id=uuid4(),
            name="test",
            backend="process",
            phase="started",
        )
        with ctx._transport.worker_sender(manager) as sender:
            try:
                sender.send(start)
                assert entered.wait(timeout=5)
                sender.send(
                    WorkerLog(
                        {"name": "test.full", "levelno": logging.WARNING, "msg": "accepted log"}
                    )
                )
                sender.send(replace(start, phase="completed"))
            finally:
                release.set()

    assert phases == ["started"]
    assert "worker queue is full" in caplog.text
    assert caplog.messages.count("accepted log") == 1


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
