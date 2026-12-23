"""Parameterized unit tests for all Backend implementations."""

from __future__ import annotations

import logging
import queue
from concurrent.futures import Future
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures.process import BrokenProcessPool
from os import _exit
from os import getpid
from types import SimpleNamespace
from typing import Any

import pytest

from daglite._resolvers import resolve_map_index
from daglite.backends.manager import BackendManager
from daglite.plugins import TaskEvent
from daglite.plugins import event
from daglite.session import session
from daglite.settings import DagliteSettings
from tests.examples.tasks import double


@pytest.fixture(params=["inline", "thread", "process"])
def started_backend(request):
    """Yield a started Backend inside a properly initialized session."""
    name = request.param
    with session(backend=name):
        yield BackendManager.get_active().get(name)


# Module-level picklable helpers (required for ProcessBackend)


def _double(x: int) -> int:
    return x * 2


def _boom(x: int) -> int:
    raise ValueError("kaboom")


def _run_task_and_exit() -> None:
    double(1)
    logging.getLogger("test.abrupt").warning("before worker exit")
    _exit(1)


class TestBackendSubmit:
    """Core submit contract shared by every backend."""

    def test_submit_returns_future(self, started_backend) -> None:
        fut = started_backend.submit(_double, (5,))
        assert isinstance(fut, Future)
        assert fut.result(timeout=10) == 10

    def test_submit_captures_exception(self, started_backend) -> None:
        fut = started_backend.submit(_boom, (1,))
        with pytest.raises(ValueError, match="kaboom"):
            fut.result(timeout=10)


class TestProcessSubmission:
    """Exercise the process backend through its submission interface."""

    def test_submit_context_is_scoped_to_one_call(self) -> None:
        with session(settings=DagliteSettings(max_parallel_processes=1)):
            backend = BackendManager.get_active().get("process")
            result = backend.submit(resolve_map_index, (), map_index=9)
            assert result.result(timeout=10) == 9
            assert backend.submit(resolve_map_index, ()).result(timeout=10) is None
            assert resolve_map_index() is None

    def test_failed_call_restores_worker_context(self, monkeypatch: pytest.MonkeyPatch) -> None:
        # Use one inspectable worker so we can check its context outside the submission wrapper.
        with ThreadPoolExecutor(max_workers=1) as worker:
            monkeypatch.setattr("daglite.backends.local.ProcessPoolExecutor", lambda **kw: worker)
            with session():
                backend = BackendManager.get_active().get("process")
                with pytest.raises(ValueError, match="kaboom"):
                    backend.submit(_boom, (1,), map_index=9).result(timeout=10)
                assert worker.submit(resolve_map_index).result(timeout=10) is None

    def test_failed_process_start_releases_both_queues(
        self, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
    ) -> None:
        closed: list[bool] = []
        queues: list[queue.Queue[object]] = []

        class Observer:
            @event.task
            def record(self, event: TaskEvent) -> None:
                pass

        class TrackedManager:
            def __enter__(self):
                return self

            def __exit__(self, *args) -> None:
                closed.append(
                    "pool startup" in caplog.messages and not ctx._event_processor._sources
                )

            def Queue(self, *, maxsize: int) -> queue.Queue[object]:
                queues.append(queue.Queue(maxsize=maxsize))
                return queues[-1]

        def fail_to_start_pool(**kwargs: Any) -> None:
            (payload,) = kwargs["initargs"]
            payload.logging.sender.send(
                {"name": "test.startup", "levelno": logging.WARNING, "msg": "pool startup"}
            )
            raise ValueError("cannot start worker pool")

        monkeypatch.setattr(
            "multiprocessing.get_context", lambda method: SimpleNamespace(Manager=TrackedManager)
        )
        monkeypatch.setattr("daglite.backends.local.ProcessPoolExecutor", fail_to_start_pool)

        with session(plugins=Observer()) as ctx:
            mgr = BackendManager.get_active()
            with pytest.raises(ValueError, match="cannot start worker pool"):
                mgr.get("process")

            assert len(queues) == 2
            assert closed == [True]

    def test_worker_exit_preserves_accepted_events_and_logs(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        received: list[TaskEvent] = []

        class Observer:
            @event.task
            def collect(self, event: TaskEvent) -> None:
                received.append(event)

        with session(plugins=Observer(), settings=DagliteSettings(max_parallel_processes=1)):
            backend = BackendManager.get_active().get("process")
            result = backend.submit(_run_task_and_exit, ())
            with pytest.raises(BrokenProcessPool):
                result.result(timeout=15)

        assert caplog.messages.count("before worker exit") == 1
        assert [item.phase for item in received] == ["started", "completed"]
        assert received[0].task_id == received[1].task_id
        assert all(item.name == "double" and item.process_id != getpid() for item in received)
