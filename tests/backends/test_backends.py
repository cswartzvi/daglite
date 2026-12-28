"""Parameterized unit tests for all Backend implementations."""

from __future__ import annotations

import logging
from concurrent.futures import Future
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures.process import BrokenProcessPool
from os import _exit
from os import getpid
from queue import Queue
from threading import Event
from types import SimpleNamespace
from unittest.mock import MagicMock
from unittest.mock import Mock

import pytest

from daglite._context import SubmitContext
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


def _submitted_map_index() -> int | None:
    submission = SubmitContext.get()
    assert submission is not None
    return submission.map_index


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

    def test_task_transitions_stay_ordered_across_pools_and_restarts(self) -> None:
        transitions: list[tuple[int | None, str]] = []

        class Observer:
            @event.task
            def record(self, event: TaskEvent) -> None:
                transitions.append((event.map_index, event.phase))

        settings = DagliteSettings(max_parallel_processes=1)
        with session(plugins=Observer(), settings=settings):
            manager = BackendManager.get_active()
            for index, name in enumerate(
                ("thread", "process", "multiprocessing", "inline", "process")
            ):
                if index == 4:
                    manager.stop()
                future = manager.get(name).submit(double, (index,), map_index=index)
                assert future.result(timeout=10) == index * 2

        assert transitions == [(i, phase) for i in range(5) for phase in ("started", "completed")]

    def test_submit_context_is_scoped_to_one_call(self) -> None:
        with session(settings=DagliteSettings(max_parallel_processes=1)):
            backend = BackendManager.get_active().get("process")
            result = backend.submit(_submitted_map_index, (), map_index=9)
            assert result.result(timeout=10) == 9
            assert backend.submit(_submitted_map_index, ()).result(timeout=10) is None
            assert SubmitContext.get() is None

    def test_failed_call_restores_worker_context(self, monkeypatch: pytest.MonkeyPatch) -> None:
        # Use one inspectable worker so we can check its context outside the submission wrapper.
        with ThreadPoolExecutor(max_workers=1) as worker:
            monkeypatch.setattr("daglite.backends.local.ProcessPoolExecutor", lambda **kw: worker)
            with session():
                backend = BackendManager.get_active().get("process")
                with pytest.raises(ValueError, match="kaboom"):
                    backend.submit(_boom, (1,), map_index=9).result(timeout=10)
                assert worker.submit(SubmitContext.get).result(timeout=10) is None

    @pytest.mark.parametrize("fail_at", ["executor", "attach"])
    def test_failed_process_start_releases_resources_without_waiting_for_callbacks(
        self, monkeypatch: pytest.MonkeyPatch, fail_at: str
    ) -> None:
        entered, release, resumed = Event(), Event(), Event()

        class Observer:
            @event.task
            def pause(self, event: TaskEvent) -> None:
                if event.phase == "started":
                    entered.set()
                    release.wait(timeout=5)
                    resumed.set()

        queue_manager = MagicMock()
        queue_manager.__enter__.return_value = queue_manager
        queue_manager.Queue.return_value = Queue()
        context = SimpleNamespace(Manager=lambda: queue_manager, RawValue=Mock())
        executor = Mock()
        monkeypatch.setattr("multiprocessing.get_context", lambda method: context)
        monkeypatch.setattr("daglite.backends.local.ProcessPoolExecutor", executor)

        with session(plugins=Observer()) as ctx:
            attach = Mock(wraps=ctx._transport.add_source)
            monkeypatch.setattr(ctx._transport, "add_source", attach)
            failure = ValueError(f"failed at {fail_at}")
            if fail_at == "executor":
                executor.side_effect = failure
            else:
                attach.side_effect = failure

            # Startup holds the manager lock. A callback may need that same lock to finish.
            try:
                double(1)
                assert entered.wait(timeout=5)
                with pytest.raises(ValueError) as exc:
                    BackendManager.get_active().get("process")
                assert exc.value is failure
                assert not resumed.is_set()
            finally:
                release.set()

            assert not ctx._transport._sources
            queue_manager.Queue.assert_called_once()
            queue_manager.__exit__.assert_called_once()
            executor.assert_called_once()
            if fail_at == "executor":
                attach.assert_not_called()
            else:
                attach.assert_called_once()
                executor.return_value.shutdown.assert_called_once()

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
