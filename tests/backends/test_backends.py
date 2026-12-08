"""Parameterized unit tests for all Backend implementations."""

from __future__ import annotations

from concurrent.futures import Future
from concurrent.futures.process import BrokenProcessPool
from os import _exit
from queue import Queue
from types import SimpleNamespace
from typing import Any

import pytest

from daglite._context import BackendContext
from daglite._context import SubmitContext
from daglite._resolvers import resolve_event_reporter
from daglite.backends.local import ProcessBackend
from daglite.backends.local import _process_submit
from daglite.backends.local import _ProcessSubmitContext
from daglite.backends.manager import BackendManager
from daglite.session import session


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


def _report_and_exit() -> None:
    reporter = resolve_event_reporter()
    assert reporter is not None
    reporter.report("before-exit", {"value": 1})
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


class TestProcessSubmitHelpers:
    """Direct tests for process helper wrappers that run in subprocesses in integration runs."""

    def test_process_submit_enters_submit_context(self) -> None:
        def _read_map_index() -> int | None:
            current = SubmitContext._get()
            return current.map_index if current is not None else None

        result = _process_submit(
            _read_map_index,
            (),
            {},
            _ProcessSubmitContext(map_index=9),
        )

        assert result == 9
        assert SubmitContext._get() is None

    def test_failed_process_start_releases_registered_event_queue(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        closed: list[bool] = []

        class TrackedManager:
            def __enter__(self):
                return self

            def __exit__(self, *args) -> None:
                closed.append(True)

            def Queue(self, *, maxsize: int) -> Queue[object]:
                return Queue(maxsize=maxsize)

        def fail_serialization(_context: BackendContext) -> dict[str, Any]:
            raise ValueError("cannot serialize worker configuration")

        monkeypatch.setattr(
            ProcessBackend,
            "_determine_mp_context",
            staticmethod(lambda: SimpleNamespace(Manager=TrackedManager)),
        )
        monkeypatch.setattr(BackendContext, "to_dict", fail_serialization)

        with session() as ctx:
            mgr = BackendManager.get_active()
            assert ctx.event_processor is not None
            with pytest.raises(ValueError, match="cannot serialize worker configuration"):
                mgr.get("process")

            assert closed == [True]
            assert not ctx.event_processor._sources

    def test_worker_exit_preserves_an_accepted_notification(self) -> None:
        received: list[int] = []
        with session() as ctx:
            assert ctx.event_processor is not None
            ctx.event_processor._registry.register(
                "before-exit", lambda _, data: received.append(data["value"])
            )
            backend = BackendManager.get_active().get("process")
            result = backend.submit(_report_and_exit, ())
            with pytest.raises(BrokenProcessPool):
                result.result(timeout=15)

        assert received == [1]
