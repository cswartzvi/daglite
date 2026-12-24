"""Unit tests for BackendManager: lookup, registration, caching, aliases, and lifecycle."""

from __future__ import annotations

from concurrent.futures import Future
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import TimeoutError as FutureTimeout
from queue import Queue
from threading import Event

import pytest

from daglite._context import BackendContext
from daglite._context import SessionContext
from daglite.backends.base import Backend
from daglite.backends.local import InlineBackend
from daglite.backends.local import ThreadBackend
from daglite.backends.manager import BackendManager
from daglite.exceptions import BackendError
from daglite.plugins import TaskEvent
from daglite.plugins import event
from daglite.session import session
from daglite.settings import DagliteSettings
from tests.examples.tasks import double


class _StubBackend(Backend):
    """Minimal concrete Backend for registration tests."""

    name = "stub"

    def _submit(self, func, args, kwargs, *, context):
        fut: Future = Future()
        fut.set_result(func(*args, **(kwargs or {})))
        return fut


class TestBackendManager:
    """BackendManager lookup, caching, and registration."""

    def test_unknown_backend_raises(self) -> None:
        with session() as ctx:
            mgr = BackendManager(session=ctx, settings=DagliteSettings())
            with pytest.raises(BackendError, match="Unknown backend"):
                mgr.get("nonexistent")

    def test_register_custom_backend(self) -> None:
        with session() as ctx:
            mgr = BackendManager(session=ctx, settings=DagliteSettings())
            mgr.register("stub", _StubBackend)
            backend = mgr.get("stub")
            assert isinstance(backend, _StubBackend)

    def test_get_none_uses_default(self) -> None:
        with session() as ctx:
            mgr = BackendManager(session=ctx, settings=DagliteSettings())
            backend = mgr.get(None)
            assert isinstance(backend, InlineBackend)

    def test_get_caches_instance(self) -> None:
        with session() as ctx:
            mgr = BackendManager(session=ctx, settings=DagliteSettings())
            first = mgr.get("inline")
            second = mgr.get("inline")
            assert first is second
            mgr.stop()

    def test_concurrent_get_starts_one_backend(self) -> None:
        starting = Event()
        duplicate_start = Event()
        finish_start = Event()
        second_lookup = Event()

        class SlowBackend(_StubBackend):
            def _start(self, *, context: BackendContext) -> None:
                if starting.is_set():
                    duplicate_start.set()
                starting.set()
                assert finish_start.wait(timeout=5)

        mgr = BackendManager(session=None, settings=DagliteSettings())
        mgr.register("slow", SlowBackend)

        def get_second_backend() -> Backend:
            second_lookup.set()
            return mgr.get("slow")

        try:
            with ThreadPoolExecutor(max_workers=2) as pool:
                first = pool.submit(mgr.get, "slow")
                try:
                    assert starting.wait(timeout=5)
                    second = pool.submit(get_second_backend)
                    assert second_lookup.wait(timeout=5)
                    assert not duplicate_start.wait(timeout=0.25)
                finally:
                    finish_start.set()
                assert first.result(timeout=5) is second.result(timeout=5)
        finally:
            mgr.stop()

    def test_aliases_resolve_to_same_type(self) -> None:
        """thread / threading / threads all resolve to ThreadBackend."""
        with session() as ctx:
            mgr = BackendManager(session=ctx, settings=DagliteSettings())
            for alias in ("thread", "threading", "threads"):
                backend = mgr.get(alias)
                assert isinstance(backend, ThreadBackend), (
                    f"{alias} did not resolve to ThreadBackend"
                )
            mgr.stop()

    def test_stop_clears_cache(self) -> None:
        with session() as ctx:
            mgr = BackendManager(session=ctx, settings=DagliteSettings())
            mgr.get("inline")
            assert len(mgr._backends) == 1
            mgr.stop()
            assert len(mgr._backends) == 0

    def test_stop_attempts_all_backends_after_a_failure(self) -> None:
        stopped: list[str] = []

        class FailingBackend(_StubBackend):
            def _stop(self) -> None:
                stopped.append("failing")
                raise RuntimeError("backend stop failed")

        class HealthyBackend(_StubBackend):
            def _stop(self) -> None:
                stopped.append("healthy")

        mgr = BackendManager(session=None, settings=DagliteSettings())
        mgr.register("failing", FailingBackend)
        mgr.register("healthy", HealthyBackend)
        mgr.get("failing")
        healthy = mgr.get("healthy")

        with pytest.raises(RuntimeError, match="backend stop failed"):
            mgr.stop()

        assert stopped == ["failing", "healthy"]
        assert not healthy._started
        mgr.stop()
        assert stopped == ["failing", "healthy"]

    def test_worker_lookup_during_shutdown_fails_without_waiting_for_stop(self) -> None:
        mgr = BackendManager(session=None, settings=DagliteSettings())
        with ThreadPoolExecutor(max_workers=1) as pool:

            class WaitingBackend(_StubBackend):
                def _stop(self) -> None:
                    pool.submit(mgr.stop).result(timeout=5)
                    lookup = pool.submit(mgr.get, "inline")
                    with pytest.raises(BackendError, match="stopping"):
                        lookup.result(timeout=5)

            mgr.register("waiting", WaitingBackend)
            mgr.get("waiting")
            mgr.stop()

        # An explicit stop still permits reuse outside a closed session.
        assert isinstance(mgr.get("inline"), InlineBackend)
        mgr.stop()

    @pytest.mark.parametrize("close", [False, True], ids=["stop", "close"])
    def test_transport_callback_cannot_shut_down_its_manager(self, close: bool) -> None:
        outcomes: Queue[RuntimeError | None] = Queue()

        class Observer:
            @event.task
            def try_shutdown(self, event: TaskEvent) -> None:
                if event.phase == "completed":
                    try:
                        shutdown()
                    except RuntimeError as exc:
                        outcomes.put(exc)
                    else:
                        outcomes.put(None)

        def check_rejected() -> None:
            double(1)
            error = outcomes.get(timeout=5)
            assert error is not None and "own transport consumer" in str(error)

        class DrainingBackend(_StubBackend):
            def _stop(self) -> None:
                # Simulate waiting for a final callback, with a timeout if it waits for us.
                check_rejected()

        with session(plugins=Observer()):
            mgr = BackendManager.get_active()
            shutdown = mgr.close if close else mgr.stop
            backend = mgr.get("inline")
            check_rejected()
            assert mgr.get("inline") is backend

            mgr.register("draining", DrainingBackend)
            mgr.get("draining")
            mgr.stop()

    def test_session_waits_for_concurrent_backend_shutdown(self) -> None:
        ready: Future[tuple[BackendManager, SessionContext]] = Future()
        leaving_session = Event()
        exit_session = Event()
        stopping_backend = Event()
        finish_shutdown = Event()

        class BlockingBackend(_StubBackend):
            def _stop(self) -> None:
                stopping_backend.set()
                assert finish_shutdown.wait(timeout=5)

        def run_session() -> None:
            with session() as ctx:
                mgr = BackendManager.get_active()
                mgr.register("blocking", BlockingBackend)
                mgr.get("blocking")
                ready.set_result((mgr, ctx))
                assert exit_session.wait(timeout=5)
                leaving_session.set()

        with ThreadPoolExecutor(max_workers=2) as pool:
            running = pool.submit(run_session)
            try:
                mgr, ctx = ready.result(timeout=5)
                stopping = pool.submit(mgr.stop)
                assert stopping_backend.wait(timeout=5)
                exit_session.set()
                assert leaving_session.wait(timeout=5)
                with pytest.raises(FutureTimeout):
                    running.result(timeout=0.25)
                assert ctx._transport._thread is not None
                assert ctx._transport._thread.is_alive()
            finally:
                exit_session.set()
                finish_shutdown.set()
            stopping.result(timeout=5)
            running.result(timeout=5)
            assert ctx._transport._thread is None

    def test_activate_deactivate(self) -> None:
        with session() as ctx:
            mgr = BackendManager(session=ctx, settings=DagliteSettings())
            token = mgr.activate()
            assert BackendManager.get_active() is mgr
            mgr.deactivate(token)
            # After deactivation the active manager should no longer be ours
            assert BackendManager.get_active() is not mgr
