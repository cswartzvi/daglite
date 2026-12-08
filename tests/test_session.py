"""Tests for the session management subsystem."""

from __future__ import annotations

import asyncio
import logging
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Event

import pytest

from daglite._context import SessionContext
from daglite.backends.manager import BackendManager
from daglite.cache.store import CacheStore
from daglite.exceptions import BackendError
from daglite.plugins.events import EventProcessor
from daglite.plugins.hooks.markers import hook_impl
from daglite.session import _resolve_cache_store
from daglite.session import async_session
from daglite.session import session
from daglite.settings import DagliteSettings

from .examples.plugins import SerializablePlugin
from .examples.tasks import add
from .examples.tasks import async_add


class _FailingSessionHook(SerializablePlugin):
    def __init__(self, fail_at: str) -> None:
        super().__init__()
        self.fail_at = fail_at

    @hook_impl
    def before_session_start(self) -> None:
        ctx = SessionContext._get()
        assert ctx is not None
        self.context = ctx
        self.manager = BackendManager.get_active()
        self.backend = self.manager.get("thread")
        if self.fail_at == "startup":
            raise RuntimeError("startup hook failed")

    @hook_impl
    def after_session_end(self) -> None:
        if self.fail_at == "shutdown":
            raise RuntimeError("shutdown hook failed")


class TestSessionLifecycle:
    """Session properly creates, activates, and tears down context."""

    def test_context_active_inside(self) -> None:
        assert SessionContext._get() is None
        with session() as ctx:
            assert SessionContext._get() is ctx
        assert SessionContext._get() is None

    def test_default_backend_is_inline(self) -> None:
        with session() as ctx:
            assert ctx.backend == "inline"

    def test_explicit_backend_name(self) -> None:
        with session(backend="thread") as ctx:
            assert ctx.backend == "thread"

    def test_cleanup_on_exception(self) -> None:
        with pytest.raises(RuntimeError, match="test"):
            with session():
                raise RuntimeError("test")
        assert SessionContext._get() is None

    def test_final_reporting_waits_for_an_accepted_handler(self) -> None:
        entered, release = Event(), Event()
        order: list[str] = []

        class Observer(SerializablePlugin):
            def register_event_handlers(self, registry) -> None:
                registry.register("work", self.handle)

            def handle(self, _event_type, _data) -> None:
                order.append("start")
                entered.set()
                assert release.wait(timeout=5)
                order.append("finish")

            @hook_impl
            def after_session_end(self) -> None:
                order.append("report")

        def run() -> None:
            with session(plugins=[Observer()]) as ctx:
                ctx.event_reporter.report("work", {})

        with ThreadPoolExecutor(max_workers=1) as callers:
            finished = callers.submit(run)
            try:
                assert entered.wait(timeout=5)
                assert order == ["start"]
                assert not finished.done()
            finally:
                release.set()
            finished.result(timeout=5)

        assert order == ["start", "finish", "report"]

    @pytest.mark.parametrize("fail_at", ["startup", "shutdown"])
    def test_hook_failure_releases_resources(self, fail_at: str) -> None:
        plugin = _FailingSessionHook(fail_at)
        with session() as outer:
            outer_manager = BackendManager.get_active()
            with pytest.raises(RuntimeError, match=f"{fail_at} hook failed"):
                with session(plugins=plugin):
                    assert fail_at == "shutdown"

            event_processor = plugin.context.event_processor
            assert event_processor is not None
            try:
                assert event_processor._thread is None
                assert not plugin.backend._started
                assert SessionContext._get() is outer
                assert BackendManager.get_active() is outer_manager
                with pytest.raises(BackendError, match="closed"):
                    plugin.manager.get("thread")
            finally:
                plugin.manager.stop()
                event_processor.stop()

    def test_partial_processor_startup_releases_resources(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        contexts: list[SessionContext] = []

        start = EventProcessor.start

        def fail_start(processor: EventProcessor) -> None:
            ctx = SessionContext._get()
            assert ctx is not None
            contexts.append(ctx)
            start(processor)
            raise RuntimeError("event processor startup failed")

        with session() as outer:
            outer_manager = BackendManager.get_active()
            monkeypatch.setattr(EventProcessor, "start", fail_start)
            with pytest.raises(RuntimeError, match="event processor startup failed"):
                with session():
                    pytest.fail("Session entered after failed startup")

            event_processor = contexts[0].event_processor
            assert event_processor is not None
            try:
                assert event_processor._thread is None
                assert SessionContext._get() is outer
                assert BackendManager.get_active() is outer_manager
            finally:
                event_processor.stop()

    def test_shutdown_hook_does_not_mask_body_failure(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        plugin = _FailingSessionHook("shutdown")

        # Run in a separate context so a broken manager cannot leak to other tests.
        async def run() -> None:
            try:
                async with async_session(plugins=plugin):
                    raise ValueError("workflow failed")
            finally:
                plugin.manager.stop()
                processor = plugin.context.event_processor
                if processor is not None:
                    processor.stop()

        logger = logging.getLogger("daglite.session")
        logger.addHandler(caplog.handler)
        try:
            with pytest.raises(ValueError, match="workflow failed"):
                asyncio.run(run())
        finally:
            logger.removeHandler(caplog.handler)
        assert "shutdown hook failed" in caplog.text


class TestSessionAttributes:
    """SessionContext fields are populated correctly."""

    def test_event_processor_started(self) -> None:
        with session() as ctx:
            assert ctx.event_processor is not None

    def test_plugin_manager_created(self) -> None:
        with session() as ctx:
            assert ctx.plugin_manager is not None

    def test_event_reporter_created(self) -> None:
        with session() as ctx:
            assert ctx.event_reporter is not None
            assert ctx.event_reporter.is_direct

    def test_settings_populated(self) -> None:
        with session() as ctx:
            assert ctx.settings is not None

    def test_session_id_is_uuid(self) -> None:
        from uuid import UUID

        with session() as ctx:
            assert isinstance(ctx.session_id, UUID)


class TestTasksInsideSession:
    """Tasks run correctly inside a session."""

    def test_sync_task_returns_result(self) -> None:
        with session():
            assert add(x=1, y=2) == 3

    def test_async_task_returns_result(self) -> None:
        with session():
            result = asyncio.run(async_add(x=3, y=4))
            assert result == 7


class TestSessionCache:
    """Cache integration through ``session(cache_store=...)``."""

    def test_cache_store_string_path(self, tmp_path: Path) -> None:
        with session(cache_store=str(tmp_path / "my_cache")) as ctx:
            assert ctx.cache_store is not None

    def test_cache_store_instance(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            store = CacheStore(td)
            with session(cache_store=store) as ctx:
                assert ctx.cache_store is store

    def test_cache_store_none(self) -> None:
        with session(cache_store=None) as ctx:
            # Falls back to settings.cache_store (defaults to ".cache")
            assert ctx.cache_store is not None


class TestResolveCacheStore:
    """Tests for the ``_resolve_cache_store`` helper."""

    def test_none_falls_back_to_settings(self) -> None:
        settings = DagliteSettings()
        result = _resolve_cache_store(None, settings)
        # Falls back to settings.cache_store (defaults to ".cache")
        assert isinstance(result, CacheStore)

    def test_none_returns_none_when_settings_unset(self) -> None:
        settings = DagliteSettings(cache_store=None)
        assert _resolve_cache_store(None, settings) is None

    def test_cache_store_instance_passthrough(self, tmp_path: Path) -> None:
        store = CacheStore(str(tmp_path / "cache"))
        settings = DagliteSettings()
        assert _resolve_cache_store(store, settings) is store

    def test_string_creates_cache_store(self, tmp_path: Path) -> None:
        path = str(tmp_path / "cache")
        settings = DagliteSettings()
        result = _resolve_cache_store(path, settings)
        assert isinstance(result, CacheStore)


class TestAsyncSession:
    """Async session mirrors sync session behaviour."""

    def test_async_session_lifecycle(self) -> None:
        async def _test() -> None:
            assert SessionContext._get() is None
            async with async_session() as ctx:
                assert SessionContext._get() is ctx
            assert SessionContext._get() is None

        asyncio.run(_test())

    def test_async_session_with_async_task(self) -> None:
        async def _test() -> int:
            async with async_session():
                return await async_add(x=10, y=20)

        result = asyncio.run(_test())
        assert result == 30

    def test_async_session_cleanup_on_error(self) -> None:
        async def _test() -> None:
            async with async_session():
                raise RuntimeError("async boom")

        with pytest.raises(RuntimeError, match="async boom"):
            asyncio.run(_test())
        assert SessionContext._get() is None

    @pytest.mark.parametrize("cancel_shutdown", [False, True])
    def test_shutdown_drains_handlers_that_need_the_loop(self, cancel_shutdown: bool) -> None:
        async def check() -> None:
            loop = asyncio.get_running_loop()
            loop.set_default_executor(ThreadPoolExecutor(max_workers=1))
            handling = asyncio.Event()
            release = asyncio.Event()
            order: list[str] = []

            async def finish_event() -> None:
                handling.set()
                await release.wait()
                await asyncio.to_thread(order.append, "handled")

            class Observer(SerializablePlugin):
                def register_event_handlers(self, registry) -> None:
                    registry.register("work", self.handle)

                def handle(self, _event_type, _data) -> None:
                    future = asyncio.run_coroutine_threadsafe(finish_event(), loop)
                    try:
                        future.result(timeout=3)
                    except TimeoutError:
                        future.cancel()
                        raise

                @hook_impl
                def after_session_end(self) -> None:
                    assert asyncio.get_running_loop() is loop
                    order.append("reported")

            async def run_session() -> None:
                async with async_session(plugins=Observer()) as ctx:
                    ctx.event_reporter.report("work", {})

            session_task = asyncio.create_task(run_session())
            try:
                await asyncio.wait_for(handling.wait(), timeout=3)
                if cancel_shutdown:
                    for _ in range(2):
                        session_task.cancel()
                        await asyncio.sleep(0)
                        assert not session_task.done()
                assert order == []
            finally:
                release.set()

            if cancel_shutdown:
                with pytest.raises(asyncio.CancelledError):
                    await asyncio.wait_for(session_task, timeout=3)
            else:
                await asyncio.wait_for(session_task, timeout=3)

            assert order == ["handled", "reported"]

        asyncio.run(check())


class TestNestedSessions:
    """Sessions can be nested; inner overrides outer."""

    def test_inner_overrides_outer(self) -> None:
        with session(backend="inline") as outer:
            assert SessionContext._get() is outer
            assert outer.backend == "inline"

            with session(backend="thread") as inner:
                assert SessionContext._get() is inner
                assert inner.backend == "thread"

            assert SessionContext._get() is outer
            assert outer.backend == "inline"


class TestStopProcessorsErrorHandling:
    """``_stop_processors`` swallows exceptions to avoid masking user errors."""

    def test_backend_manager_stop_exception_swallowed(self) -> None:
        from unittest.mock import MagicMock

        from daglite.session import _stop_processors

        ctx = MagicMock()
        mgr = MagicMock()
        mgr.close.side_effect = RuntimeError("backend stop failed")
        # Should not raise
        _stop_processors(ctx, mgr)

    def test_event_processor_stop_exception_swallowed(self) -> None:
        from unittest.mock import MagicMock

        from daglite.session import _stop_processors

        ctx = MagicMock()
        ctx.event_processor = MagicMock()
        ctx.event_processor.stop.side_effect = RuntimeError("processor stop failed")
        mgr = MagicMock()
        # Should not raise
        _stop_processors(ctx, mgr)
