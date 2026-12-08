"""
Managed execution contexts for eager tasks.

The `session` context manager sets up backend, cache, plugin, and event
infrastructure so that eager tasks automatically participate in caching,
hook dispatch, and event reporting. Workflows use `session`
internally; notebooks and scripts can use it directly.

Three tiers of usage::

    # 1. Bare call — no context, inline defaults, no reporters
    result = add(x=1, y=2)

    # 2. session — managed context for notebooks / scripts
    with session(backend="thread", cache_store=".cache"):
        a = add(x=1, y=2)


    # 3. @workflow — named, CLI-discoverable entry point
    @workflow
    def my_pipeline(x: int):
        return add(x=x, y=1)


    my_pipeline.run(x=5)
"""

from __future__ import annotations

import asyncio
import logging
import time
from collections.abc import AsyncIterator
from collections.abc import Callable
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from contextlib import asynccontextmanager
from contextlib import contextmanager
from contextvars import copy_context
from functools import partial
from typing import TYPE_CHECKING, Any
from uuid import uuid4

from pluggy import PluginManager

from daglite._context import SessionContext
from daglite.cache.store import CacheStore
from daglite.plugins.events import EventProcessor
from daglite.settings import DagliteSettings

if TYPE_CHECKING:
    from daglite.backends.manager import BackendManager

logger = logging.getLogger(__name__)


# region session


@contextmanager
def session(
    *,
    backend: str | None = None,
    cache_store: str | CacheStore | None = None,
    plugins: object | None = None,
    settings: DagliteSettings | None = None,
) -> Iterator[SessionContext]:
    """
    Synchronous context manager that sets up an execution context.

    Args:
        backend: Name of the backend to default. If `None` uses `settings.backend`.
        cache_store: Cache store configuration. Can be a `CacheStore` or a string path.
        plugins: A plugin instance, named registration, or list for this session only.
        settings: A `DagliteSettings` override. Falls back to the global settings singleton.

    Yields:
        The active `SessionContext` for the duration of the block.
    """
    plugins = plugins if isinstance(plugins, list) else [plugins] if plugins is not None else []
    ctx = _build_context(
        backend=backend,
        cache_store=cache_store,
        plugins=plugins,
        settings=settings,
    )
    with ctx, _active_backend_manager(ctx) as mgr, ExitStack() as reporting:
        try:
            reporting.enter_context(_session_reporting(ctx))
            yield ctx
        finally:
            _stop_processors(ctx, mgr)


@asynccontextmanager
async def async_session(
    *,
    backend: str | None = None,
    cache_store: str | CacheStore | None = None,
    plugins: object | None = None,
    settings: DagliteSettings | None = None,
) -> AsyncIterator[SessionContext]:
    """
    Async context manager that sets up an eager execution context.

    Args:
        backend: Name of the backend to default. If `None` uses `settings.backend`.
        cache_store: Cache store configuration. Can be a `CacheStore` or a string path.
        plugins: A plugin instance, named registration, or list for this session only.
        settings: A `DagliteSettings` override. Falls back to the global settings singleton.

    Yields:
        The active `SessionContext` for the duration of the block.
    """
    plugins = plugins if isinstance(plugins, list) else [plugins] if plugins is not None else []
    ctx = _build_context(
        backend=backend,
        cache_store=cache_store,
        plugins=plugins,
        settings=settings,
    )
    with ctx, _active_backend_manager(ctx) as mgr, ExitStack() as reporting:
        try:
            reporting.enter_context(_session_reporting(ctx))
            yield ctx
        finally:
            await _stop_processors_async(ctx, mgr)


# region Internals


def _build_context(
    *,
    backend: str | None,
    cache_store: str | CacheStore | None,
    plugins: list[object] | None,
    settings: DagliteSettings | None,
) -> SessionContext:
    """Assemble a session context from the provided arguments and global defaults."""
    from daglite.plugins.reporters import DirectEventReporter
    from daglite.settings import get_global_settings

    timestamp = time.perf_counter()

    settings = settings if settings is not None else get_global_settings()
    backend = backend if backend is not None else settings.backend

    plugin_manager, event_processor = _setup_plugins(plugins or [])
    session_id = uuid4()
    event_reporter = DirectEventReporter(callback=event_processor.dispatch, session_id=session_id)

    cache_store = _resolve_cache_store(cache_store, settings)

    context = SessionContext(
        plugin_manager=plugin_manager,
        event_reporter=event_reporter,
        session_id=session_id,
        backend=backend,
        cache_store=cache_store,
        settings=settings,
        event_processor=event_processor,
        timestamp=timestamp,
    )

    return context


def _setup_plugins(plugins: list[object]) -> tuple[PluginManager, EventProcessor]:
    """
    Creates a plugin manager and event processor for this session.

    Follows the same pattern as `engine._setup_plugin_system`.
    """
    from daglite.logging.plugin import _register_worker_log_receiver
    from daglite.plugins.events import EventProcessor
    from daglite.plugins.events import EventRegistry
    from daglite.plugins.manager import build_plugin_manager

    registry = EventRegistry()
    plugin_manager = build_plugin_manager(plugins, registry)
    _register_worker_log_receiver(
        registry, (plugin for _, plugin in plugin_manager.list_name_plugin())
    )
    event_processor = EventProcessor(registry)
    return plugin_manager, event_processor


def _resolve_cache_store(cache: str | CacheStore | None, settings: Any) -> CacheStore | None:
    """Resolves the cache argument into a `CacheStore` or `None`."""
    from daglite.cache.store import CacheStore

    if cache is None:
        cache = getattr(settings, "cache_store", None)
        if cache is None:
            return None

    if isinstance(cache, CacheStore):
        return cache

    if isinstance(cache, str):  # pragma: no branch
        return CacheStore(cache)


@contextmanager
def _active_backend_manager(ctx: SessionContext) -> Iterator[BackendManager]:
    """Keep the session manager active through final reporting."""
    from daglite.backends.manager import BackendManager

    mgr = BackendManager(session=ctx, settings=ctx.settings)
    token = mgr.activate()
    try:
        yield mgr
    finally:
        _stop_resource("backend manager", partial(mgr.deactivate, token))


@contextmanager
def _session_reporting(ctx: SessionContext) -> Iterator[None]:
    """Pair the session hooks with event processing active at startup."""
    if ctx.event_processor is not None:  # pragma: no branch
        ctx.event_processor.start()
    started_at = time.perf_counter()
    ctx.plugin_manager.hook.before_session_start(session_id=ctx.session_id)
    body_failed = False
    try:
        yield
    except BaseException:
        body_failed = True
        raise
    finally:
        duration = time.perf_counter() - started_at
        try:
            ctx.plugin_manager.hook.after_session_end(session_id=ctx.session_id, duration=duration)
        except Exception:
            if not body_failed:
                raise
            logger.exception("Session end hook failed while handling a session error")


def _stop_processors(ctx: SessionContext, mgr: BackendManager) -> None:
    """Stop backends before the event processor that receives their events."""
    with ExitStack() as cleanup:
        if ctx.event_processor is not None:  # pragma: no branch
            cleanup.callback(_stop_resource, "event processor", ctx.event_processor.stop)
        cleanup.callback(_stop_resource, "backend manager", mgr.close)


async def _stop_processors_async(ctx: SessionContext, mgr: BackendManager) -> None:
    """Allow handlers to use the session loop and its default executor during cleanup."""
    loop = asyncio.get_running_loop()
    stop = partial(_stop_processors, ctx, mgr)
    cancelled: asyncio.CancelledError | None = None
    # Work scheduled by an event handler can need the loop's default executor.
    with ThreadPoolExecutor(max_workers=1, thread_name_prefix="DagliteShutdown") as executor:
        cleanup = loop.run_in_executor(executor, copy_context().run, stop)
        while not cleanup.done():
            try:
                await asyncio.shield(cleanup)
            except asyncio.CancelledError as exc:
                cancelled = exc
        cleanup.result()

    if cancelled is not None:
        raise cancelled


def _stop_resource(name: str, stop: Callable[[], None]) -> None:
    """Log ordinary cleanup errors without replacing a session error."""
    try:
        stop()
    except Exception:
        logger.exception("Failed to stop %s", name)
