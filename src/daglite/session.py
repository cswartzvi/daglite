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

import logging
import time
from collections.abc import AsyncIterator
from collections.abc import Callable
from collections.abc import Iterator
from contextlib import ExitStack
from contextlib import asynccontextmanager
from contextlib import contextmanager
from functools import partial
from typing import Any
from uuid import uuid4

from pluggy import PluginManager

from daglite._context import SessionContext
from daglite.cache.store import CacheStore
from daglite.plugins.base import SerializablePlugin
from daglite.plugins.events import EventProcessor
from daglite.settings import DagliteSettings

logger = logging.getLogger(__name__)


# region session


@contextmanager
def session(
    *,
    backend: str | None = None,
    cache_store: str | CacheStore | None = None,
    plugins: SerializablePlugin | list[SerializablePlugin] | None = None,
    settings: DagliteSettings | None = None,
) -> Iterator[SessionContext]:
    """
    Synchronous context manager that sets up an execution context.

    Args:
        backend: Name of the backend to default. If `None` uses `settings.backend`.
        cache_store: Cache store configuration. Can be a `CacheStore` or a string path.
        plugins: Extra plugin instances for this session only.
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
    with ctx:
        with _processors_context(ctx):
            yield ctx


@asynccontextmanager
async def async_session(
    *,
    backend: str | None = None,
    cache_store: str | CacheStore | None = None,
    plugins: SerializablePlugin | list[SerializablePlugin] | None = None,
    settings: DagliteSettings | None = None,
) -> AsyncIterator[SessionContext]:
    """
    Async context manager that sets up an eager execution context.

    Args:
        backend: Name of the backend to default. If `None` uses `settings.backend`.
        cache_store: Cache store configuration. Can be a `CacheStore` or a string path.
        plugins: Extra plugin instances for this session only.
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
    with ctx:
        with _processors_context(ctx):
            yield ctx


# region Internals


def _build_context(
    *,
    backend: str | None,
    cache_store: str | CacheStore | None,
    plugins: list[SerializablePlugin] | None,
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


def _setup_plugins(plugins: list[Any]) -> tuple[PluginManager, EventProcessor]:
    """
    Creates a plugin manager and event processor for this session.

    Follows the same pattern as `engine._setup_plugin_system`.
    """
    from daglite.plugins.events import EventProcessor
    from daglite.plugins.events import EventRegistry
    from daglite.plugins.manager import build_plugin_manager

    registry = EventRegistry()
    plugin_manager = build_plugin_manager(plugins, registry)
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
def _processors_context(ctx: SessionContext) -> Iterator[None]:
    """Context manager that starts and stops the event processor and backend manager."""
    from daglite.backends.manager import BackendManager

    mgr = BackendManager(session=ctx, settings=ctx.settings)
    token = mgr.activate()
    started_at: float | None = None
    body_failed = False
    try:
        try:
            if ctx.event_processor is not None:  # pragma: no branch
                ctx.event_processor.start()
            t0 = time.perf_counter()
            ctx.plugin_manager.hook.before_session_start(session_id=ctx.session_id)
            started_at = t0
            yield
        except BaseException:
            body_failed = True
            raise
        finally:
            _stop_processors(ctx, mgr)
            if started_at is not None:
                duration = time.perf_counter() - started_at
                try:
                    ctx.plugin_manager.hook.after_session_end(
                        session_id=ctx.session_id, duration=duration
                    )
                except Exception:
                    if not body_failed:
                        raise
                    logger.exception("Session end hook failed while handling a session error")
    finally:
        _stop_resource("backend manager", partial(mgr.deactivate, token))


def _stop_processors(ctx: SessionContext, mgr: Any) -> None:
    """Stop backends before the event processor that receives their events."""
    with ExitStack() as cleanup:
        if ctx.event_processor is not None:  # pragma: no branch
            cleanup.callback(_stop_resource, "event processor", ctx.event_processor.stop)
        cleanup.callback(_stop_resource, "backend manager", mgr.close)


def _stop_resource(name: str, stop: Callable[[], None]) -> None:
    """Log ordinary cleanup errors without replacing a session error."""
    try:
        stop()
    except Exception:
        logger.exception("Failed to stop %s", name)
