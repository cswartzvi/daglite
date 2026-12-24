"""Named decorators for the synchronous and coordinator Pluggy namespaces."""

from __future__ import annotations

import inspect
import logging
from asyncio import CancelledError
from collections.abc import Callable
from collections.abc import Container
from contextlib import suppress
from functools import wraps
from typing import Any, TypeVar, overload

from pluggy import HookimplMarker

from daglite.plugins._lifecycle import EVENT_NAMESPACE
from daglite.plugins._lifecycle import CatalogEvent
from daglite.plugins._lifecycle import TaskEvent

HOOK_NAMESPACE = "daglite"
_event_impl = HookimplMarker(EVENT_NAMESPACE)
_F = TypeVar("_F", bound=Callable[..., Any])
_Plugin = TypeVar("_Plugin")
_Event = TypeVar("_Event", TaskEvent, CatalogEvent)
logger = logging.getLogger(__name__)


def _method_name(method: Callable[..., Any]) -> str:
    return getattr(method, "__qualname__", type(method).__qualname__)


def _ensure_unmarked(method: Callable[..., Any]) -> None:
    # A second Pluggy marker on the same method can silently replace the first.
    if any(hasattr(method, f"{ns}_impl") for ns in (HOOK_NAMESPACE, EVENT_NAMESPACE)):
        raise TypeError(f"Use one Daglite decorator per method on {_method_name(method)}")


class _HookImpl:
    """Guard both bare and configured uses of the legacy Pluggy marker."""

    project_name = HOOK_NAMESPACE
    _marker = HookimplMarker(project_name)

    @overload
    def __call__(self, function: _F, *args: Any, **kwargs: Any) -> _F: ...

    @overload
    def __call__(self, function: None = None, *args: Any, **kwargs: Any) -> Callable[[_F], _F]: ...

    def __call__(
        self, function: _F | None = None, *args: Any, **kwargs: Any
    ) -> _F | Callable[[_F], _F]:
        mark = self._marker(None, *args, **kwargs)

        def apply(method: _F) -> _F:
            _ensure_unmarked(method)
            return mark(method)

        return apply if function is None else apply(function)


hook_impl = _HookImpl()


def reject_reporter(name: str, parameters: Container[str]) -> None:
    """Diagnose the removed argument even when Pluggy would ignore it."""
    if "reporter" in parameters:
        raise TypeError(
            f"{name} requests the removed 'reporter' hook argument. "
            "Remove it and use @event.task on the coordinator to observe task events."
        )


def _parameters(method: Callable[..., Any]) -> tuple[str, ...]:
    if (
        inspect.iscoroutinefunction(method)
        or inspect.isgeneratorfunction(method)
        or inspect.isasyncgenfunction(method)
    ):
        raise TypeError(f"{_method_name(method)} must be a synchronous method")

    # Pluggy supplies only required positional parameters. Reject parameters
    # it would silently omit before registering a partially working plugin.
    parameters = inspect.signature(method).parameters
    reject_reporter(_method_name(method), parameters)
    if next(iter(parameters), None) != "self":
        raise TypeError(f"{_method_name(method)} must be an instance method with self first")
    for param in parameters.values():
        if param.kind not in (param.POSITIONAL_ONLY, param.POSITIONAL_OR_KEYWORD) or (
            param.default is not param.empty
        ):
            raise TypeError(
                f"{_method_name(method)} requires positional arguments without defaults"
            )
    return tuple(parameters)


class _NamedHook:
    def __init__(self, spec: str) -> None:
        self.spec = spec

    def __call__(self, method: _F) -> _F:
        _parameters(method)
        return hook_impl(method, specname=self.spec)


def _subscriber(
    family: str, method: Callable[[_Plugin, _Event], None]
) -> Callable[[_Plugin, _Event], None]:
    _ensure_unmarked(method)
    if _parameters(method) != ("self", "event"):
        raise TypeError(f"@event.{family} expects {_method_name(method)}(self, event)")

    # Protect each subscription individually. An exception escaping to
    # Pluggy would skip every remaining subscriber to this event.
    @wraps(method)
    def guarded(self: _Plugin, event: _Event) -> None:
        try:
            method(self, event)
        except (Exception, CancelledError, SystemExit):
            # A subscriber or its diagnostic handler can exit the consumer thread.
            with suppress(Exception, CancelledError, SystemExit):
                logger.exception("Error in @event.%s subscriber %s", family, _method_name(method))

    return _event_impl(guarded, specname=family)


class _Hooks:
    """Synchronous operations on the session caller or task execution site."""

    before_session_start = _NamedHook("before_session_start")
    after_session_end = _NamedHook("after_session_end")
    before_task = _NamedHook("before_node_execute")
    after_task = _NamedHook("after_node_execute")
    on_task_error = _NamedHook("on_node_error")
    before_retry = _NamedHook("before_node_retry")
    after_retry = _NamedHook("after_node_retry")
    on_cache_hit = _NamedHook("on_cache_hit")
    on_task_yield = _NamedHook("node_iteration")


class _Events:
    """Subscriptions on the session's coordinator thread."""

    @staticmethod
    def task(method: Callable[[_Plugin, TaskEvent], None]) -> Callable[[_Plugin, TaskEvent], None]:
        """Observe task transitions on the coordinator."""
        return _subscriber("task", method)

    @staticmethod
    def catalog(
        method: Callable[[_Plugin, CatalogEvent], None],
    ) -> Callable[[_Plugin, CatalogEvent], None]:
        """Observe catalog I/O on the coordinator."""
        return _subscriber("catalog", method)


hook = _Hooks()
event = _Events()
