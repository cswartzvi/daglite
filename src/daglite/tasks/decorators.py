"""Task decorator for functions, coroutines and generators."""

from __future__ import annotations

import inspect
import sys
from collections.abc import AsyncIterator
from collections.abc import Callable
from collections.abc import Coroutine
from collections.abc import Iterator
from typing import Any, ParamSpec, Protocol, TypeVar, overload

from daglite.cache import CacheStore
from daglite.cache.core import CacheHashFn
from daglite.tasks._base import validate_task_name
from daglite.tasks.core import AsyncTask
from daglite.tasks.core import AsyncTaskStream
from daglite.tasks.core import SyncTask
from daglite.tasks.core import SyncTaskStream

P = ParamSpec("P")
R = TypeVar("R")


class _TaskDecorator(Protocol):
    """Type of the configured decorator returned by `task(...)`."""

    @overload
    def __call__(  # type: ignore[overload-overlap]
        self, func: Callable[P, AsyncIterator[R]], /
    ) -> AsyncTaskStream[P, R]: ...

    @overload
    def __call__(  # type: ignore[overload-overlap]
        self, func: Callable[P, Iterator[R]], /
    ) -> SyncTaskStream[P, R]: ...

    @overload
    def __call__(self, func: Callable[P, Coroutine[Any, Any, R]], /) -> AsyncTask[P, R]: ...

    @overload
    def __call__(self, func: Callable[P, R], /) -> SyncTask[P, R]: ...

    def __call__(self, func: Any, /) -> Any: ...


@overload
def task(  # type: ignore[overload-overlap]
    func: Callable[P, AsyncIterator[R]], /
) -> AsyncTaskStream[P, R]: ...


@overload
def task(  # type: ignore[overload-overlap]
    func: Callable[P, Iterator[R]], /
) -> SyncTaskStream[P, R]: ...


@overload
def task(  # type: ignore[overload-overlap]
    func: Callable[P, Coroutine[Any, Any, R]], /
) -> AsyncTask[P, R]: ...


@overload
def task(func: Callable[P, R], /) -> SyncTask[P, R]: ...


@overload
def task(
    *,
    name: str | None = None,
    description: str | None = None,
    backend: str | None = None,
    retries: int = 0,
    timeout: float | None = None,
    cache: bool | CacheStore | str = False,
    cache_store: CacheStore | str | None = None,
    cache_ttl: int | None = None,
    cache_hash: CacheHashFn | None = None,
) -> _TaskDecorator: ...


def task(
    func: Any = None,
    *,
    name: str | None = None,
    description: str | None = None,
    backend: str | None = None,
    retries: int = 0,
    timeout: float | None = None,
    cache: bool | CacheStore | str = False,
    cache_store: CacheStore | str | None = None,
    cache_ttl: int | None = None,
    cache_hash: CacheHashFn | None = None,
) -> Any:
    """
    Wraps a function as a task using `@task` or `@task(...)`.

    A regular function runs on call. A coroutine task starts when its coroutine
    is awaited or scheduled. A generator task returns a sync or async iterator
    whose first iteration starts the task.

    Task hooks run where the task executes. Sessions with task subscribers also
    receive lifecycle events. Only task body failures trigger retries. If the
    final attempt fails, Daglite raises `TaskError` with the original exception
    as its cause.

    Args:
        func: Function to wrap. Omitting it returns a configured decorator.
        name: Name template, defaulting to the function's name. Placeholders
            such as `{table}` in `load_{table}` expand to argument values. Mapped
            calls append `[i]` unless the template already includes `{map_index}`.
        description: Task description, defaulting to the function's docstring.
        backend: Backend preference stored on the task. For mapped calls,
            `map_tasks` selects the backend independently using its own
            `backend` argument and defaults.
        retries: Number of additional attempts after the task body raises an exception.
        timeout: Requested timeout in seconds. Daglite currently records this value
            without enforcing a deadline.
        cache: `False` disables caching. `True` uses `cache_store` or inherits a store.
            A `CacheStore` instance or path string here takes precedence over `cache_store`.
        cache_store: Store or path to use when `cache=True`.
        cache_ttl: Lifetime in seconds passed to the store when writing a result.
            The built-in store keeps entries indefinitely when this is `None`.
        cache_hash: Callable that takes the wrapped function and its bound arguments
            and returns a cache key. The default hashes the arguments and function
            source, falling back to the qualified name when source is unavailable.

    Returns:
        A task wrapper for `func`, or a decorator when `func` is omitted. The
        wrapper exposes the original function's signature as `.signature`.

    Raises:
        TypeError: The decorated object is a class or is not callable.
        ValueError: The name template is invalid or references an unknown placeholder,
            or a generator task requests caching, retries or a timeout.
    """

    def decorator(
        fn: Callable[..., Any],
    ) -> (
        SyncTask[Any, Any]
        | AsyncTask[Any, Any]
        | SyncTaskStream[Any, Any]
        | AsyncTaskStream[Any, Any]
    ):
        if inspect.isclass(fn) or not callable(fn):
            raise TypeError("`@task` can only be applied to callable functions.")

        _name = name if name is not None else getattr(fn, "__name__", "unnamed_task")
        _description = description if description is not None else getattr(fn, "__doc__", "") or ""
        validate_task_name(_name, fn)

        # Resolve task based on function type
        is_sync_gen = inspect.isgeneratorfunction(fn)
        is_async_gen = inspect.isasyncgenfunction(fn)
        if is_sync_gen or is_async_gen:
            if cache:
                raise ValueError("Caching is not supported for generator tasks.")
            if retries > 0:
                raise ValueError("Retries are not supported for generator tasks.")
            if timeout is not None:
                raise ValueError("Timeouts are not supported for generator tasks.")
            if is_sync_gen:
                cls = SyncTaskStream
            else:
                cls = AsyncTaskStream
        elif inspect.iscoroutinefunction(fn):
            cls = AsyncTask
        else:
            cls = SyncTask

        # Store original function in module namespace for pickling (process backend)
        if hasattr(fn, "__module__") and hasattr(fn, "__name__"):  # pragma: no branch
            module = sys.modules.get(fn.__module__)
            if module is not None:  # pragma: no branch
                private_name = f"__{fn.__name__}_func__"
                setattr(module, private_name, fn)
                setattr(fn, "__qualname__", private_name)

        return cls(
            func=fn,
            name=_name,
            description=_description,
            backend=backend,
            retries=retries,
            timeout=timeout,
            cache=cache,
            cache_store=cache_store,
            cache_ttl=cache_ttl,
            cache_hash_fn=cache_hash,
        )

    if func is not None:
        return decorator(func)
    return decorator
