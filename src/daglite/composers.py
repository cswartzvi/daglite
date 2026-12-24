"""Functions for composing tasks for various execution patterns."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from collections.abc import Callable
from collections.abc import Coroutine
from collections.abc import Iterable
from collections.abc import Iterator
from typing import Any, TypeVar, overload

from daglite._context import SubmitContext
from daglite._context import TaskContext

R = TypeVar("R")


# region Public API


@overload
def map_tasks(  # type: ignore[overload-overlap]
    task: Callable[..., AsyncIterator[R]], *iterables: Iterable[Any], backend: str | None = None
) -> list[list[R]]: ...


@overload
def map_tasks(  # type: ignore[overload-overlap]
    task: Callable[..., Iterator[R]], *iterables: Iterable[Any], backend: str | None = None
) -> list[list[R]]: ...


@overload
def map_tasks(
    task: Callable[..., R], *iterables: Iterable[Any], backend: str | None = None
) -> list[R]: ...


def map_tasks(
    task: Callable[..., Any], *iterables: Iterable[Any], backend: str | None = None
) -> list[Any]:
    """
    Map a task across iterables using the active backend.

    Each item is executed as a separate task call with full event emission and hook dispatch (if
    a session is active). Async tasks are transparently wrapped with `asyncio.run` so that they can
    be dispatched to backends that execute callables in worker threads or processes.

    Args:
        task: Task to be mapped. Must be a `@task`-decorated callable, either sync or async.
        *iterables: Iterables whose elements are zipped and unpacked as arguments to `task`.
        backend: Backend override. `None` inherits from the active session or global settings.

    Returns:
        Ordered list of results, one per zipped item tuple.

    Raises:
        TypeError: If *task* is not a `@task`-decorated callable.
    """
    from daglite.backends.manager import BackendManager

    callable_task = _make_backend_callable(task, "map_tasks")

    # Avoid over-saturation: nested maps default to inline when no explicit backend is given.
    if backend is None and TaskContext.get() is not None:
        backend = "inline"

    items = list(zip(*iterables))
    if not items:
        return []

    instance = BackendManager.get_active().get(backend)
    futures = [instance.submit(callable_task, args, map_index=i) for i, args in enumerate(items)]

    return [f.result() for f in futures]


@overload
async def gather_tasks(  # type: ignore[overload-overlap]
    task: Callable[..., AsyncIterator[R]],
    *iterables: Iterable[Any],
    backend: str | None = None,
) -> list[list[R]]: ...


@overload
async def gather_tasks(
    task: Callable[..., Coroutine[Any, Any, R]],
    *iterables: Iterable[Any],
    backend: str | None = None,
) -> list[R]: ...


@overload
async def gather_tasks(
    task: Callable[..., R], *iterables: Iterable[Any], backend: str | None = None
) -> list[R]: ...


async def gather_tasks(
    task: Callable[..., Any], *iterables: Iterable[Any], backend: str | None = None
) -> list[Any]:
    """
    Gather async tasks concurrently across iterables using `asyncio.gather`.

    On failure or cancellation, cancel unfinished calls and wait for their cleanup before
    propagating the original error.

    Args:
        task: An async `@task`-decorated callable.
        *iterables: Iterables whose elements are zipped and unpacked as arguments to `task`.
        backend: Backend override. `None` inherits from the active session or global settings.

    Returns:
        Ordered list of results, one per zipped item tuple.

    Raises:
        TypeError: If *task* is not a `@task`-decorated callable or is not async.
    """
    task = _ensure_task(task, "gather_tasks")

    if not getattr(task, "is_async", False):
        raise TypeError(
            "`gather_tasks` requires an async `@task`. Use `map_tasks` for sync tasks, or make "
            "your task async."
        )

    items = list(zip(*iterables))

    if not items:
        return []

    children = [
        asyncio.create_task(_async_indexed_call(task, i, args)) for i, args in enumerate(items)
    ]
    group = asyncio.gather(*children)
    try:
        # Handle caller cancellation here so a child's cleanup cannot replace it.
        return list(await asyncio.shield(group))
    except BaseException:
        for child in children:
            child.cancel()
        # The group may still be pending, or may have failed before its siblings finished.
        cleanup = asyncio.gather(group, *children, return_exceptions=True)
        while not cleanup.done():
            try:
                await asyncio.shield(cleanup)
            except asyncio.CancelledError:
                continue
        raise


# region Internals


def _ensure_task(func: Callable[..., Any], func_name: str) -> Any:
    """
    Ensure *func* is a daglite `@task`-decorated callable.

    If a plain callable is passed it is automatically wrapped with the default `@task` settings.
    Non-callable objects raise `TypeError`.
    """
    from daglite.tasks import AsyncTask
    from daglite.tasks import AsyncTaskStream
    from daglite.tasks import SyncTask
    from daglite.tasks import SyncTaskStream

    if isinstance(func, (SyncTask, AsyncTask, SyncTaskStream, AsyncTaskStream)):
        return func

    if callable(func):
        from daglite.tasks import task

        return task(func)

    raise TypeError(
        f"`{func_name}` expects a callable or `@task`-decorated function, "
        f"got {type(func).__name__!r}."
    )


class _AsyncWrapper:
    """Picklable wrapper that runs an async task synchronously via ``asyncio.run``."""

    def __init__(self, task: Any) -> None:
        self._task = task

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        return asyncio.run(self._task(*args, **kwargs))


class _GeneratorWrapper:
    """Picklable wrapper that collects a generator task's yields into a list."""

    def __init__(self, task: Any) -> None:
        self._task = task

    def __call__(self, *args: Any, **kwargs: Any) -> list[Any]:
        return list(self._task(*args, **kwargs))


class _AsyncGeneratorWrapper:
    """Picklable wrapper that collects async generator yields into a list via ``asyncio.run``."""

    def __init__(self, task: Any) -> None:
        self._task = task

    def __call__(self, *args: Any, **kwargs: Any) -> list[Any]:
        async def _collect() -> list[Any]:
            return [item async for item in self._task(*args, **kwargs)]

        return asyncio.run(_collect())


def _make_backend_callable(func: Callable[..., Any], func_name: str) -> Callable[..., Any]:
    """
    Validate *func* as a task and return a sync callable suitable for backend pool submission.

    Plain callables are auto-wrapped with ``@task``.  Async tasks are wrapped with
    ``asyncio.run`` so they can run in worker threads/processes.  Generator tasks are
    wrapped to collect yields into a list.  Wrappers are picklable for process backends.
    """
    task = _ensure_task(func, func_name)

    is_async = getattr(task, "is_async", False)
    is_gen = getattr(task, "is_generator", False)

    if is_async and is_gen:
        return _AsyncGeneratorWrapper(task)
    if is_async:
        return _AsyncWrapper(task)
    if is_gen:
        return _GeneratorWrapper(task)
    return task


async def _async_indexed_call(task: Callable[..., Any], index: int, args: tuple[Any, ...]) -> Any:
    """
    Run a gathered item with its own map index and the enclosing submission's backend.

    Preserve an unset submission backend so task metadata can inherit the worker's
    backend or fall back to inline execution.
    """
    outer = SubmitContext.get()
    with SubmitContext(map_index=index, backend=outer.backend if outer is not None else None):
        if getattr(task, "is_generator", False):
            return [item async for item in task(*args)]
        return await task(*args)
