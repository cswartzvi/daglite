"""Concrete task implementations for synchronous and asynchronous callables."""

from __future__ import annotations

from collections.abc import AsyncGenerator
from collections.abc import AsyncIterator
from collections.abc import Callable
from collections.abc import Coroutine
from collections.abc import Generator
from collections.abc import Iterator
from dataclasses import dataclass
from itertools import count
from typing import Any, ParamSpec, TypeVar

from typing_extensions import override

from daglite.cache.core import CACHE_MISS
from daglite.tasks._base import Task
from daglite.tasks._execution import TaskExecution
from daglite.tasks._execution import UnsupportedStreamSend
from daglite.tasks._execution import task_execution

P = ParamSpec("P")
R = TypeVar("R")


@dataclass(frozen=True)
class SyncTask(Task[P, R]):
    """
    Wraps a synchronous function as a task.

    Calling the task returns a cached result on a hit. Otherwise, the caller
    runs the function in the task context and receives its result.
    """

    @property
    @override
    def is_async(self) -> bool:
        return False

    @property
    @override
    def is_generator(self) -> bool:
        return False

    @override
    def __call__(self, *args: P.args, **kwargs: P.kwargs) -> R:
        with task_execution(self, *args, **kwargs) as run, run.context:  # enter task context
            cached = run.start()
            if cached is not CACHE_MISS:
                return cached

            result = self._call_with_retries(run, args, kwargs)
            run.complete(result)
            return result

    def _call_with_retries(
        self,
        run: TaskExecution,
        args: tuple[Any, ...],
        kwargs: dict[str, Any],
    ) -> R:
        """Calls the task body and re-raises the last exception when retries are exhausted."""
        while True:
            try:
                return self.func(*args, **kwargs)
            except Exception as exc:
                if not run.retry(exc):
                    raise


@dataclass(frozen=True)
class AsyncTask(Task[P, Coroutine[Any, Any, R]]):
    """
    Wraps a coroutine function as a task.

    Calling the task returns a coroutine. Awaiting or scheduling it starts the
    invocation, including any cache lookup and task hooks.
    """

    @property
    @override
    def is_async(self) -> bool:
        return True

    @property
    @override
    def is_generator(self) -> bool:
        return False

    @override
    def __call__(self, *args: P.args, **kwargs: P.kwargs) -> Coroutine[Any, Any, R]:
        return self._run(*args, **kwargs)

    async def _run(self, *args: Any, **kwargs: Any) -> R:
        """Returns a cached result or awaits the task body and reports completion."""
        with task_execution(self, *args, **kwargs) as run, run.context:  # enter task context
            cached = run.start()
            if cached is not CACHE_MISS:
                return cached

            result = await self._call_with_retries(run, args, kwargs)
            run.complete(result)
            return result

    async def _call_with_retries(
        self,
        run: TaskExecution,
        args: tuple[Any, ...],
        kwargs: dict[str, Any],
    ) -> R:
        """Awaits the task body and re-raises the last exception when retries are exhausted."""
        while True:
            try:
                return await self.func(*args, **kwargs)
            except Exception as exc:
                if not run.retry(exc):
                    raise


@dataclass(frozen=True)
class SyncTaskStream(Task[P, Iterator[R]]):
    """
    Wraps a generator function as a task that starts on first iteration.

    `send(None)` advances the stream like `next()`. Sending any other value after
    a yield closes the stream and raises `TypeError`. The wrapper discards the
    generator's return value and does not forward `throw()`.

    The iterator restores the caller's context before each yield. Calling `close()`
    after a yield runs the generator's cleanup in the task context.
    """

    func: Callable[P, Generator[R, None, None]]

    @property
    @override
    def is_async(self) -> bool:
        return False

    @property
    @override
    def is_generator(self) -> bool:
        return True

    @override
    def __call__(self, *args: P.args, **kwargs: P.kwargs) -> Iterator[R]:
        return self._stream(*args, **kwargs)

    def _stream(self, *args: Any, **kwargs: Any) -> Generator[Any, object, None]:
        """Advances the generator in the task context and yields in the caller's context."""
        with task_execution(self, *args, **kwargs) as run:
            with run.context:
                run.start()
                stream = self.func(*args, **kwargs)
            try:
                end = object()  # sentinel for end of stream
                for index in count():
                    with run.context:
                        item = next(stream, end)
                        if item is end:
                            break
                        run.call_hook(run.hook.node_iteration, index=index)

                    # Yielding inside run.context would leak the task context to the caller.
                    sent = yield item
                    if sent is not None:
                        raise UnsupportedStreamSend
            finally:
                with run.context:
                    stream.close()
            with run.context:
                run.complete(None)


@dataclass(frozen=True)
class AsyncTaskStream(Task[P, AsyncIterator[R]]):
    """
    Wraps an async generator function as a task that starts on first async iteration.

    `asend(None)` advances the stream like `anext()`. Sending any other value
    after a yield closes the stream and raises `TypeError`. The wrapper does
    not forward `athrow()` to the async generator.

    The async iterator restores the caller's context before each yield. Awaiting
    `aclose()` after a yield runs the generator's cleanup in the task context.
    """

    func: Callable[P, AsyncGenerator[R, None]]

    @property
    @override
    def is_async(self) -> bool:
        return True

    @property
    @override
    def is_generator(self) -> bool:
        return True

    @override
    def __call__(self, *args: P.args, **kwargs: P.kwargs) -> AsyncIterator[R]:
        return self._stream(*args, **kwargs)

    async def _stream(self, *args: Any, **kwargs: Any) -> AsyncGenerator[Any, object]:
        """Advances the async generator in the task context and yields in the caller's context."""
        with task_execution(self, *args, **kwargs) as run:
            with run.context:
                run.start()
                stream = self.func(*args, **kwargs)
            try:
                end = object()  # sentinel for end of stream
                for index in count():
                    with run.context:
                        item = await anext(stream, end)
                        if item is end:
                            break
                        run.call_hook(run.hook.node_iteration, index=index)

                    # Yielding inside run.context would leak the task context to the caller.
                    sent = yield item
                    if sent is not None:
                        raise UnsupportedStreamSend
            finally:
                with run.context:
                    await stream.aclose()
            with run.context:
                run.complete(None)
