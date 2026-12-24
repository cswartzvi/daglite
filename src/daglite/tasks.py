"""Defines daglite task decorator, task types, and metadata."""

from __future__ import annotations

import abc
import functools
import inspect
import logging
import sys
import time
from asyncio import CancelledError
from collections.abc import Callable
from collections.abc import Coroutine
from collections.abc import Generator
from contextlib import contextmanager
from dataclasses import dataclass
from dataclasses import field
from typing import (
    Any,
    AsyncIterator,
    Generic,
    Iterator,
    ParamSpec,
    Protocol,
    TypeVar,
    overload,
)
from uuid import UUID
from uuid import uuid4

from pluggy import HookRelay
from pluggy import PluginManager
from typing_extensions import override

from daglite._context import BackendContext
from daglite._context import SessionContext
from daglite._context import SubmitContext
from daglite._context import TaskContext
from daglite._templates import parse_template
from daglite._templates import resolve_template
from daglite.cache.core import CACHE_MISS
from daglite.cache.core import CacheHashFn
from daglite.cache.core import default_cache_hash
from daglite.cache.store import CacheStore
from daglite.exceptions import TaskError
from daglite.plugins._events import TaskPublisher
from daglite.plugins._lifecycle import FailureStage
from daglite.plugins._lifecycle import TaskEvent
from daglite.plugins._lifecycle import TaskPhase

logger = logging.getLogger(__name__)

P = ParamSpec("P")
R = TypeVar("R")

# Built-in template variables available in name templates.
_TEMPLATE_VAR_MAP_INDEX = "map_index"
_TEMPLATE_VAR_ITER_INDEX = "iter_index"
_BUILTIN_TEMPLATE_VARS = {_TEMPLATE_VAR_MAP_INDEX, _TEMPLATE_VAR_ITER_INDEX}


# region Task decorator


class _TaskDecorator(Protocol):
    """Return type for keyword-args form of `task()`."""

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


def task(  # noqa: D417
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
    Creates a daglite task from a sync or async function.

    The decorated function executes immediately on call (no futures, no graph).

    When called inside an active session or workflow it emits events, fires hooks, participates
    in caching.

    Args:
        name: Custom name of the task. Can include `{param}` placeholders for argument values and
            (`{map_index}` for the current map iteration index (if applicable). Defaults to the
            function's `__name__` if not provided. Cannot contain period (`.`) characters.

        description: Description of the task. Defaults to the function's docstring if not provided.

        backend: Backend name for parallel operations. If `None`, inherits from either the active
            session or the default settings backend.

        retries: Number of automatic retries if the wrapped function raises. Errors in
            cache writes or completion hooks do not retry the function.

        timeout: Max execution time in seconds.

        cache: Indicates whether the task participates in caching. Possible values include
            * `False` (default) — no caching.
            * `True` — use `cache_store` or inherit the active cache store.
            * `str` — path to a file based cache store for this task.
            * `CacheStore` instance — use the provided store for this task.

        cache_store: Store or path to use when `cache=True`.

        cache_ttl: Cache time-to-live (TTL) in seconds. This parameter ignored if cache is `False`
            or a store with its own TTL is provided.

        cache_hash: Custom `(func, inputs) -> str` hash function. The default hash function uses
            the function's qualified name and the bound arguments to produce a stable hash. A
            custom hash function can be provided to override this behavior, for example to ignore
            certain arguments or to use a different hashing algorithm. This parameter is ignored if
            caching is disabled.

    Returns:
        A sync or async eager task callable with the original signature.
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

        # Validate name template at decoration time.
        name_placeholders = parse_template(_name)
        if name_placeholders:
            param_names = set(inspect.signature(fn).parameters) | _BUILTIN_TEMPLATE_VARS
            unknown = name_placeholders - param_names
            if unknown:
                raise ValueError(
                    f"Name template '{_name}' references {unknown} which won't be available "
                    f"at runtime. Available placeholders: {sorted(param_names)}."
                )

        # Store original function in module namespace for pickling (process backend)
        if hasattr(fn, "__module__") and hasattr(fn, "__name__"):  # pragma: no branch
            module = sys.modules.get(fn.__module__)
            if module is not None:  # pragma: no branch
                private_name = f"__{fn.__name__}_func__"
                setattr(module, private_name, fn)
                setattr(fn, "__qualname__", private_name)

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


# region Task types


@dataclass(frozen=True)
class TaskMetadata:
    """Lightweight metadata describing the currently executing task."""

    id: UUID
    """Unique identifier for this task invocation."""

    name: str
    """Human-readable task name."""

    backend: str
    """Name of the backend used to execute this task."""

    inputs: dict[str, object] = field(default_factory=dict, kw_only=True)
    """Dictionary of input values passed to the task."""

    description: str | None = field(default=None, kw_only=True)
    """Optional description of the task."""

    map_index: int | None = field(default=None, kw_only=True)
    """Current map iteration index, if applicable."""

    parent_id: UUID | None = field(default=None, kw_only=True)
    """Unique identifier of the parent task, if any."""

    is_async: bool = field(default=False, kw_only=True)
    """Whether the task is an async coroutine function."""

    is_generator: bool = field(default=False, kw_only=True)
    """Whether the task is a generator function (sync or async)."""


@dataclass
class _TaskExecution:
    """
    Coordinate caching, hooks and lifecycle events for one task invocation.

    The sync, async and generator wrappers each create one execution per call.
    The wrapper runs the user function and controls when the task context is
    active. Retries and generator yields share the same ID, start time and context.

    Attributes:
        task: The decorated task and its cache and retry settings.
        context: Task metadata, cache store and start time for this invocation.
        hook: Pluggy relay for synchronous hooks at the execution site.
        publisher: Destination for task snapshots when the session has subscribers.
        stage: Source of a failure if an exception escapes (`cache`, `hook` or `body`).
        attempt: Zero for the initial call, then one for the first retry and so on.
        cache_key: Key computed during lookup and reused when storing a successful result.
    """

    task: _BaseTask[Any, Any]
    context: TaskContext
    hook: HookRelay
    publisher: TaskPublisher | None
    stage: FailureStage = "cache"
    attempt: int = 0
    cache_key: str | None = None

    @property
    def metadata(self) -> TaskMetadata:
        """Return the invocation metadata shared by all attempts and task hooks."""
        return self.context.metadata

    def elapsed(self) -> float:
        """Return seconds since the invocation began, including retries and time between yields."""
        return time.perf_counter() - self.context.timestamp

    def publish(
        self,
        phase: TaskPhase,
        *,
        duration: float | None = None,
        attempt: int | None = None,
        succeeded: bool | None = None,
        error: Exception | None = None,
    ) -> None:
        """
        Queue a snapshot of one task transition for coordinator subscribers.

        Skip event creation when there are no task subscribers.
        Delivery is best effort. The snapshot includes the resolved task name and
        execution location. It omits the input mapping, result, cache key and error text.

        Args:
            phase: Lifecycle transition to report.
            duration: Elapsed seconds for a terminal event.
            attempt: One-based retry number for `retrying` and `retry_finished`.
            succeeded: Outcome of the retry for `retry_finished`.
            error: Exception that triggered a retry or failure. The event records
                its type name and, for `failed`, the stage where it occurred.
        """
        if self.publisher is None:
            return
        self.publisher.send(
            TaskEvent(
                session_id=self.publisher.session_id,
                task_id=self.metadata.id,
                name=self.metadata.name,
                backend=self.metadata.backend,
                parent_id=self.metadata.parent_id,
                map_index=self.metadata.map_index,
                phase=phase,
                duration=duration,
                attempt=attempt,
                succeeded=succeeded,
                error_type=type(error).__name__ if error is not None else None,
                failure_stage=self.stage if phase == "failed" else None,
            )
        )

    def call_hook(self, hook: Callable[..., Any], **kwargs: Any) -> None:
        """
        Run a synchronous hook with this invocation's metadata.

        Leave the stage set to `hook` if the callback raises so `fail()` can
        distinguish the hook error from a task body failure.

        Args:
            hook: Pluggy hook to invoke at the execution site.
            **kwargs: Arguments specific to this hook, such as the result or yield index.
        """
        self.stage = "hook"
        hook(metadata=self.metadata, **kwargs)
        self.stage = "body"

    def start(self) -> Any:
        """
        Check the cache once before running the task body.

        On a hit, run the cache hook and publish `cache_hit` to finish the call.
        Otherwise, publish `started` and run the before-task hook.

        Returns:
            The cached value, including `None`, on a hit. A miss or disabled cache
            returns `CACHE_MISS` to tell the wrapper to run the body.
        """
        store = self.context.cache_store
        if store is not None:
            self.cache_key = self.task._compute_cache_key(self.metadata.inputs)
            cached = store.get(self.cache_key)
            if cached is not CACHE_MISS:
                self.call_hook(self.hook.on_cache_hit, key=self.cache_key, value=cached)
                self.publish("cache_hit", duration=self.elapsed())
                return cached

        self.publish("started")
        self.call_hook(self.hook.before_node_execute)
        return CACHE_MISS

    def retry(self, error: Exception) -> bool:
        """
        Decide whether to run the task body again after it raises.

        If a retry just failed, finish reporting that attempt before checking
        the retry limit. Cache and hook errors bypass this decision.

        Args:
            error: Exception from the most recent call to the task body.

        Returns:
            `True` when the caller should try again. The before-retry hook has
            already run at this point. `False` when the caller should re-raise the error.
        """
        if self.attempt:
            self._finish_retry(False)
        if self.attempt >= self.task.retries:
            return False
        self.attempt += 1
        self.call_hook(self.hook.before_node_retry, attempt=self.attempt, error=error)
        self.publish("retrying", attempt=self.attempt, error=error)
        return True

    def _finish_retry(self, succeeded: bool) -> None:
        self.call_hook(self.hook.after_node_retry, attempt=self.attempt, succeeded=succeeded)
        self.publish(
            "retry_finished",
            attempt=self.attempt,
            succeeded=succeeded,
        )

    def complete(self, result: Any) -> None:
        """
        Finish a successful call or a normally exhausted generator.

        Write the result to the cache when enabled, then run the completion hook.
        A successful retry publishes `retry_finished` before `completed`. If a
        write or hook raises, the invocation fails without repeating the body.

        The completion hook receives the elapsed time measured before the cache
        write. The `completed` event includes time spent on the write and hooks.

        Args:
            result: Value returned by the task, or `None` for an exhausted generator.
        """
        duration = self.elapsed()
        if self.cache_key is not None and self.context.cache_store is not None:
            self.stage = "cache"
            self.context.cache_store.put(self.cache_key, result, ttl=self.task.cache_ttl)
        self.call_hook(self.hook.after_node_execute, result=result, duration=duration)
        if self.attempt:
            self._finish_retry(True)
        self.publish("completed", duration=self.elapsed())

    def fail(self, error: Exception) -> None:
        """
        Report a terminal failure and preserve its original cause.

        For a body failure, run the error hook in task context. If the hook also
        fails, attach a note to the `TaskError`. For cache or hook failures, publish
        `failed` and return so the caller can re-raise the original exception.

        Args:
            error: Exception that ended the invocation.

        Raises:
            TaskError: The task body failed with no retries left. The original
                exception is available as `__cause__`.
        """
        duration = self.elapsed()
        secondary_error = None
        if self.stage == "body":
            try:
                with self.context:
                    self.hook.on_node_error(
                        metadata=self.metadata,
                        error=error,
                        duration=duration,
                    )
            except (Exception, CancelledError) as secondary:
                secondary_error = type(secondary).__name__

        self.publish(
            "failed",
            duration=duration,
            error=error,
        )
        if self.stage == "body":
            message = f"Task {self.metadata.name!r} failed"
            if self.attempt:
                message += f" after {1 + self.attempt} attempts"
            failure = TaskError(f"{message} with error: {error}")
            if secondary_error:
                failure.add_note(f"Task error hook also raised {secondary_error}")
            raise failure from error


@dataclass(frozen=True)
class _BaseTask(abc.ABC, Generic[P, R]):
    """Shared fields and helpers for sync and async eager tasks."""

    func: Callable[..., Any]
    """Wrapped user function."""

    name: str
    """Human-readable task name."""

    description: str | None = None
    """Task description (from docstring or explicit)."""

    backend: str | None = None
    """Preferred backend for parallel operations."""

    retries: int = field(default=0, kw_only=True)
    """Number of automatic retries on failure."""

    timeout: float | None = field(default=None, kw_only=True)
    """Max execution time in seconds."""

    cache: bool | CacheStore | str = field(default=False, kw_only=True)
    """Indicates how the task participates in caching."""

    cache_store: CacheStore | str | None = field(default=None, kw_only=True)
    """Optional cache store override for this task."""

    cache_ttl: int | None = field(default=None, kw_only=True)
    """Cache time-to-live (TTL) in seconds."""

    cache_hash_fn: CacheHashFn | None = field(default=None, kw_only=True)
    """Custom `(func, bound_args) -> str` hash function`."""

    @property
    @abc.abstractmethod
    def is_async(self) -> bool:
        """Whether the wrapped function is a coroutine function."""
        raise NotImplementedError()

    @property
    @abc.abstractmethod
    def is_generator(self) -> bool:
        """Whether the wrapped function is a generator function (sync or async)."""
        raise NotImplementedError()

    @functools.cached_property
    def _name_placeholders(self) -> frozenset[str]:
        """Placeholder names found in `name`, or empty frozenset if none."""
        return parse_template(self.name)

    @functools.cached_property
    def signature(self) -> inspect.Signature:
        """Signature of the underlying function."""
        return inspect.signature(self.func)

    def _bind_args(self, args: tuple[Any, ...], kwargs: dict[str, Any]) -> dict[str, Any]:
        """Resolve positional + keyword args to a flat dict for hashing."""
        try:
            ba = self.signature.bind(*args, **kwargs)
            ba.apply_defaults()
            return dict(ba.arguments)
        except TypeError:
            return kwargs

    def _compute_cache_key(self, bound: dict[str, Any]) -> str:
        hash_fn = self.cache_hash_fn or default_cache_hash
        return hash_fn(self.func, bound)

    def _resolve_name(
        self, bound: dict[str, Any], *, map_index: int | None = None, iter_index: int | None = None
    ) -> str:
        """Returns the task name with resolved placeholders and optional map index."""
        if self._name_placeholders:
            template_vars = self._build_template_vars(
                bound, map_index=map_index, iter_index=iter_index
            )
            resolved = resolve_template(self.name, template_vars)

            # If the template did NOT consume {map_index}, append [index] suffix.
            if map_index is not None and _TEMPLATE_VAR_MAP_INDEX not in self._name_placeholders:
                return f"{resolved}[{map_index}]"

            return resolved
        if map_index is not None:
            return f"{self.name}[{map_index}]"
        return self.name

    def _build_template_vars(
        self, bound: dict[str, Any], *, map_index: int | None = None, iter_index: int | None = None
    ) -> dict[str, Any]:
        """Merge bound args with any non-None built-in template variables."""
        template_vars = {**bound}
        if map_index is not None:
            template_vars[_TEMPLATE_VAR_MAP_INDEX] = map_index
        if iter_index is not None:  # pragma: no cover - reserved for future streaming iteration
            template_vars[_TEMPLATE_VAR_ITER_INDEX] = iter_index
        return template_vars

    @contextmanager
    def _execution(self, *args: Any, **kwargs: Any) -> Generator[_TaskExecution, None, None]:
        """
        Prepare one invocation and handle exceptions that escape its task wrapper.

        The wrapper enters `run.context` separately. A generator can therefore
        restore the caller's context at each yield and re-enter the same task
        context when it resumes or closes.

        The wrapper handles cache hits and successful completion. This context
        manager reports cancellation as `cancelled` and generator exit as `closed`,
        then re-raises each signal. Other exceptions go through `run.fail()`.

        Args:
            *args: Positional arguments passed to the task.
            **kwargs: Keyword arguments passed to the task.

        Yields:
            The execution with its metadata, hooks, event destination and cache store resolved.
        """
        inputs = self._bind_args(args, kwargs)
        parent = TaskContext.get()
        submission = SubmitContext.get()
        backend = BackendContext.get()
        session = SessionContext.get()

        map_index = submission.map_index if submission is not None else None
        metadata = TaskMetadata(
            id=uuid4(),
            name=self._resolve_name(inputs, map_index=map_index),
            backend=_resolve_execution_backend(submission, backend),
            description=self.description,
            inputs=inputs,
            parent_id=parent.metadata.id if parent is not None else None,
            map_index=map_index,
            is_async=self.is_async,
            is_generator=self.is_generator,
        )
        context = TaskContext(metadata=metadata, timestamp=time.perf_counter())
        run = _TaskExecution(
            task=self,
            context=context,
            hook=_resolve_plugin_manager(backend, session).hook,
            publisher=_resolve_task_publisher(backend, session),
        )
        try:
            context.cache_store = _resolve_cache_store(
                self.cache, self.cache_store, backend, session
            )
            yield run
        except CancelledError:
            run.publish("cancelled", duration=run.elapsed())
            raise
        except GeneratorExit:
            run.publish("closed", duration=run.elapsed())
            raise
        except Exception as exc:
            run.fail(exc)
            raise


@dataclass(frozen=True)
class SyncTask(_BaseTask[P, R]):
    """
    Eager task wrapping a synchronous function.

    Calling an instance executes the function immediately and returns its result. When an execution
    context is active, events are emitted and hooks are fired.
    """

    @property
    @override
    def is_async(self) -> bool:
        return False

    @property
    @override
    def is_generator(self) -> bool:
        return False

    def __call__(self, *args: P.args, **kwargs: P.kwargs) -> R:  # noqa: D102
        with self._execution(*args, **kwargs) as run, run.context:
            cached = run.start()
            if cached is not CACHE_MISS:
                return cached

            while True:
                try:
                    result = self.func(*args, **kwargs)
                    break
                except Exception as exc:
                    if not run.retry(exc):
                        raise

            run.complete(result)
            return result


@dataclass(frozen=True)
class SyncTaskStream(_BaseTask[P, R]):
    """Task wrapping a sync generator; yields items lazily."""

    @property
    @override
    def is_async(self) -> bool:
        return False

    @property
    @override
    def is_generator(self) -> bool:
        return True

    def __call__(self, *args: P.args, **kwargs: P.kwargs) -> Iterator[R]:  # noqa: D102
        return self._stream(*args, **kwargs)

    def _stream(self, *args: Any, **kwargs: Any) -> Iterator[Any]:
        with self._execution(*args, **kwargs) as run:
            with run.context:
                run.start()
                stream = self.func(*args, **kwargs)
            try:
                index = 0
                while True:
                    with run.context:
                        try:
                            item = next(stream)
                        except StopIteration:
                            break
                        run.call_hook(run.hook.node_iteration, index=index)
                    yield item
                    index += 1
            finally:
                with run.context:
                    stream.close()
            with run.context:
                run.complete(None)


@dataclass(frozen=True)
class AsyncTask(_BaseTask[P, R]):
    """
    Eager task wrapping an async coroutine function.

    Calling an instance returns a coroutine that the caller must `await`. When an execution context
    is active, events are emitted and hooks are fired.
    """

    @property
    @override
    def is_async(self) -> bool:
        return True

    @property
    @override
    def is_generator(self) -> bool:
        return False

    def __call__(self, *args: P.args, **kwargs: P.kwargs) -> Coroutine[Any, Any, R]:  # noqa: D102
        return self._run(*args, **kwargs)

    async def _run(self, *args: Any, **kwargs: Any) -> R:
        with self._execution(*args, **kwargs) as run, run.context:
            cached = run.start()
            if cached is not CACHE_MISS:
                return cached

            while True:
                try:
                    result = await self.func(*args, **kwargs)
                    break
                except Exception as exc:
                    if not run.retry(exc):
                        raise

            run.complete(result)
            return result


@dataclass(frozen=True)
class AsyncTaskStream(_BaseTask[P, R]):
    """Task wrapping an async generator; yields items lazily."""

    @property
    @override
    def is_async(self) -> bool:
        return True

    @property
    @override
    def is_generator(self) -> bool:
        return True

    def __call__(self, *args: P.args, **kwargs: P.kwargs) -> AsyncIterator[R]:  # noqa: D102
        return self._stream(*args, **kwargs)

    async def _stream(self, *args: Any, **kwargs: Any) -> AsyncIterator[Any]:
        with self._execution(*args, **kwargs) as run:
            with run.context:
                run.start()
                stream = self.func(*args, **kwargs)
            try:
                index = 0
                while True:
                    with run.context:
                        try:
                            item = await anext(stream)
                        except StopAsyncIteration:
                            break
                        run.call_hook(run.hook.node_iteration, index=index)
                    yield item
                    index += 1
            finally:
                with run.context:
                    await stream.aclose()
            with run.context:
                run.complete(None)


# region Task execution context


def _resolve_execution_backend(
    submission: SubmitContext | None, backend: BackendContext | None
) -> str:
    """
    Return the backend running this task, defaulting to `"inline"`.

    A submission can override the worker's backend. Session settings select a pool
    at submission time, so a direct call can still run inline.
    """
    for context in (submission, backend):
        if context is not None and context.backend is not None:
            return context.backend
    return "inline"


def _resolve_plugin_manager(
    backend: BackendContext | None, session: SessionContext | None
) -> PluginManager:
    """Use the worker's task hooks, the session's task hooks, or an empty manager."""
    from daglite.plugins.manager import create_null_plugin_manager
    from daglite.plugins.manager import task_plugin_manager

    for context in (backend, session):
        if context is not None and context.plugin_manager is not None:
            return task_plugin_manager(context.plugin_manager)
    return create_null_plugin_manager()


def _resolve_task_publisher(
    backend: BackendContext | None, session: SessionContext | None
) -> TaskPublisher | None:
    """
    Return the task event publisher for the active backend or session.

    An active backend owns event delivery even when its publisher is `None`.
    """
    context = backend if backend is not None else session
    return context._task_publisher if context is not None else None


def _resolve_cache_store(
    cache: bool | CacheStore | str | None,
    cache_store: CacheStore | str | None,
    backend: BackendContext | None,
    session: SessionContext | None,
) -> CacheStore | None:
    """
    Return the task's cache store, or `None` if caching is disabled or no store is set.

    A store or path passed as `cache` takes precedence over `cache_store`. With
    `cache=True`, an explicit store overrides the backend, session, session settings
    and global settings, in that order.
    """
    from daglite.settings import get_global_settings

    store: CacheStore | str | None
    if isinstance(cache, (CacheStore, str)):
        store = cache
    elif not cache:
        return None
    elif isinstance(cache_store, (CacheStore, str)):
        store = cache_store
    else:
        settings = session.settings if session is not None else None
        store = None
        for source in (backend, session, settings, get_global_settings()):
            if source is not None and source.cache_store is not None:
                store = source.cache_store
                break

    return CacheStore(store) if isinstance(store, str) else store
