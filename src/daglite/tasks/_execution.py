"""Execution lifecycle for individual task invocations."""

from __future__ import annotations

import time
from asyncio import CancelledError
from collections.abc import Callable
from collections.abc import Generator
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any
from uuid import uuid4

from pluggy import HookRelay
from pluggy import PluginManager

from daglite._context import BackendContext
from daglite._context import SessionContext
from daglite._context import SubmitContext
from daglite._context import TaskContext
from daglite.cache import CacheStore
from daglite.cache.core import CACHE_MISS
from daglite.exceptions import TaskError
from daglite.plugins._events import TaskPublisher
from daglite.plugins._lifecycle import FailureStage
from daglite.plugins._lifecycle import TaskEvent
from daglite.plugins._lifecycle import TaskPhase
from daglite.tasks._base import Task
from daglite.tasks.metadata import TaskMetadata

# region Public


class UnsupportedStreamSend(Exception):
    """Signals that the caller sent a non-`None` value to a suspended stream."""


@contextmanager
def task_execution(task: Task[..., Any], /, *args: Any, **kwargs: Any) -> Generator[TaskExecution]:
    """
    Prepares one invocation and reports failures, cancellation and early stream closure.

    The task wrapper enters the invocation's `TaskContext` separately.
    A stream wrapper keeps the invocation open across yields. It restores the
    consumer's context before yielding each item and re-enters the task context
    when the consumer resumes or closes the stream.

    The wrapper handles cache hits and successful completion. This context manager
    reports failures during cache setup and execution. It publishes `cancelled` on
    cancellation and `closed` on early generator exit or an unsupported send.

    Args:
        task: The task being executed.
        *args: Positional arguments passed to the task.
        **kwargs: Keyword arguments passed to the task.

    Yields:
        A `TaskExecution` with its metadata, hooks, publisher and cache store resolved.

    Raises:
        TypeError: The caller sent a non-`None` value to a suspended stream.
        TaskError: The task body failed after all allowed attempts. The original
            exception is available as `__cause__`.
    """
    inputs = task.bind_args(args, kwargs)
    parent = TaskContext.get()
    submission = SubmitContext.get()
    backend = BackendContext.get()
    session = SessionContext.get()

    map_index = submission.map_index if submission is not None else None
    # TODO: Add iter_index handling

    metadata = TaskMetadata(
        id=uuid4(),
        name=task.resolve_name(inputs, map_index=map_index),
        backend=_resolve_execution_backend(submission, backend),
        description=task.description,
        inputs=inputs,
        parent_id=parent.metadata.id if parent is not None else None,
        map_index=map_index,
        is_async=task.is_async,
        is_generator=task.is_generator,
    )
    context = TaskContext(metadata=metadata, timestamp=time.perf_counter())
    hook = _resolve_plugin_manager(backend, session).hook
    publisher = _resolve_task_publisher(backend, session)

    run = TaskExecution(task=task, context=context, hook=hook, publisher=publisher)
    try:
        # Store construction can fail before the task starts. Report those failures
        # through the same lifecycle as cache reads and writes.
        context.cache_store = _resolve_cache_store(task.cache, task.cache_store, backend, session)

        yield run
    except CancelledError:
        run.publish("cancelled", duration=run.elapsed())
        raise
    except (GeneratorExit, UnsupportedStreamSend) as exc:
        run.publish("closed", duration=run.elapsed())
        if isinstance(exc, UnsupportedStreamSend):
            # Only this stream closed. An enclosing task sees an ordinary caller error.
            method = "asend" if task.is_async else "send"
            raise TypeError(f"Task streams only support {method}(None).") from None
        raise
    except Exception as exc:
        run.fail(exc)
        raise


@dataclass
class TaskExecution:
    """
    Coordinates caching, hooks and lifecycle events for one task invocation.

    The wrapper creates the execution when the invocation starts and controls
    when its task context is active. Retries and generator yields share the same
    ID, start time and context.

    Attributes:
        task: The decorated task and its cache and retry settings.
        context: Task metadata, cache store and start time for this invocation.
        hook: Pluggy relay for synchronous hooks at the execution site.
        publisher: Destination for task snapshots when the session has subscribers.
        stage: Source of a failure if an exception escapes (`cache`, `hook` or `body`).
        attempt: Zero for the initial call, then one for the first retry and so on.
        cache_key: Key computed during lookup and reused when storing a successful result.
    """

    task: Task[..., Any]
    context: TaskContext
    hook: HookRelay
    publisher: TaskPublisher | None
    stage: FailureStage = "cache"
    attempt: int = 0
    cache_key: str | None = None

    @property
    def metadata(self) -> TaskMetadata:
        """Invocation metadata shared by all attempts and task hooks."""
        return self.context.metadata

    def elapsed(self) -> float:
        """Returns the elapsed time in seconds, including retries and time between yields."""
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
        Queues a snapshot of one task transition for coordinator subscribers.

        The snapshot is created only when a publisher is available. Delivery is
        best effort. The snapshot includes the resolved task name and execution
        location. It omits the input mapping, result, cache key and error text.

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
        Runs a synchronous hook with this invocation's metadata.

        If the callback raises, the stage stays set to `hook` so `fail()` can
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
        Checks the cache once before running the task body.

        On a hit, the cache hook runs and `cache_hit` marks the end of the call.
        Otherwise, the execution publishes `started` and runs the before-task hook.

        Returns:
            The cached value, including `None`, on a hit. A miss or disabled cache
            returns `CACHE_MISS` to tell the wrapper to run the body.
        """
        store = self.context.cache_store
        if store is not None:
            self.cache_key = self.task.compute_cache_key(self.metadata.inputs)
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
        Decides whether to run the task body again after it raises.

        The execution reports a failed retry before checking the retry limit.
        Cache and hook errors bypass this decision.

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
        Finishes a successful call or a normally exhausted generator.

        When caching is enabled, the cache write precedes the completion hook.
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
        Reports a terminal failure and preserves its original cause.

        For a body failure, the error hook runs in the task context. If the hook
        also fails, the `TaskError` includes a note about that failure. For cache
        or hook failures, this method publishes `failed` and returns so the caller
        can re-raise the original exception.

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


# region Internal


def _resolve_execution_backend(
    submission: SubmitContext | None, backend: BackendContext | None
) -> str:
    """
    Returns the backend running this task, defaulting to `"inline"`.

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
    """Returns the task plugin manager for the worker or session, or an empty manager."""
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
    Returns the task event publisher for the active backend or session.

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
    Returns the task's cache store, or `None` if caching is disabled or no store is set.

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
