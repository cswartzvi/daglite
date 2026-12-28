"""Backend implementations for local execution (inline, threading, multiprocessing)."""

from __future__ import annotations

import contextvars
import os
import sys
from collections.abc import Callable
from concurrent.futures import Future
from concurrent.futures import ProcessPoolExecutor
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any
from uuid import UUID

from typing_extensions import override

from daglite._context import BackendContext
from daglite._context import SubmitContext
from daglite._transport import WorkerSender
from daglite.backends.base import Backend
from daglite.plugins._worker import WorkerPluginError

if TYPE_CHECKING:
    from daglite.logging._handlers import WorkerLogLevels

_process_plugin_error: contextvars.ContextVar[str | None] = contextvars.ContextVar(
    "_process_plugin_error", default=None
)


class InlineBackend(Backend):
    """
    Executes tasks sequentially in the calling thread.

    No concurrency — each task call runs inline. This is the default when no
    session is active and the simplest backend for debugging.
    """

    name = "inline"

    @override
    def _submit(
        self,
        func: Callable[..., Any],
        args: tuple[Any, ...],
        kwargs: dict[str, Any],
        *,
        context: SubmitContext,
    ) -> Future[Any]:
        fut: Future[Any] = Future()
        try:
            with SubmitContext(map_index=context.map_index, backend=self.name):
                fut.set_result(func(*args, **kwargs))
        except BaseException as exc:
            fut.set_exception(exc)
        return fut


class ThreadBackend(Backend):
    """Executes tasks across a thread pool."""

    name = "thread"

    _executor: ThreadPoolExecutor

    @override
    def _start(self, *, context: BackendContext) -> None:
        self._executor = ThreadPoolExecutor(
            max_workers=self._settings.max_backend_threads,
        )

    @override
    def _stop(self) -> None:
        self._executor.shutdown(wait=True)

    @override
    def _submit(
        self,
        func: Callable[..., Any],
        args: tuple[Any, ...],
        kwargs: dict[str, Any],
        *,
        context: SubmitContext,
    ) -> Future[Any]:
        def _run() -> Any:
            with SubmitContext(map_index=context.map_index, backend=self.name):
                return func(*args, **kwargs)

        # copy_context() preserves active session/task contextvars for the worker call.
        return self._executor.submit(contextvars.copy_context().run, _run)


class ProcessBackend(Backend):
    """Executes tasks across a process pool."""

    name = "process"

    _executor: ProcessPoolExecutor
    _mp_context: Any
    _queue_cleanup: ExitStack

    @staticmethod
    def _determine_mp_context() -> Any:
        """Determine the appropriate multiprocessing context for this platform."""
        from multiprocessing import get_context

        if os.name == "nt" or sys.platform == "darwin":  # pragma: no cover
            return get_context("spawn")

        if (
            sys.version_info >= (3, 13)
            and sys.version_info < (3, 14)
            and not getattr(sys, "_is_gil_enabled", lambda: True)()
        ):  # pragma: no cover
            return get_context("spawn")

        if sys.version_info >= (3, 14):  # pragma: no cover
            return get_context("forkserver")

        return get_context("fork")  # pragma: no cover

    @override
    def _start(self, *, context: BackendContext) -> None:
        self._mp_context = self._determine_mp_context()
        self._queue_cleanup = ExitStack()

        if self._session is not None:
            self._start_with_session(context)
        else:
            self._start_bare()  # pragma: no cover - bare process backend

    def _start_with_session(self, context: BackendContext) -> None:
        """Set up the process pool with full session infrastructure (events, plugins, cache)."""
        from ctypes import c_bool

        from daglite.logging._receiver import snapshot_worker_log_levels

        assert self._session is not None
        context_data = context.to_dict()
        plugins = (plugin for _, plugin in self._session.plugin_manager.list_name_plugin())
        log_levels = snapshot_worker_log_levels(plugins)

        with ExitStack() as cleanup:
            # Stop the pool, drain the shared queue, then release the queue server.
            manager = cleanup.enter_context(self._mp_context.Manager())
            queue = manager.Queue()
            # Only the coordinator writes this flag. A worker killed mid-check
            # cannot leave a lock held, as it could with multiprocessing.Event.
            failed = self._mp_context.RawValue(c_bool)
            publisher = self._session._task_publisher
            payload = _ProcessPayload(
                context_data=context_data,
                sender=WorkerSender(queue, failed),
                task_session_id=publisher.session_id if publisher is not None else None,
                log_levels=log_levels,
            )

            executor = ProcessPoolExecutor(
                max_workers=self._settings.max_parallel_processes,
                mp_context=self._mp_context,
                initializer=_process_initializer,
                initargs=(payload,),
            )
            # Workers start on first submission. A failed constructor must never
            # wait on a consumer callback while the backend manager lock is held.
            transport = self._session._transport
            try:
                source_id = transport.add_source(queue, failed)
            except BaseException:
                executor.shutdown(wait=True)
                raise
            if source_id is not None:
                cleanup.callback(transport.remove_source, source_id)
            self._executor = executor
            self._queue_cleanup = cleanup.pop_all()

    def _start_bare(self) -> None:  # pragma: no cover - bare process backend
        """Set up the process pool without session infrastructure."""
        self._executor = ProcessPoolExecutor(
            max_workers=self._settings.max_parallel_processes,
            mp_context=self._mp_context,
        )

    @override
    def _stop(self) -> None:
        if self._session is not None:
            self._session._transport.check_can_wait()
        with self._queue_cleanup:
            self._executor.shutdown(wait=True)

    @override
    def _submit(
        self,
        func: Callable[..., Any],
        args: tuple[Any, ...],
        kwargs: dict[str, Any],
        *,
        context: SubmitContext,
    ) -> Future[Any]:
        submit_ctx = _ProcessSubmitContext(map_index=context.map_index)
        return self._executor.submit(_process_submit, func, args, kwargs, submit_ctx)


@dataclass
class _ProcessPayload:
    """Serializable bundle sent to ``ProcessPoolExecutor`` workers via the initializer."""

    context_data: dict[str, Any]
    sender: WorkerSender
    task_session_id: UUID | None
    log_levels: WorkerLogLevels


@dataclass(frozen=True)
class _ProcessSubmitContext:
    """Per-submission context overrides for process worker calls."""

    map_index: int | None


def _process_submit(
    func: Callable[..., Any],
    args: tuple[Any, ...],
    kwargs: dict[str, Any],
    submit_ctx: _ProcessSubmitContext,
) -> Any:
    """Run one submitted callable with per-call backend context overrides."""
    error = _process_plugin_error.get()
    if error is not None:
        raise WorkerPluginError(error)
    with SubmitContext(map_index=submit_ctx.map_index):
        return func(*args, **kwargs)


def _process_initializer(payload: _ProcessPayload) -> None:  # pragma: no cover
    """
    Initializes the ``ProcessPoolExecutor`` workers.

    Rehydrates a ``BackendContext`` from the serialized dict and pushes it into the worker's
    context variable so that tasks have access to session infrastructure (events, plugins,
    cache).
    """
    from daglite.logging._handlers import install_worker_log_forwarding
    from daglite.plugins._events import TaskPublisher

    install_worker_log_forwarding(payload.sender.send, payload.log_levels)
    publisher = (
        TaskPublisher(payload.task_session_id, payload.sender.send)
        if payload.task_session_id is not None
        else None
    )

    try:
        ctx = BackendContext.from_dict(payload.context_data, _task_publisher=publisher)
    except WorkerPluginError as exc:
        # ProcessPoolExecutor masks initializer exceptions as BrokenProcessPool.
        # Report the named error through the task future before invoking the callable.
        _process_plugin_error.set(str(exc))
        return
    ctx.__enter__()
