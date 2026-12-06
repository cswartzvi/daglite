"""Backend implementations for local execution (inline, threading, multiprocessing)."""

import contextvars
import os
import sys
from collections.abc import Callable
from concurrent.futures import Future
from concurrent.futures import ProcessPoolExecutor
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from dataclasses import dataclass
from typing import Any

from typing_extensions import override

from daglite._context import BackendContext
from daglite._context import SubmitContext
from daglite.backends.base import Backend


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
            with SubmitContext(map_index=context.map_index):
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
            with SubmitContext(map_index=context.map_index):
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

        assert self._session is not None

        with ExitStack() as cleanup:
            event_queue = self._mp_context.Queue()
            cleanup.callback(event_queue.close)
            dataset_queue = self._mp_context.Queue()
            cleanup.callback(dataset_queue.close)

            event_processor = self._session.event_processor
            if event_processor is not None:  # pragma: no branch
                source_id = event_processor.add_source(event_queue)
                cleanup.callback(event_processor.remove_source, source_id)

            dataset_processor = self._session.dataset_processor
            if dataset_processor is not None:  # pragma: no branch
                source_id = dataset_processor.add_source(dataset_queue)
                cleanup.callback(dataset_processor.remove_source, source_id)

            payload = _ProcessPayload(
                context_data=context.to_dict(),
                event_queue=event_queue,
                dataset_queue=dataset_queue,
            )

            self._executor = ProcessPoolExecutor(
                max_workers=self._settings.max_parallel_processes,
                mp_context=self._mp_context,
                initializer=_process_initializer,
                initargs=(payload,),
            )
            self._queue_cleanup = cleanup.pop_all()

    def _start_bare(self) -> None:  # pragma: no cover - bare process backend
        """Set up the process pool without session infrastructure."""
        self._executor = ProcessPoolExecutor(
            max_workers=self._settings.max_parallel_processes,
            mp_context=self._mp_context,
        )

    @override
    def _stop(self) -> None:
        with self._queue_cleanup, ExitStack() as drain:
            if self._session is not None:  # pragma: no branch
                if self._session.dataset_processor is not None:  # pragma: no branch
                    drain.callback(self._session.dataset_processor.flush)
                if self._session.event_processor is not None:  # pragma: no branch
                    drain.callback(self._session.event_processor.flush)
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
    event_queue: Any
    dataset_queue: Any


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
    with SubmitContext(map_index=submit_ctx.map_index):
        return func(*args, **kwargs)


def _process_initializer(payload: _ProcessPayload) -> None:  # pragma: no cover
    """
    Initializes the ``ProcessPoolExecutor`` workers.

    Rehydrates a ``BackendContext`` from the serialized dict and pushes it into the worker's
    context variable so that tasks have access to session infrastructure (events, plugins,
    cache, datasets).
    """
    from daglite.datasets.reporters import ProcessDatasetReporter
    from daglite.plugins.reporters import ProcessEventReporter

    event_reporter = ProcessEventReporter(payload.event_queue)
    dataset_reporter = ProcessDatasetReporter(payload.dataset_queue)

    ctx = BackendContext.from_dict(
        payload.context_data,
        event_reporter=event_reporter,
        dataset_reporter=dataset_reporter,
    )
    ctx.__enter__()
