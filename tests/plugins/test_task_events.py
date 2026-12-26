"""Execution events observed through real calls and the session's dispatcher."""

from __future__ import annotations

import asyncio
import inspect
import os
import pickle
from collections.abc import AsyncGenerator
from collections.abc import Generator
from dataclasses import FrozenInstanceError
from dataclasses import dataclass
from pathlib import Path
from threading import get_ident
from uuid import UUID

import pytest

from daglite import async_session
from daglite import gather_tasks
from daglite import map_tasks
from daglite import session
from daglite import task
from daglite._context import BackendContext
from daglite._context import TaskContext
from daglite.cache.store import CacheStore
from daglite.exceptions import TaskError
from daglite.plugins import TaskEvent
from daglite.plugins import event
from daglite.plugins import hook
from daglite.settings import DagliteSettings
from daglite.tasks import TaskMetadata
from tests.examples.tasks import async_broken_stream
from tests.examples.tasks import async_count_up
from tests.examples.tasks import async_double
from tests.examples.tasks import broken_stream
from tests.examples.tasks import count_up
from tests.examples.tasks import double


class _Observer:
    def __init__(self) -> None:
        self.events: list[TaskEvent] = []
        self.consumers: set[tuple[int, int]] = set()

    @event.task
    def record(self, event: TaskEvent) -> None:
        self.events.append(event)
        self.consumers.add((os.getpid(), get_ident()))

    @property
    def phases(self) -> list[str]:
        return [e.phase for e in self.events]


@task
def _origin(item: int) -> tuple[UUID, int, int]:
    context = TaskContext.get()
    assert context is not None
    return context.metadata.id, os.getpid(), get_ident()


@pytest.mark.parametrize("backend", ["inline", "thread", "process"])
def test_mapped_events_identify_the_worker_and_reach_one_coordinator_thread(backend: str) -> None:
    observer = _Observer()
    settings = DagliteSettings(max_parallel_processes=1, max_backend_threads=2)
    default = "thread" if backend == "inline" else "inline"
    with session(backend=default, settings=settings, plugins=observer) as ctx:
        origins = map_tasks(_origin, [0, 1], backend=backend)

    assert len(observer.events) == 4
    (consumer,) = observer.consumers
    assert consumer[0] == os.getpid() and consumer[1] != get_ident()
    assert origins[0][0] != origins[1][0]
    for index, (task_id, pid, tid) in enumerate(origins):
        if backend == "process":
            assert pid != os.getpid()
        elif backend == "thread":
            assert pid == os.getpid() and tid != get_ident()
        else:
            assert (pid, tid) == (os.getpid(), get_ident())
        assert (pid, tid) != consumer
        records = [e for e in observer.events if e.task_id == task_id]
        assert [e.phase for e in records] == ["started", "completed"]
        for record in records:
            assert record.session_id == ctx.session_id
            assert record.map_index == index
            assert (record.backend, record.process_id, record.thread_id) == (backend, pid, tid)
        duration = records[-1].duration
        assert duration is not None and duration >= 0


def test_backend_can_inherit_session_hooks_without_inheriting_its_publisher() -> None:
    calls: list[str] = []

    class Observer(_Observer):
        @hook.before_task
        def before(self, metadata: TaskMetadata) -> None:
            calls.append(metadata.name)

    observer = Observer()
    with session(plugins=observer), BackendContext():
        double(2)

    assert calls == ["double"]
    assert observer.events == []


def test_nested_gather_keeps_thread_backend_and_assigns_child_indices() -> None:
    hooks: dict[UUID, tuple[str, int | None, int]] = {}

    class Observer(_Observer):
        @hook.before_task
        def before(self, metadata: TaskMetadata) -> None:
            hooks[metadata.id] = (metadata.backend, metadata.map_index, get_ident())

    @task
    async def parent(value: int) -> list[int]:
        return await gather_tasks(async_double, [value, value + 1])

    observer = Observer()
    with session(backend="inline", plugins=observer):
        map_tasks(parent, [10], backend="thread")

    start = observer.events[0]
    assert start.thread_id != get_ident()
    children = [e for e in observer.events if e.parent_id == start.task_id]
    assert len(children) == 4
    assert {e.map_index for e in children} == {0, 1}
    for child in children:
        assert (child.backend, child.thread_id) == ("thread", start.thread_id)
        assert hooks[child.task_id] == ("thread", child.map_index, start.thread_id)


def test_failing_observer_cannot_repeat_nested_work() -> None:
    observer = _Observer()
    calls = 0
    failures = []

    class Broken:
        @event.task
        def fail(self, event: TaskEvent) -> None:
            failures.append(event.phase)
            raise ValueError("unavailable")

    @task(retries=2)
    def outer() -> int:
        nonlocal calls
        calls += 1
        return double(2)

    with session(backend="thread", plugins=[Broken(), observer]):
        assert outer() == 4
    assert calls == 1
    assert failures == observer.phases == ["started", "started", "completed", "completed"]
    parent, child, done, end = observer.events
    assert (parent.name, child.name) == ("outer", "double")
    assert parent.task_id == end.task_id == child.parent_id == done.parent_id
    assert child.task_id == done.task_id != parent.task_id
    assert all(e.backend == "inline" for e in observer.events)


@pytest.mark.parametrize("succeeds", [True, False])
@pytest.mark.parametrize("is_async", [True, False])
def test_retries_share_an_identity_and_finish_before_the_terminal_event(
    succeeds: bool, is_async: bool
) -> None:
    observer = _Observer()
    attempts = 0

    def compute() -> int:
        nonlocal attempts
        attempts += 1
        if succeeds and attempts == 2:
            return 42
        raise LookupError("sensitive details")

    @task(retries=1)
    async def async_compute() -> int:
        return compute()

    def run() -> int:
        return asyncio.run(async_compute()) if is_async else task(retries=1)(compute)()

    with session(plugins=observer):
        if succeeds:
            assert run() == 42
        else:
            with pytest.raises(TaskError):
                run()

    assert attempts == 2
    assert observer.phases == [
        "started",
        "retrying",
        "retry_finished",
        "completed" if succeeds else "failed",
    ]
    assert len({e.task_id for e in observer.events}) == 1
    _, retry, finished, terminal = observer.events
    assert retry.attempt == finished.attempt == 1
    assert finished.succeeded is succeeds
    if not succeeds:
        assert (terminal.failure_stage, terminal.error_type) == ("body", "LookupError")
    assert b"sensitive details" not in pickle.dumps(observer.events)


def test_cache_hit_has_a_fresh_identity_and_only_safe_immutable_data(tmp_path: Path) -> None:
    observer = _Observer()

    @task(cache=True, cache_hash=lambda func, bound_args: "deadbeef")
    def compute(token: str) -> str:
        return "private result"

    with session(cache_store=str(tmp_path), plugins=observer):
        assert compute("private input") == compute("private input") == "private result"
    assert observer.phases == ["started", "completed", "cache_hit"]
    start, end, hit = observer.events
    assert start.task_id == end.task_id != hit.task_id
    payload = pickle.dumps(observer.events)
    assert pickle.loads(payload) == observer.events
    assert b"private" not in payload and b"deadbeef" not in payload
    with pytest.raises(FrozenInstanceError):
        setattr(hit, "phase", "completed")


@pytest.mark.parametrize("operation", ["get", "put"])
def test_cache_failure_does_not_retry_or_report_success(
    operation: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    observer = _Observer()
    store = CacheStore(str(tmp_path))
    calls = 0

    def fail(*args, **kwargs):
        raise OSError("store unavailable")

    monkeypatch.setattr(store, operation, fail)

    @task(cache=True, retries=2)
    async def compute() -> int:
        nonlocal calls
        calls += 1
        return 42

    with session(cache_store=store, plugins=observer), pytest.raises(OSError):
        asyncio.run(compute())
    assert calls == (0 if operation == "get" else 1)
    assert observer.phases == (["failed"] if operation == "get" else ["started", "failed"])
    failure = observer.events[-1]
    assert (failure.failure_stage, failure.error_type) == ("cache", "OSError")


def test_hook_failure_prevents_completion_and_preserves_a_prior_body_error() -> None:
    observer = _Observer()

    class Broken:
        @hook.after_task
        def complete(self):
            raise ValueError("completion failed")

        @hook.on_task_yield
        def check(self, index):
            if index == 1:
                raise LookupError("second item rejected")

        @hook.on_task_error
        def report(self):
            raise ValueError("reporting failed")

    with session(plugins=[Broken(), observer]):
        with pytest.raises(ValueError, match="completion failed"):
            double(1)
        with pytest.raises(LookupError, match="second item rejected"):
            list(count_up(2))
        with pytest.raises(TaskError) as caught:
            list(broken_stream(2))
    assert isinstance(caught.value.__cause__, RuntimeError)
    assert observer.phases == ["started", "failed"] * 3
    assert [(e.failure_stage, e.error_type) for e in observer.events if e.phase == "failed"] == [
        ("hook", "ValueError"),
        ("hook", "LookupError"),
        ("body", "RuntimeError"),
    ]


def test_failing_error_hook_leaves_the_original_exception_untouched() -> None:
    @dataclass(frozen=True)
    class Unavailable(Exception):
        pass

    class Broken:
        @hook.on_task_error
        def report(self) -> None:
            raise RuntimeError("reporting failed")

    observer = _Observer()
    failure = Unavailable()

    @task
    def compute() -> None:
        raise failure

    with session(plugins=[Broken(), observer]), pytest.raises(TaskError) as caught:
        compute()
    assert caught.value.__cause__ is failure
    assert "RuntimeError" in caught.value.__notes__[0]
    assert observer.phases == ["started", "failed"]
    assert observer.events[-1].error_type == "Unavailable"


@pytest.mark.parametrize("is_async", [True, False])
def test_generators_only_publish_start_and_outcome_after_first_pull(is_async: bool) -> None:
    observer = _Observer()

    async def consume() -> None:
        unused, early = async_count_up(2), async_count_up(2)
        assert inspect.isasyncgen(unused) and inspect.isasyncgen(early)
        await unused.aclose()
        assert await anext(early) == 0
        assert TaskContext.get() is None
        await early.aclose()
        assert [item async for item in async_count_up(3)] == [0, 1, 2]
        with pytest.raises(TaskError):
            [item async for item in async_broken_stream(2)]

    with session(plugins=observer):
        if is_async:
            asyncio.run(consume())
        else:
            unused, early = count_up(2), count_up(2)
            assert inspect.isgenerator(unused) and inspect.isgenerator(early)
            unused.close()
            assert next(early) == 0
            assert TaskContext.get() is None
            early.close()
            assert list(count_up(3)) == [0, 1, 2]
            with pytest.raises(TaskError):
                list(broken_stream(2))

    assert observer.phases == ["started", "closed", "started", "completed", "started", "failed"]
    assert observer.events[-1].failure_stage == "body"


@pytest.mark.parametrize("is_async", [False, True], ids=["sync", "async"])
def test_invalid_send_closes_stream_without_failing_task(is_async: bool) -> None:
    cleanup: list[TaskContext | None] = []
    errors: list[Exception] = []

    class Observer(_Observer):
        @hook.on_task_error
        def failed(self, error: Exception) -> None:
            errors.append(error)

    @task
    def values() -> Generator[int, object, None]:
        try:
            yield 1
            yield 2
            pytest.fail("Invalid send resumed the producer")
        finally:
            cleanup.append(TaskContext.get())

    @task
    async def async_values() -> AsyncGenerator[int, object]:
        try:
            yield 1
            yield 2
            pytest.fail("Invalid asend resumed the producer")
        finally:
            cleanup.append(TaskContext.get())

    async def consume() -> None:
        stream = async_values()
        assert await anext(stream) == 1
        assert await stream.asend(None) == 2
        with pytest.raises(TypeError, match="asend.*None"):
            await stream.asend(0)
        assert TaskContext.get() is None
        with pytest.raises(StopAsyncIteration):
            await anext(stream)

    observer = Observer()
    with session(plugins=observer):
        if is_async:
            asyncio.run(consume())
        else:
            stream = values()
            assert next(stream) == 1
            assert stream.send(None) == 2
            with pytest.raises(TypeError, match="send.*None"):
                stream.send(0)
            assert TaskContext.get() is None
            with pytest.raises(StopIteration):
                next(stream)

    assert errors == []
    assert observer.phases == ["started", "closed"]
    assert len(cleanup) == 1 and cleanup[0] is not None
    assert cleanup[0].metadata.id == observer.events[0].task_id


def test_uncaught_invalid_send_fails_only_the_parent() -> None:
    @task
    def parent() -> None:
        stream = count_up(2)
        assert inspect.isgenerator(stream)
        next(stream)
        stream.send("unexpected")

    observer = _Observer()
    with session(plugins=observer), pytest.raises(TaskError) as caught:
        parent()

    assert isinstance(caught.value.__cause__, TypeError)
    assert observer.phases == ["started", "started", "closed", "failed"]
    assert observer.events[-1].task_id == observer.events[0].task_id
    assert observer.events[-1].failure_stage == "body"


def test_cancelling_a_running_coroutine_reports_cancellation_without_retry() -> None:
    observer = _Observer()

    async def cancel() -> None:
        started = asyncio.Event()

        @task(retries=2)
        async def wait() -> None:
            started.set()
            await asyncio.Event().wait()

        pending = asyncio.create_task(wait())
        await asyncio.wait_for(started.wait(), timeout=5)
        pending.cancel()
        with pytest.raises(asyncio.CancelledError):
            await pending

    with session(plugins=observer):
        asyncio.run(cancel())
    assert observer.phases == ["started", "cancelled"]


def test_gather_drains_failure_and_sibling_cancellation_before_final_reporting() -> None:
    final: list[tuple[int | None, str]] = []

    class Summary(_Observer):
        @hook.after_session_end
        def finish(self) -> None:
            final.extend((e.map_index, e.phase) for e in self.events if e.phase != "started")

    async def run() -> None:
        started = asyncio.Event()

        @task
        async def work(index: int) -> None:
            if index == 0:
                await started.wait()
                raise ValueError("failed")
            started.set()
            await asyncio.Event().wait()

        with pytest.raises(TaskError, match="failed"):
            async with async_session(plugins=Summary()):
                await gather_tasks(work, [0, 1])

    asyncio.run(run())
    assert final == [(0, "failed"), (1, "cancelled")]
