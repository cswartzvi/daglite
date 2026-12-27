"""
Type assertions for the daglite eager execution API.

These tests do not run any actual computations; they only verify that type
checkers infer correct types for task bindings, workflow decorators, and
composition primitives.
"""

# pyright: reportUnusedCoroutine=false
# mypy: disable-error-code="unused-coroutine"

from collections.abc import AsyncIterator
from collections.abc import Awaitable
from collections.abc import Iterator
from uuid import UUID

from typing_extensions import assert_type

from daglite import Task
from daglite import task
from daglite.catalog import Catalog
from daglite.catalog import catalog_field
from daglite.composers import gather_tasks
from daglite.composers import map_tasks
from daglite.plugins import CatalogEvent
from daglite.plugins import TaskEvent
from daglite.plugins import event
from daglite.plugins import hook

from ..examples.tasks import add
from ..examples.tasks import async_add
from ..examples.tasks import async_count_up
from ..examples.tasks import async_double
from ..examples.tasks import async_maybe_none
from ..examples.tasks import async_named_add
from ..examples.tasks import async_to_string
from ..examples.tasks import count_up
from ..examples.tasks import double
from ..examples.tasks import maybe_none
from ..examples.tasks import named_add
from ..examples.tasks import to_string
from ..examples.workflows import async_workflow
from ..examples.workflows import named_async_workflow
from ..examples.workflows import named_sync_workflow
from ..examples.workflows import sync_workflow

# region Task assertions


def test_catalog_task_input() -> None:
    """Resolve the catalog and workflow APIs together across the two source roots."""

    class Inputs(Catalog):
        value: int = catalog_field(reader=lambda ctx: ctx["value"])

    inputs = Inputs.load({"value": 21})
    assert_type(inputs, Inputs)
    assert_type(double(inputs.value), int)


def test_task_callable_interface() -> None:
    """Both decorator forms preserve the call signature and expose task metadata."""

    @task
    def answer() -> int:
        return 42

    @task(name="format_{value}")
    def render(value: int, *, prefix: str = "") -> str:
        return f"{prefix}{value}"

    assert_type(answer, Task[[], int])
    assert_type(answer(), int)
    assert_type(render.name, str)
    assert_type(render(value=42), str)
    assert_type(render.__wrapped__(42, prefix="answer="), str)
    assert_type(render.func(42), str)


async def test_async_task_interface() -> None:
    """A coroutine task satisfies an interface that accepts any awaitable result."""

    @task(name="answer")
    async def answer() -> int:
        return 42

    async def run(operation: Task[[], Awaitable[int]]) -> int:
        return await operation()

    assert_type(await run(answer), int)
    assert_type(await answer.__wrapped__(), int)


def test_configured_stream_types() -> None:
    """Configured stream tasks retain their iterator types."""

    @task()
    def numbers() -> Iterator[int]:
        yield 1

    @task(name="async_numbers")
    async def async_numbers() -> AsyncIterator[int]:
        yield 1

    assert_type(numbers, Task[[], Iterator[int]])
    assert_type(async_numbers, Task[[], AsyncIterator[int]])
    assert_type(numbers(), Iterator[int])
    assert_type(async_numbers(), AsyncIterator[int])


def test_sync_task_return_types() -> None:
    """Verify that `@task` produces the correct return types."""
    # unary tasks
    assert_type(double(x=5), int)
    assert_type(to_string(x=5), str)
    assert_type(maybe_none(x=5), int | None)

    # binary tasks
    assert_type(add(x=1, y=2), int)
    assert_type(named_add(x=1, y=2), int)


async def test_async_task_awaited_return_types() -> None:
    """Verify that awaiting `@task` produces the correct return types."""
    # unary tasks
    assert_type(await async_double(x=5), int)
    assert_type(await async_to_string(x=5), str)
    assert_type(await async_maybe_none(x=5), int | None)

    # binary tasks
    assert_type(await async_add(x=1, y=2), int)
    assert_type(await async_named_add(x=1, y=2), int)


def test_map_tasks_return_types() -> None:
    """Verify that `map_tasks` produces the correct return types."""

    # unary tasks
    assert_type(map_tasks(double, [1, 2, 3]), list[int])
    assert_type(map_tasks(to_string, [1, 2, 3]), list[str])
    assert_type(map_tasks(maybe_none, [1, 2, 3]), list[int | None])

    # binary tasks
    assert_type(map_tasks(add, [1, 2, 3], [10, 20, 30]), list[int])
    assert_type(map_tasks(named_add, [1, 2], [10, 20]), list[int])


async def test_async_map_tasks_return_types() -> None:
    """Verify that `async_map_tasks` produces the correct return types."""

    # unary tasks
    assert_type(await gather_tasks(async_double, [1, 2, 3]), list[int])
    assert_type(await gather_tasks(async_to_string, [1, 2, 3]), list[str])
    assert_type(await gather_tasks(async_maybe_none, [1, 2, 3]), list[int | None])

    # binary tasks
    assert_type(await gather_tasks(async_add, [1, 2, 3], [10, 20, 30]), list[int])
    assert_type(await gather_tasks(async_named_add, [1, 2], [10, 20]), list[int])


# region Streaming task assertions


def test_sync_stream_return_types() -> None:
    """Verify that `@task` on a sync generator produces an Iterator return type."""
    assert_type(count_up(n=5), Iterator[int])


def test_async_stream_return_types() -> None:
    """Verify that `@task` on an async generator produces an AsyncIterator return type."""
    assert_type(async_count_up(n=5), AsyncIterator[int])


# region Workflow assertions


def test_sync_workflow_return_types() -> None:
    """Verify that `@workflow` produces the correct return types for sync workflows."""
    assert_type(sync_workflow(x=1, y=2), int)
    assert_type(named_sync_workflow(x=1, y=2), int)


async def test_async_workflow_return_types() -> None:
    """Verify that `@workflow` produces the correct return types for async workflows."""
    assert_type(await async_workflow(x=1, y=2), int)
    assert_type(await named_async_workflow(x=1, y=2), int)


# region Plugin assertions


class RunObserver:
    @hook.after_session_end
    def finish(self, duration: float) -> None:
        assert_type(duration, float)

    @event.task
    def observe_task(self, event: TaskEvent) -> None:
        assert_type(event.task_id, UUID)
        assert_type(event.map_index, int | None)

    @event.catalog
    def observe_io(self, event: CatalogEvent) -> None:
        assert_type(event.operation_id, UUID)
        assert_type(event.task_id, UUID | None)


def check_plugin_methods(plugin: RunObserver, task: TaskEvent, catalog: CatalogEvent) -> None:
    assert_type(plugin.finish(0.5), None)
    assert_type(plugin.observe_task(task), None)
    assert_type(plugin.observe_io(catalog), None)
