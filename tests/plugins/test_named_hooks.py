"""Named synchronous hooks on real sessions and tasks."""

from __future__ import annotations

import asyncio
from pathlib import Path

import pytest
from pluggy import PluginValidationError

from daglite import session
from daglite import task
from daglite.exceptions import TaskError
from daglite.plugins import event
from daglite.plugins import hook
from daglite.plugins.hooks.markers import hook_impl
from daglite.plugins.manager import serialize_plugin_manager
from tests.examples.tasks import async_count_up
from tests.examples.tasks import count_up


@pytest.mark.parametrize("legacy", [hook_impl, hook_impl(), hook_impl(tryfirst=True)])
@pytest.mark.parametrize("legacy_outermost", [True, False])
def test_legacy_marker_cannot_overwrite_a_named_hook(legacy, legacy_outermost: bool) -> None:
    outer, inner = (legacy, hook.before_task) if legacy_outermost else (hook.before_task, legacy)
    with pytest.raises(TypeError, match="one Daglite decorator.*check"):

        class Policy:
            @outer
            @inner
            def check(self, metadata):
                pass


@pytest.mark.parametrize("outer, inner", [(hook_impl, event.task), (event.task, hook_impl)])
def test_legacy_marker_cannot_share_an_event_subscriber(outer, inner) -> None:
    with pytest.raises(TypeError, match="one Daglite decorator.*observe"):

        class Observer:
            @outer
            @inner
            def observe(self, event):
                pass


def test_configured_legacy_marker_retains_specname_and_order() -> None:
    calls = []

    class Policy:
        @hook_impl(specname="before_node_execute", tryfirst=True)
        def check(self, metadata):
            calls.append(("check", metadata.name))

        @hook.before_task
        def record(self, metadata):
            calls.append(("record", metadata.name))

    @task
    def compute() -> int:
        return 42

    with session(plugins=Policy()):
        assert compute() == 42
    assert calls == [("check", "compute"), ("record", "compute")]


def test_named_hooks_accept_argument_subsets_and_coexist_with_hook_impl(tmp_path: Path) -> None:
    calls = []
    legacy_results = []

    class Audit:
        @hook.before_session_start
        def open_run(self, session_id):
            calls.append(session_id)

        @hook.before_task
        def track_name(self, metadata):
            calls.append(metadata.name)

        @hook.after_task
        def record_output(self, result):
            calls.append(("result", result))

        @hook.on_cache_hit
        def reuse(self, value):
            calls.append(("cached", value))

        @hook.after_session_end
        def finish(self):
            calls.append("closed")

    class Legacy:
        @hook_impl
        def after_node_execute(self, result):
            legacy_results.append(result)

    @task(cache=True)
    def square(x: int) -> int:
        return x * x

    with session(plugins=[Audit(), Legacy()], cache_store=str(tmp_path)) as ctx:
        assert square(3) == square(3) == 9
        assert calls == [ctx.session_id, "square", ("result", 9), ("cached", 9)]
    assert calls[-1] == "closed"
    assert legacy_results == [9]


def test_retry_hooks_receive_each_attempt_and_only_the_terminal_error() -> None:
    calls = []
    errors = [ValueError("initial"), ValueError("retry")]

    class Audit:
        @hook.before_retry
        def retrying(self, attempt, error):
            calls.append((attempt, error))

        @hook.after_retry
        def retried(self, attempt, succeeded):
            calls.append((attempt, succeeded))

        @hook.on_task_error
        def failed(self, error):
            calls.append(error)

    failures = iter(errors)

    @task(retries=1)
    def fail() -> None:
        raise next(failures)

    with session(plugins=Audit()), pytest.raises(TaskError) as caught:
        fail()
    assert calls == [(1, errors[0]), (1, False), errors[1]]
    assert caught.value.__cause__ is errors[1]


def test_sync_hook_runs_before_each_sync_and_async_yield() -> None:
    indices = []

    class Audit:
        @hook.on_task_yield
        def count(self, index):
            indices.append(index)

    async def collect() -> None:
        async for value in async_count_up(2):
            assert indices[-1] == value

    with session(plugins=Audit()):
        for value in count_up(2):
            assert indices[-1] == value
        asyncio.run(collect())
    assert indices == [0, 1, 0, 1]


@pytest.mark.parametrize("before", [True, False])
def test_hook_failure_propagates_outside_retries(before: bool) -> None:
    calls = 0

    class Policy:
        @hook.before_task
        def check(self):
            if before:
                raise ValueError("blocked")

        @hook.after_task
        def verify(self):
            raise ValueError("rejected")

    @task(retries=2)
    def compute() -> None:
        nonlocal calls
        calls += 1

    with (
        session(plugins=Policy()),
        pytest.raises(ValueError, match="blocked" if before else "rejected"),
    ):
        compute()
    assert calls == (0 if before else 1)


def test_hook_rejects_deferred_methods_at_decoration() -> None:
    class Invalid:
        async def coroutine(self):
            pass

        def generator(self):
            yield 1

        async def async_generator(self):
            yield 1

    for method in (Invalid.coroutine, Invalid.generator, Invalid.async_generator):
        with pytest.raises(TypeError):
            hook.before_task(method)


def test_named_task_hook_requires_a_process_component() -> None:
    class Audit:
        @hook.before_task
        def inspect_input(self, metadata):
            pass

    with session(plugins={"audit": Audit()}) as ctx:
        with pytest.raises(TypeError, match="Plugin 'audit' defines task hooks"):
            serialize_plugin_manager(ctx.plugin_manager)


def test_hook_rejects_unknown_spec_arguments() -> None:
    class Typo:
        @hook.after_task
        def collect(self, reslut):
            pass

    with pytest.raises(PluginValidationError, match="reslut"):
        with session(plugins=Typo()):
            pytest.fail("Invalid hook reached the session body")


def test_named_hook_explains_how_to_migrate_reporter_at_decoration() -> None:
    class Legacy:
        def required(self, reporter):
            pass

        def optional(self, reporter=None):
            pass

        def keyword_only(self, *, reporter):
            pass

    for method in (Legacy.required, Legacy.optional, Legacy.keyword_only):
        with pytest.raises(TypeError, match=r"reporter.*@event.task"):
            hook.before_task(method)


def test_hook_requires_the_instance_parameter() -> None:
    def no_instance(metadata):
        pass

    with pytest.raises(TypeError, match="no_instance.*self"):
        hook.before_task(no_instance)


def test_invalid_callable_without_qualname_reports_its_class() -> None:
    class Callback:
        def __call__(self, metadata):
            pass

    with pytest.raises(TypeError, match="Callback.*self"):
        hook.before_task(Callback())
