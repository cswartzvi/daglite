"""Typed event subscriptions on a session's coordinator thread."""

from __future__ import annotations

import logging
import pickle
from asyncio import CancelledError
from collections.abc import Iterator
from functools import partial
from queue import Queue
from threading import Lock
from threading import get_ident
from uuid import UUID
from uuid import uuid4

import pytest
from pluggy import PluginValidationError

from daglite import session
from daglite.plugins import CatalogEvent
from daglite.plugins import TaskEvent
from daglite.plugins import event
from daglite.plugins import hook
from daglite.plugins import register_plugins
from daglite.plugins.events import EventRegistry
from daglite.plugins.manager import deserialize_plugin_manager
from daglite.plugins.manager import reset_global_plugin_manager
from daglite.plugins.manager import serialize_plugin_manager
from tests.examples.plugins import SerializablePlugin


@pytest.fixture(autouse=True)
def _clean_globals() -> Iterator[None]:
    reset_global_plugin_manager()
    yield
    reset_global_plugin_manager()


def _task(session_id: UUID) -> TaskEvent:
    return TaskEvent(
        session_id=session_id, task_id=uuid4(), name="square", backend="thread", phase="completed"
    )


def _catalog(session_id: UUID) -> CatalogEvent:
    return CatalogEvent(
        session_id=session_id, operation_id=uuid4(), action="read", phase="completed", field="x"
    )


@pytest.mark.parametrize("broken_logging", [False, True])
@pytest.mark.parametrize("failure", [ValueError, CancelledError])
def test_named_observers_keep_registration_order_after_failure(
    broken_logging: bool, failure: type[BaseException], monkeypatch: pytest.MonkeyPatch
) -> None:
    calls = []
    diagnostics = []

    class Observer:
        def __init__(self, label: str):
            self.label = label

        @event.task
        def observe(self, event: TaskEvent) -> None:
            calls.append((self.label, event.task_id))
            if self.label == "B":
                raise failure("observer failed")

    class Diagnostics(logging.Handler):
        def emit(self, record: logging.LogRecord) -> None:
            diagnostics.append(self.format(record))
            if broken_logging:
                raise OSError("log file unavailable")

    logger = logging.getLogger("daglite.plugins")
    monkeypatch.setattr(logger, "handlers", [Diagnostics(logging.ERROR)])
    monkeypatch.setattr(logger, "propagate", False)

    first, middle, last = Observer("A"), Observer("B"), Observer("C")
    register_plugins(global_observer=first)
    with session(plugins={"audit": middle, "progress": last}) as ctx:
        assert ctx.plugin_manager.get_plugin("global_observer") is first
        assert ctx.plugin_manager.get_plugin("audit") is middle
        assert ctx.plugin_manager.get_plugin("progress") is last
        assert ctx.event_processor is not None
        records = [_task(ctx.session_id), _task(ctx.session_id)]
        for record in records:
            ctx.event_processor.dispatch(record)

    assert calls == [(label, record.task_id) for record in records for label in "ABC"]
    assert len(diagnostics) == 2
    assert all("observer failed" in message for message in diagnostics)


def test_subscriber_without_qualname_logs_callable_type_and_error(
    caplog: pytest.LogCaptureFixture, monkeypatch: pytest.MonkeyPatch
) -> None:
    def fail(self: object, event: TaskEvent) -> None:
        raise ValueError("observer failed")

    class Observer:
        observe = event.task(partial(fail))

    logger = logging.getLogger("daglite.plugins")
    monkeypatch.setattr(logger, "handlers", [caplog.handler])
    monkeypatch.setattr(logger, "propagate", False)
    with session(plugins=Observer()) as ctx:
        assert ctx.event_processor is not None
        ctx.event_processor.dispatch(_task(ctx.session_id))

    assert any("partial" in message for message in caplog.messages)
    assert "ValueError: observer failed" in caplog.text


def test_typed_and_legacy_events_share_one_consumer_and_drain_before_session_end() -> None:
    calls = []
    caller = get_ident()

    class Observer:
        @event.task
        def record_execution(self, event: TaskEvent) -> None:
            calls.append(("task", event, get_ident()))

        @event.catalog
        def record_io(self, event: CatalogEvent) -> None:
            calls.append(("catalog", event, get_ident()))

        def register_event_handlers(self, registry: EventRegistry) -> None:
            registry.register(
                "progress", lambda topic, data: calls.append((topic, data, get_ident()))
            )

        @hook.after_session_end
        def finish(self) -> None:
            calls.append(("end", None, get_ident()))

    with session(plugins=Observer()) as ctx:
        assert ctx.event_processor is not None
        task, catalog = _task(ctx.session_id), _catalog(ctx.session_id)
        ctx.event_processor.dispatch(task)
        ctx.event_reporter.report("progress", {"count": 1})
        ctx.event_processor.dispatch(catalog)

    consumer = calls[0][2]
    assert consumer != caller
    assert calls == [
        ("task", task, consumer),
        ("progress", {"count": 1}, consumer),
        ("catalog", catalog, consumer),
        ("end", None, caller),
    ]


def test_worker_messages_reach_original_observers_without_serializing_their_state() -> None:
    class Observer:
        def __init__(self) -> None:
            self.lock = Lock()
            self.tasks: list[TaskEvent] = []

        @event.task
        def record(self, event: TaskEvent) -> None:
            with self.lock:
                self.tasks.append(event)

    class Mixed(Observer):
        def create_worker_plugin(self) -> SerializablePlugin:
            return SerializablePlugin()

    observer, mixed = Observer(), Mixed()
    with session(plugins={"observer": observer, "mixed": mixed}) as ctx:
        configs = serialize_plugin_manager(ctx.plugin_manager)
        assert list(configs) == ["mixed"]
        worker = deserialize_plugin_manager(pickle.loads(pickle.dumps(configs)))
        assert isinstance(worker.get_plugin("mixed"), SerializablePlugin)
        assert ctx.event_processor is not None
        queue: Queue[bytes] = Queue()
        source = ctx.event_processor.add_source(queue)
        task = _task(ctx.session_id)
        queue.put(pickle.dumps(_catalog(ctx.session_id)))
        queue.put(pickle.dumps(task))
        ctx.event_processor.remove_source(source)
        assert observer.tasks == mixed.tasks == [task]


def test_duplicate_subscriptions_fail_at_session_setup() -> None:
    class Duplicate:
        @event.task
        def first(self, event):
            pass

        @event.task
        def second(self, event):
            pass

    with pytest.raises(TypeError, match=r"Plugin 'metrics'.*@event\.task"):
        with session(plugins={"metrics": Duplicate()}):
            pytest.fail("Conflicting subscribers reached the session body")

    with pytest.raises(TypeError, match=r"Plugin 'metrics'.*@event\.task"):
        register_plugins(metrics=Duplicate())
    with session() as ctx:
        assert not ctx.plugin_manager.has_plugin("metrics")


def test_failed_hook_validation_leaves_global_name_available() -> None:
    class BadDefault:
        @hook.after_task
        def record(self, unknown):
            pass

    with pytest.raises(PluginValidationError, match="unknown"):
        register_plugins(audit=BadDefault())
    replacement = object()
    register_plugins(audit=replacement)
    with session() as ctx:
        assert ctx.plugin_manager.get_plugin("audit") is replacement


@pytest.mark.parametrize("name", ["missing", "defaulted", "keyword_only", "deferred"])
def test_invalid_subscribers_fail_at_decoration(name: str) -> None:
    class Invalid:
        def missing(self):
            pass

        def defaulted(self, event=None):
            pass

        def keyword_only(self, *, event):
            pass

        async def deferred(self, event):
            pass

    with pytest.raises(TypeError, match=name):
        event.task(getattr(Invalid, name))


def test_stacked_decorators_cannot_replace_another_subscription() -> None:
    with pytest.raises(TypeError, match="one Daglite decorator"):

        class Stacked:
            @event.task
            @event.task
            def observe(self, event):
                pass
