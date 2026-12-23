"""Unit tests for the logging subsystem."""

from __future__ import annotations

import logging
import os
from pathlib import Path
from queue import Full
from typing import Any
from unittest.mock import Mock
from unittest.mock import patch
from uuid import uuid4

import pytest
from rich.console import Console
from rich.logging import RichHandler

from daglite import map_tasks
from daglite import session
from daglite import task
from daglite.logging import CentralizedLoggingPlugin
from daglite.logging import LifecycleLoggingPlugin
from daglite.logging import TaskContextFilter
from daglite.logging._worker import ReporterHandler
from daglite.logging._worker import register_worker_log_receiver
from daglite.logging._worker import snapshot_worker_log_levels
from daglite.logging.core import LOGGER_EVENT
from daglite.logging.core import build_task_extra
from daglite.logging.core import format_duration
from daglite.plugins import TaskEvent
from daglite.plugins import event
from daglite.plugins.events import EventRegistry
from daglite.plugins.reporters import ProcessEventReporter
from daglite.settings import DagliteSettings


@pytest.fixture(autouse=True)
def _reset_logging():
    """Reset logging after each test so one test's handlers don't leak."""
    root = logging.getLogger()
    level, handlers = root.level, root.handlers[:]
    yield
    for handler in root.handlers[:]:
        if handler not in handlers:
            root.removeHandler(handler)
            handler.close()
    root.handlers = handlers
    root.setLevel(level)
    for name in list(logging.Logger.manager.loggerDict.keys()):
        if name.startswith("daglite"):
            lgr = logging.getLogger(name)
            lgr.handlers.clear()
            lgr.setLevel(logging.NOTSET)
            lgr.propagate = True


class TestFormatDuration:
    def test_milliseconds(self) -> None:
        assert format_duration(0.001) == "1 ms"
        assert format_duration(0.5) == "500 ms"
        assert format_duration(0.999) == "999 ms"

    def test_seconds(self) -> None:
        assert format_duration(1.0) == "1.00 s"
        assert format_duration(1.5) == "1.50 s"

    def test_minutes(self) -> None:
        assert format_duration(60.0) == "1 min 0.00 s"
        assert format_duration(90.5) == "1 min 30.50 s"


class TestBuildTaskExtra:
    def test_fields(self) -> None:
        tid = uuid4()
        extra = build_task_extra(tid, "my_task")
        assert extra["daglite_task_id"] == str(tid)
        assert extra["daglite_task_name"] == "my_task"
        assert extra["daglite_task_key"] == "my_task"


class TestReporterHandler:
    @pytest.mark.parametrize(
        ("failure", "message"),
        [
            (Full(), "Dropping event 'progress' because the worker queue is full"),
            (OSError("queue closed"), "Error reporting event progress: queue closed"),
        ],
    )
    def test_process_transport_diagnostics_stay_local(
        self, monkeypatch: pytest.MonkeyPatch, failure: Exception, message: str
    ) -> None:
        queue = Mock()
        queue.put_nowait.side_effect = [failure, None]
        reporter = ProcessEventReporter(queue)
        worker_logger = logging.getLogger("daglite")
        monkeypatch.setattr(worker_logger, "handlers", [])
        monkeypatch.setattr(worker_logger, "propagate", True)
        monkeypatch.setattr(worker_logger, "level", logging.WARNING)
        monkeypatch.setattr(worker_logger, "disabled", False)
        fallback = Mock(spec=logging.Handler, level=logging.WARNING)
        monkeypatch.setattr(logging, "lastResort", fallback)

        monkeypatch.setattr(logging.getLogger(), "handlers", [ReporterHandler(reporter)])
        reporter.report("progress", {})

        queue.put_nowait.assert_called_once()
        fallback.handle.assert_called_once()
        assert fallback.handle.call_args.args[0].getMessage() == message

    def test_emit_basic_log(self) -> None:
        mock_reporter = Mock()
        handler = ReporterHandler(mock_reporter)

        base = logging.getLogger("test.emit")
        record = base.makeRecord("test.emit", logging.INFO, "test.py", 42, "Test message", (), None)

        handler.handle(record)

        mock_reporter.report.assert_called_once()
        call_args = mock_reporter.report.call_args
        assert call_args[0][0] == LOGGER_EVENT
        payload = call_args[0][1]
        assert payload["name"] == "test.emit"
        assert payload["levelno"] == logging.INFO
        assert payload["msg"] == "Test message"

    def test_emit_skips_already_forwarded(self) -> None:
        mock_reporter = Mock()
        handler = ReporterHandler(mock_reporter)

        base = logging.getLogger("test.skip")
        record = base.makeRecord("test.skip", logging.INFO, "t.py", 1, "msg", (), None)
        record._daglite_already_forwarded = True  # type: ignore[attr-defined]

        handler.handle(record)
        assert not mock_reporter.report.called

    def test_emit_skips_logging_from_inside_the_transport(self) -> None:
        reporter = Mock()
        handler = ReporterHandler(reporter)
        record = logging.LogRecord(
            "test.transport", logging.INFO, "worker.py", 1, "message", (), None
        )

        def report(*args) -> None:
            if reporter.report.call_count == 1:
                handler.handle(record)

        reporter.report.side_effect = report
        handler.handle(record)
        reporter.report.assert_called_once()

    def test_emit_with_exception(self) -> None:
        import sys

        mock_reporter = Mock()
        handler = ReporterHandler(mock_reporter)
        base = logging.getLogger("test.exception")

        try:
            raise ValueError("Test error")
        except ValueError:
            exc = sys.exc_info()
            record = base.makeRecord("test.exception", logging.ERROR, "t.py", 1, "Error", (), exc)

        handler.handle(record)
        payload = mock_reporter.report.call_args[0][1]
        assert payload["exc_info"] is None
        assert "ValueError" in payload["exc_text"]


class TestCentralizedLoggingPlugin:
    def test_default_level(self) -> None:
        plugin = CentralizedLoggingPlugin()
        assert snapshot_worker_log_levels([plugin]).minimum == logging.WARNING

    def test_custom_level(self) -> None:
        plugin = CentralizedLoggingPlugin(level=logging.INFO)
        assert snapshot_worker_log_levels([plugin]).minimum == logging.INFO

    def test_filtered_by_level(self, caplog) -> None:
        registry = EventRegistry()
        register_worker_log_receiver(registry, [CentralizedLoggingPlugin(level=logging.WARNING)])
        info = logging.LogRecord("test.logger", logging.INFO, "worker.py", 1, "info", (), None)
        with caplog.at_level(logging.DEBUG):
            registry.dispatch(LOGGER_EVENT, vars(info))
        assert "info" not in caplog.text

    def test_coordinator_logger_level_is_respected(self, caplog) -> None:
        registry = EventRegistry()
        register_worker_log_receiver(registry, [CentralizedLoggingPlugin(level=logging.DEBUG)])
        record = logging.LogRecord("test.logger", logging.INFO, "worker.py", 1, "info", (), None)
        with caplog.at_level(logging.WARNING, logger=record.name):
            registry.dispatch(LOGGER_EVENT, vars(record))
        assert caplog.records == []

    def test_restores_log_record_fields_and_exception_text(self, caplog) -> None:
        registry = EventRegistry()
        register_worker_log_receiver(registry, [CentralizedLoggingPlugin(level=logging.INFO)])
        record = logging.LogRecord(
            "test.logger", logging.ERROR, "/worker/module.py", 123, "failed", (), None, "do_work"
        )
        record.exc_text = "Traceback:\nValueError: Test error"
        record.stack_info = "Worker stack"
        record.process = 654
        record.threadName = "worker-thread"
        record.levelname = "CUSTOM"
        payload = {**vars(record), "daglite_task_name": "test_task"}
        with caplog.at_level(logging.INFO):
            registry.dispatch(LOGGER_EVENT, payload)
        restored = caplog.records[-1]
        assert restored.getMessage() == "failed"
        assert restored.pathname == "/worker/module.py"
        assert restored.filename == "module.py"
        assert restored.lineno == 123
        assert restored.funcName == "do_work"
        assert restored.created == record.created
        assert restored.process == 654
        assert restored.threadName == "worker-thread"
        assert restored.levelno == logging.ERROR
        assert restored.levelname == "CUSTOM"
        assert restored.exc_text == record.exc_text
        assert restored.stack_info == "Worker stack"
        assert vars(restored)["daglite_task_name"] == "test_task"
        assert "ValueError: Test error" in caplog.text


class TestLifecycleInit:
    def test_custom_level(self) -> None:
        LifecycleLoggingPlugin(
            name="test.lifecycle", level=logging.DEBUG, config={"version": 1, "incremental": True}
        )
        assert logging.getLogger("test.lifecycle").level == logging.DEBUG

    def test_daglite_debug_assigns_handlers(self) -> None:
        with patch.dict(os.environ, {"DAGLITE_DEBUG": "1"}):
            LifecycleLoggingPlugin()
        base = logging.getLogger("daglite")
        lifecycle = logging.getLogger("daglite.lifecycle")
        assert len(base.handlers) > 0
        assert base.handlers == lifecycle.handlers


@pytest.mark.parametrize(
    ("transition", "level", "message"),
    [
        (
            {"phase": "retrying", "attempt": 1, "error_type": "ValueError"},
            logging.WARNING,
            "Retrying after failure (attempt 1): ValueError",
        ),
        (
            {"phase": "retry_finished", "attempt": 1, "succeeded": False},
            logging.DEBUG,
            "Retry attempt 1 failed",
        ),
        (
            {"phase": "retry_finished", "attempt": 2, "succeeded": True},
            logging.INFO,
            "Retry succeeded on attempt 2",
        ),
        (
            {
                "phase": "failed",
                "duration": 0.01,
                "error_type": "OSError",
                "failure_stage": "cache",
            },
            logging.ERROR,
            "Failed after 10 ms (cache): OSError",
        ),
        ({"phase": "failed", "error_type": "LookupError"}, logging.ERROR, "Failed: LookupError"),
        ({"phase": "cache_hit"}, logging.INFO, "Using cached result"),
        ({"phase": "closed", "duration": 1.5}, logging.INFO, "Closed early after 1.50 s"),
        ({"phase": "cancelled", "duration": 0.02}, logging.INFO, "Cancelled after 20 ms"),
    ],
)
def test_lifecycle_logger_formats_task_events(
    transition: dict[str, Any],
    level: int,
    message: str,
    caplog: pytest.LogCaptureFixture,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    logger = logging.getLogger("daglite.test.lifecycle")
    monkeypatch.setattr(logger, "handlers", [caplog.handler])
    monkeypatch.setattr(logger, "propagate", False)
    plugin = LifecycleLoggingPlugin(
        name=logger.name, level=logging.DEBUG, config={"version": 1, "incremental": True}
    )
    with session(plugins=plugin) as ctx:
        assert ctx.event_processor is not None
        ctx.event_processor.dispatch(
            TaskEvent(
                session_id=ctx.session_id,
                task_id=uuid4(),
                name="load",
                backend="inline",
                **transition,
            )
        )

    records = [r for r in caplog.records if r.name == logger.name]
    assert len(records) == 3
    assert records[0].getMessage() == f"Starting session {ctx.session_id}"
    assert records[1].levelno == level
    assert records[1].getMessage() == f"Task 'load' - {message}"
    assert records[2].getMessage().startswith(f"Session {ctx.session_id} completed in ")


def test_bundled_handlers_all_supply_context(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.chdir(tmp_path)
    LifecycleLoggingPlugin()
    for name in ("", "daglite.lifecycle", "daglite.tasks"):
        logger = logging.getLogger(name)
        assert logger.handlers
        for handler in logger.handlers:
            assert any(isinstance(f, TaskContextFilter) for f in handler.filters)
    logging.getLogger("daglite.tasks").info("outside a task")
    assert "outside a task" in (tmp_path / "run.log").read_text(encoding="utf-8")


def test_bundled_formatter_includes_task_name_once(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.chdir(tmp_path)
    plugin = LifecycleLoggingPlugin()

    @task
    def work() -> None:
        logging.getLogger("daglite.tasks").info("in a task")

    with session(plugins=plugin):
        work()

    text = (tmp_path / "run.log").read_text(encoding="utf-8")
    assert text.count("Task 'work' - in a task") == 1
    assert text.count("Task 'work' - Starting task") == 1
    assert "Task 'work' - Task 'work'" not in text


@task(name="load[{path}]", retries=1)
def _log_path(path: str) -> str:
    logging.getLogger("example.load").warning("file loaded")
    return path


@pytest.mark.parametrize("backend", ["inline", "thread", "process"])
@pytest.mark.parametrize("logger_count", [0, 1, 2])
def test_task_events_are_independent_of_lifecycle_loggers(
    backend: str,
    logger_count: int,
    caplog: pytest.LogCaptureFixture,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen: list[TaskEvent] = []

    class Observer:
        @event.task
        def record(self, event: TaskEvent) -> None:
            seen.append(event)

    names = [f"daglite.test.lifecycle{i}" for i in range(logger_count)]
    loggers = [
        LifecycleLoggingPlugin(name=name, config={"version": 1, "incremental": True})
        for name in names
    ]
    for name in ["example.load", *names]:
        logger = logging.getLogger(name)
        monkeypatch.setattr(logger, "handlers", [caplog.handler])
        monkeypatch.setattr(logger, "propagate", False)

    settings = DagliteSettings(max_backend_threads=1, max_parallel_processes=1, cache_store=None)
    with session(backend=backend, plugins=[*loggers, Observer()], settings=settings):
        assert map_tasks(_log_path, ["red"]) == ["red"]

    assert [e.phase for e in seen] == ["started", "completed"]
    assert seen[0].task_id == seen[1].task_id
    assert [r.getMessage() for r in caplog.records if r.name == "example.load"] == ["file loaded"]
    for name in names:
        records = [r for r in caplog.records if r.name == name and vars(r).get("daglite_task_id")]
        start, finish = records
        assert start.getMessage() == f"Task 'load[red][0]' - Starting task using {backend} backend"
        assert finish.getMessage().startswith(
            "Task 'load[red][0]' - Completed task successfully in "
        )
        for record in records:
            assert vars(record)["daglite_task_id"] == str(seen[0].task_id)
            assert (
                vars(record)["daglite_task_name"]
                == vars(record)["daglite_task_key"]
                == seen[0].name
            )


@pytest.mark.parametrize("backend", ["inline", "thread", "process"])
def test_bundled_console_renders_task_keys_literally(
    backend: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    plugin = LifecycleLoggingPlugin()
    handler = next(h for h in logging.getLogger().handlers if isinstance(h, RichHandler))
    console = Console(record=True, width=200, force_terminal=False)
    monkeypatch.setattr(handler, "console", console)
    settings = DagliteSettings(max_backend_threads=1, max_parallel_processes=1, cache_store=None)
    paths = ["/data.csv", "red"]

    with session(backend=backend, plugins=plugin, settings=settings):
        assert map_tasks(_log_path, paths) == paths

    output = console.export_text()
    for index, path in enumerate(paths):
        prefix = f"Task 'load[{path}][{index}]' - "
        assert output.count(prefix + "file loaded") == 1
        assert output.count(prefix + "Starting task") == 1
