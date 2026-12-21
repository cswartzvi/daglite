"""Unit tests for the logging subsystem."""

from __future__ import annotations

import asyncio
import logging
import os
from pathlib import Path
from queue import Full
from typing import TYPE_CHECKING
from unittest.mock import Mock
from unittest.mock import patch
from uuid import uuid4

import pytest

from daglite import session
from daglite import task
from daglite._instrument import format_duration
from daglite.logging import TaskContextFilter
from daglite.logging import configure_logging
from daglite.logging import log_call
from daglite.logging import log_session
from daglite.logging import log_step
from daglite.logging.core import LOGGER_EVENT
from daglite.logging.core import _ReporterHandler
from daglite.logging.core import build_task_extra
from daglite.logging.plugin import CentralizedLoggingPlugin
from daglite.logging.plugin import LifecycleLoggingPlugin
from daglite.logging.plugin import _TaskLifecycleHooks
from daglite.plugins.reporters import ProcessEventReporter

if TYPE_CHECKING:
    from daglite.tasks import TaskMetadata
else:
    TaskMetadata = object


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

        monkeypatch.setattr(logging.getLogger(), "handlers", [_ReporterHandler(reporter)])
        reporter.report("progress", {})

        queue.put_nowait.assert_called_once()
        fallback.handle.assert_called_once()
        assert fallback.handle.call_args.args[0].getMessage() == message

    def test_emit_basic_log(self) -> None:
        mock_reporter = Mock()
        handler = _ReporterHandler(mock_reporter)

        base = logging.getLogger("test.emit")
        record = base.makeRecord("test.emit", logging.INFO, "test.py", 42, "Test message", (), None)

        handler.emit(record)

        mock_reporter.report.assert_called_once()
        call_args = mock_reporter.report.call_args
        assert call_args[0][0] == LOGGER_EVENT
        payload = call_args[0][1]
        assert payload["name"] == "test.emit"
        assert payload["levelno"] == logging.INFO
        assert payload["msg"] == "Test message"

    def test_emit_skips_already_forwarded(self) -> None:
        mock_reporter = Mock()
        handler = _ReporterHandler(mock_reporter)

        base = logging.getLogger("test.skip")
        record = base.makeRecord("test.skip", logging.INFO, "t.py", 1, "msg", (), None)
        record._daglite_already_forwarded = True  # type: ignore[attr-defined]

        handler.emit(record)
        assert not mock_reporter.report.called

    def test_emit_skips_logging_from_inside_the_transport(self) -> None:
        reporter = Mock()
        handler = _ReporterHandler(reporter)
        record = logging.LogRecord(
            "test.transport", logging.INFO, "worker.py", 1, "message", (), None
        )

        def report(*args) -> None:
            if reporter.report.call_count == 1:
                handler.emit(record)

        reporter.report.side_effect = report
        handler.emit(record)
        reporter.report.assert_called_once()

    def test_emit_with_exception(self) -> None:
        import sys

        mock_reporter = Mock()
        handler = _ReporterHandler(mock_reporter)
        base = logging.getLogger("test.exception")

        try:
            raise ValueError("Test error")
        except ValueError:
            exc = sys.exc_info()
            record = base.makeRecord("test.exception", logging.ERROR, "t.py", 1, "Error", (), exc)

        handler.emit(record)
        payload = mock_reporter.report.call_args[0][1]
        assert payload["exc_info"] is None
        assert "ValueError" in payload["exc_text"]


class TestCentralizedLoggingPlugin:
    def test_default_level(self) -> None:
        plugin = CentralizedLoggingPlugin()
        assert plugin._level == logging.WARNING

    def test_custom_level(self) -> None:
        plugin = CentralizedLoggingPlugin(level=logging.INFO)
        assert plugin._level == logging.INFO

    def test_filtered_by_level(self, caplog) -> None:
        plugin = CentralizedLoggingPlugin(level=logging.WARNING)
        info = logging.LogRecord("test.logger", logging.INFO, "worker.py", 1, "info", (), None)
        with caplog.at_level(logging.DEBUG):
            plugin._handle_log_event(LOGGER_EVENT, vars(info))
        assert "info" not in caplog.text

    def test_coordinator_logger_level_is_respected(self, caplog) -> None:
        plugin = CentralizedLoggingPlugin(level=logging.DEBUG)
        record = logging.LogRecord("test.logger", logging.INFO, "worker.py", 1, "info", (), None)
        with caplog.at_level(logging.WARNING, logger=record.name):
            plugin._handle_log_event(LOGGER_EVENT, vars(record))
        assert caplog.records == []

    def test_restores_log_record_fields_and_exception_text(self, caplog) -> None:
        plugin = CentralizedLoggingPlugin(level=logging.INFO)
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
            plugin._handle_log_event(LOGGER_EVENT, payload)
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
        plugin = LifecycleLoggingPlugin(level=logging.DEBUG)
        assert plugin._logger.level == logging.DEBUG

    def test_daglite_debug_assigns_handlers(self) -> None:
        with patch.dict(os.environ, {"DAGLITE_DEBUG": "1"}):
            LifecycleLoggingPlugin()
        base = logging.getLogger("daglite")
        lifecycle = logging.getLogger("daglite.lifecycle")
        assert len(base.handlers) > 0
        assert base.handlers == lifecycle.handlers


class TestLifecycleDirectHookPaths:
    """Direct task hook paths when no reporter is available."""

    @pytest.fixture()
    def plugin(self) -> _TaskLifecycleHooks:
        return LifecycleLoggingPlugin().create_worker_plugin()

    @pytest.fixture()
    def metadata(self) -> "TaskMetadata":
        from daglite.tasks import TaskMetadata

        return TaskMetadata(id=uuid4(), name="test_task", backend="inline")

    def test_before_node_execute_direct(self, plugin, metadata) -> None:
        plugin.before_node_execute(metadata=metadata, reporter=None)

    def test_after_node_execute_direct(self, plugin, metadata) -> None:
        plugin.after_node_execute(metadata=metadata, result=42, duration=0.01, reporter=None)

    def test_on_node_error_direct(self, plugin, metadata) -> None:
        plugin.on_node_error(
            metadata=metadata, error=ValueError("boom"), duration=0.01, reporter=None
        )

    def test_before_node_retry_direct(self, plugin, metadata) -> None:
        plugin.before_node_retry(
            metadata=metadata, attempt=1, error=ValueError("retry"), reporter=None
        )

    def test_after_node_retry_succeeded_direct(self, plugin, metadata) -> None:
        plugin.after_node_retry(metadata=metadata, attempt=2, succeeded=True, reporter=None)

    def test_after_node_retry_failed_direct(self, plugin, metadata) -> None:
        plugin.after_node_retry(metadata=metadata, attempt=1, succeeded=False, reporter=None)


class TestLifecycleEventHandlers:
    """Coordinator-side event handlers for ``LifecycleLoggingPlugin``."""

    @pytest.fixture()
    def plugin(self) -> LifecycleLoggingPlugin:
        return LifecycleLoggingPlugin()

    def test_handle_node_retry_result_failed(self, plugin) -> None:
        # Just call the handler; debug output may not appear without extra config.
        plugin._handle_node_retry_result(
            "daglite-logging-node-retry-result",
            {"node_id": uuid4(), "node_key": "flaky_task", "attempt": 2, "succeeded": False},
        )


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


def test_standalone_configuration_reuses_application_handlers(tmp_path: Path, capsys):
    logger = logging.getLogger("example.app")
    logfile = tmp_path / "app.log"
    existing = logging.getLogger().handlers[:]
    configure_logging()
    configure_logging(console="plain", log_file=logfile)
    with pytest.raises(ValueError):
        configure_logging(console_level="INVALID")
    plugin = LifecycleLoggingPlugin()
    assert logging.getLogger().handlers[: len(existing)] == existing

    @task
    def work() -> None:
        logger.info("in a task")

    with session(plugins=plugin):
        work()
    logger.debug("file only")
    output = capsys.readouterr().err
    assert output.count("Task 'work' - in a task") == 1
    assert output.count("Task 'work' - Starting task") == 1
    assert "file only" not in output
    configure_logging(console="none")
    assert logging.getLogger().handlers == existing
    text = logfile.read_text(encoding="utf-8")
    assert text.count("in a task") == 1
    assert text.count("Task 'work' - Starting task") == 1
    assert "file only" in text


def test_standalone_instrumentation(caplog):
    logger = logging.getLogger("example.app")

    @log_call(logger, "read {path} x{count}")
    def read(path: str, count: int = 2) -> str:
        return path * count

    assert read.__name__ == "read"
    with caplog.at_level(logging.DEBUG, logger=logger.name):
        with log_session(logger), log_step(logger, "import", verbose=True):
            assert read("a") == "aa"
    records = [r for r in caplog.records if r.name == logger.name]
    start, step, call, done, finished, end = records
    assert start.getMessage().startswith("Starting log session ")
    assert step.levelno == logging.INFO
    assert call.levelno == logging.DEBUG
    assert call.getMessage() == "Starting read a x2"
    assert done.getMessage().startswith("Finished read a x2 in ")
    assert finished.getMessage().startswith("Finished import in ")
    assert end.getMessage().startswith(f"Finished log session {start.getMessage().split()[-1]} in ")
    with pytest.raises(ValueError, match="unknown"):
        log_call(logger, "read {unknown}")(read)


def test_log_call_rejects_deferred_iteration():
    def rows():
        yield 1

    with pytest.raises(TypeError, match="log_step"):
        log_call(logging.getLogger(__name__), "read rows")(rows)


def test_log_call_awaits_completion_and_reraises(caplog):
    logger = logging.getLogger("example.async")
    failure = ValueError("failed")

    @log_call(logger, "read {path}", verbose=True)
    async def read(path: str) -> None:
        await asyncio.sleep(0)
        raise failure

    with caplog.at_level(logging.INFO, logger=logger.name), pytest.raises(ValueError) as exc:
        with log_session(logger):
            asyncio.run(read(path="a"))
    assert exc.value is failure
    records = [r for r in caplog.records if r.name == logger.name]
    assert records[1].getMessage() == "Starting read a"
    assert records[2].getMessage().startswith("Failed read a after ")
    assert [r for r in records if r.exc_info] == [records[-1]]
    assert records[-1].getMessage().startswith("Failed log session ")
