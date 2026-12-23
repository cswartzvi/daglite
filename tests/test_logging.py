"""Unit tests for the logging subsystem."""

from __future__ import annotations

import logging
import os
from asyncio import CancelledError
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from queue import Full
from queue import Queue
from threading import Event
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
from daglite._transport import TRANSPORT_DIAGNOSTIC
from daglite._transport import WorkerSender
from daglite.logging import CentralizedLoggingPlugin
from daglite.logging import LifecycleLoggingPlugin
from daglite.logging import TaskContextFilter
from daglite.logging._worker import WorkerLogHandler
from daglite.logging._worker import replay_worker_log
from daglite.logging._worker import setup_worker_logging
from daglite.logging._worker import snapshot_worker_log_levels
from daglite.logging.core import build_task_extra
from daglite.logging.core import format_duration
from daglite.plugins import TaskEvent
from daglite.plugins import event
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


class TestWorkerLogHandler:
    @pytest.mark.parametrize(
        ("failure", "level", "message"),
        [
            (Full(), logging.WARNING, "full"),
            (OSError("queue closed"), logging.ERROR, "queue closed"),
        ],
    )
    def test_process_transport_diagnostics_stay_local(
        self, monkeypatch: pytest.MonkeyPatch, failure: Exception, level: int, message: str
    ) -> None:
        queue = Mock()
        queue.put_nowait.side_effect = [failure, None]
        handler = WorkerLogHandler(WorkerSender(queue, "log").send)
        worker_logger = logging.getLogger("daglite")
        monkeypatch.setattr(worker_logger, "handlers", [])
        monkeypatch.setattr(worker_logger, "propagate", True)
        monkeypatch.setattr(worker_logger, "level", logging.WARNING)
        monkeypatch.setattr(worker_logger, "disabled", False)
        fallback = Mock(spec=logging.Handler, level=logging.WARNING)
        monkeypatch.setattr(logging, "lastResort", fallback)
        monkeypatch.setattr(logging.getLogger(), "handlers", [handler])

        handler.handle(logging.LogRecord("worker", logging.INFO, "worker.py", 1, "work", (), None))

        queue.put_nowait.assert_called_once()
        fallback.handle.assert_called_once()
        diagnostic = fallback.handle.call_args.args[0]
        assert getattr(diagnostic, TRANSPORT_DIAGNOSTIC)
        assert diagnostic.levelno == level
        assert message in logging.Formatter().format(diagnostic)

    def test_diagnostic_fallback_cannot_reenter_a_worker_handler(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        send_log = Mock()
        handler = WorkerLogHandler(send_log)
        monkeypatch.setattr(logging, "lastResort", handler)
        record = logging.LogRecord("worker", logging.WARNING, "t.py", 1, "queue full", (), None)
        setattr(record, TRANSPORT_DIAGNOSTIC, True)
        handler.handle(record)
        send_log.assert_not_called()

    def test_rendered_log_preserves_the_original_record(self) -> None:
        send_log = Mock()
        handler = WorkerLogHandler(send_log)
        record = logging.LogRecord(
            "test.emit", logging.INFO, "test.py", 42, "Test %s", ("message",), None
        )

        handler.handle(record)

        send_log.assert_called_once()
        (payload,) = send_log.call_args.args
        assert payload["name"] == "test.emit"
        assert payload["levelno"] == logging.INFO
        assert payload["msg"] == "Test message"
        assert payload["args"] == ()
        assert record.msg == "Test %s" and record.args == ("message",)

    def test_replayed_log_is_not_forwarded_again(
        self, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
    ) -> None:
        send_log = Mock()
        logger = logging.getLogger("test.replay")
        monkeypatch.setattr(logger, "handlers", [WorkerLogHandler(send_log), caplog.handler])
        monkeypatch.setattr(logger, "propagate", False)
        record = logging.LogRecord(logger.name, logging.WARNING, "t.py", 1, "message", (), None)

        replay_worker_log(vars(record))

        assert caplog.messages == ["message"]
        send_log.assert_not_called()

    def test_emit_skips_logging_from_inside_the_transport(self) -> None:
        send_log = Mock()
        handler = WorkerLogHandler(send_log)
        record = logging.LogRecord(
            "test.transport", logging.INFO, "worker.py", 1, "message", (), None
        )

        def send(fields) -> None:
            if send_log.call_count == 1:
                handler.handle(record)

        send_log.side_effect = send
        handler.handle(record)
        send_log.assert_called_once()

    def test_callback_failure_does_not_disable_later_logs(self) -> None:
        send_log = Mock(side_effect=[OSError("unavailable"), None])
        handler = WorkerLogHandler(send_log, minimum=logging.WARNING)
        info = logging.LogRecord("worker", logging.INFO, "t.py", 1, "skip", (), None)
        warning = logging.LogRecord("worker", logging.WARNING, "t.py", 2, "work", (), None)
        with patch.object(handler, "handleError") as handle_error:
            handler.handle(info)
            handler.handle(warning)
            handler.handle(warning)
        handle_error.assert_called_once_with(warning)
        assert send_log.call_count == 2

    def test_emit_with_exception(self) -> None:
        import sys

        send_log = Mock()
        handler = WorkerLogHandler(send_log)
        base = logging.getLogger("test.exception")

        try:
            raise ValueError("Test error")
        except ValueError:
            exc = sys.exc_info()
            record = base.makeRecord("test.exception", logging.ERROR, "t.py", 1, "Error", (), exc)

        handler.handle(record)
        (payload,) = send_log.call_args.args
        assert payload["exc_info"] is None
        assert "ValueError: Test error" in payload["exc_text"]


class TestWorkerLogListener:
    def test_drains_a_full_queue_before_stopping(
        self, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
    ) -> None:
        entered, release, stopping = Event(), Event(), Event()
        messages: list[str] = []

        class Recorder(logging.Handler):
            def emit(self, record: logging.LogRecord) -> None:
                if record.msg == "first":
                    entered.set()
                    assert release.wait(timeout=5)
                messages.append(record.getMessage())

        target = logging.getLogger("test.full")
        monkeypatch.setattr(target, "handlers", [Recorder()])
        monkeypatch.setattr(target, "propagate", False)
        manager = Mock()
        manager.Queue.return_value = Queue(maxsize=1)

        def run() -> None:
            with setup_worker_logging(manager, []) as config:
                send = config.sender.send
                send({"name": target.name, "levelno": logging.WARNING, "msg": "first"})
                assert entered.wait(timeout=5)
                for msg in ("second", "dropped"):
                    send({"name": target.name, "levelno": logging.WARNING, "msg": msg})
                stopping.set()

        with ThreadPoolExecutor(max_workers=1) as executor:
            finished = executor.submit(run)
            try:
                assert stopping.wait(timeout=5)
                with pytest.raises(TimeoutError):
                    finished.result(timeout=0.2)
            finally:
                release.set()
            finished.result(timeout=5)

        assert messages == ["first", "second"]
        assert "Worker log queue is full" in caplog.text

    @pytest.mark.parametrize("failure", [OSError, CancelledError])
    def test_replay_and_diagnostic_failures_do_not_abort_drain(
        self, monkeypatch: pytest.MonkeyPatch, failure: type[BaseException]
    ) -> None:
        target = logging.getLogger("test.replay")
        handle = Mock(side_effect=[failure("replay failed"), None])
        monkeypatch.setattr(target, "handle", handle)
        diagnostics = Mock(side_effect=failure("diagnostic failed"))
        monkeypatch.setattr(logging.getLogger("daglite.logging._worker"), "exception", diagnostics)
        manager = Mock()
        manager.Queue.return_value = Queue()
        with setup_worker_logging(manager, []) as config:
            for msg in ("raises", "after"):
                config.sender.send({"name": target.name, "levelno": logging.WARNING, "msg": msg})

        diagnostics.assert_called_once()
        assert [call.args[0].msg for call in handle.call_args_list] == ["raises", "after"]

    def test_bad_payload_does_not_prevent_later_replay(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        manager = Mock()
        queue = manager.Queue.return_value = Queue()
        with setup_worker_logging(manager, []) as config:
            config.sender.send({"callback": lambda: None})
            queue.put("invalid")
            queue.put(b"bad pickle")
            config.sender.send(["invalid fields"])
            config.sender.send({"name": "test.good", "levelno": logging.WARNING, "msg": "after"})

        assert "Could not enqueue worker log" in caplog.text
        assert caplog.messages.count("Could not replay a worker log record") == 3
        assert caplog.messages.count("after") == 1

    def test_queue_disconnect_stops_listener(self, caplog: pytest.LogCaptureFixture) -> None:
        manager = Mock()
        queue = manager.Queue.return_value
        queue.get.side_effect = EOFError
        queue.put.side_effect = EOFError
        with setup_worker_logging(manager, []):
            pass
        assert "Worker log queue closed before it drained" in caplog.text


class TestCentralizedLoggingPlugin:
    def test_default_level(self) -> None:
        plugin = CentralizedLoggingPlugin()
        assert snapshot_worker_log_levels([plugin]).minimum == logging.WARNING

    def test_worker_and_receiver_use_the_lowest_requested_level(self, caplog) -> None:
        plugins = [
            CentralizedLoggingPlugin(logging.WARNING),
            CentralizedLoggingPlugin(logging.INFO),
        ]
        levels = snapshot_worker_log_levels(plugins)
        assert levels.minimum == logging.INFO
        record = logging.LogRecord("test.logger", logging.INFO, "worker.py", 1, "info", (), None)
        with caplog.at_level(logging.DEBUG):
            replay_worker_log(vars(record), minimum=levels.minimum)
        assert caplog.messages == ["info"]

    def test_filtered_by_level(self, caplog) -> None:
        info = logging.LogRecord("test.logger", logging.INFO, "worker.py", 1, "info", (), None)
        with caplog.at_level(logging.DEBUG):
            replay_worker_log(vars(info), minimum=logging.WARNING)
        assert "info" not in caplog.text

    def test_coordinator_logger_level_is_respected(self, caplog) -> None:
        record = logging.LogRecord("test.logger", logging.INFO, "worker.py", 1, "info", (), None)
        with caplog.at_level(logging.WARNING, logger=record.name):
            replay_worker_log(vars(record), minimum=logging.DEBUG)
        assert caplog.records == []

    def test_restores_log_record_fields_and_exception_text(self, caplog) -> None:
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
            replay_worker_log(payload, minimum=logging.INFO)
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
        ctx._event_processor.dispatch(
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
