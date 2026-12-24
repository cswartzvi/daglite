"""Process-worker logging and plugin placement through a real session."""

from __future__ import annotations

import logging
import os
from pathlib import Path

import pytest

from daglite import map_tasks
from daglite import session
from daglite import task
from daglite._context import BackendContext
from daglite._context import SessionContext
from daglite._context import TaskContext
from daglite.backends.manager import BackendManager
from daglite.logging import CentralizedLoggingPlugin
from daglite.logging import LifecycleLoggingPlugin
from daglite.logging import TaskContextFilter
from daglite.plugins.manager import task_plugin_manager
from daglite.settings import DagliteSettings

from .examples.plugins import PluginWithTaskHooks
from .examples.plugins import SerializablePlugin


def _log_without_plugin() -> int:
    logging.getLogger("example.default").warning("plain worker log")
    return os.getpid()


def test_session_forwards_worker_logs_without_a_logging_plugin(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    monkeypatch.setattr("daglite.plugins.manager._PLUGIN_MANAGER", None)
    logger = logging.getLogger("example.default")
    monkeypatch.setattr(logger, "handlers", [caplog.handler])
    monkeypatch.setattr(logger, "propagate", False)
    monkeypatch.setattr(logger, "level", logging.WARNING)

    with session(settings=DagliteSettings(max_parallel_processes=1, cache_store=None)):
        backend = BackendManager.get_active().get("process")
        worker_pid = backend.submit(_log_without_plugin, ()).result(timeout=15)

    assert worker_pid != os.getpid()
    records = [record for record in caplog.records if record.name == logger.name]
    assert [(record.getMessage(), record.process) for record in records] == [
        ("plain worker log", worker_pid)
    ]


@task(cache=True)
def report_from_worker(value: int) -> list[tuple[str, float, int]]:
    logger = logging.getLogger("example.library")
    assert not logger.isEnabledFor(logging.DEBUG)
    logger.warning("worker computed %s", value, extra={"job_id": "example"})
    logging.addLevelName(35, "WORKER_NOTICE")
    try:
        raise ValueError("worker exception")
    except ValueError:
        logger.log(35, "worker caught an exception", exc_info=True, stack_info=True)

    worker = BackendContext.get()
    assert worker is not None and worker.plugin_manager is not None
    manager = worker.plugin_manager
    assert manager.get_plugin("coordinator") is None
    assert manager.get_plugin("lifecycle") is None
    states = []
    for name in ("first", "second"):
        plugin = manager.get_plugin(name)
        assert isinstance(plugin, SerializablePlugin)
        states.append((plugin.name, plugin.threshold, plugin.call_count))
    return states


def test_worker_logging_uses_coordinator_handlers_and_named_plugins(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    records: list[logging.LogRecord] = []

    class Recorder(logging.Handler):
        def emit(self, record: logging.LogRecord) -> None:
            records.append(record)

    logfile = tmp_path / "coordinator.log"
    file_handler = logging.FileHandler(logfile, encoding="utf-8")
    file_handler.setFormatter(logging.Formatter("%(levelname)s|%(name)s|%(message)s"))
    library = logging.getLogger("example.library")
    lifecycle = logging.getLogger("example.workflow")
    for logger in (library, lifecycle):
        monkeypatch.setattr(logger, "handlers", [file_handler])
        monkeypatch.setattr(logger, "level", logging.INFO)
        monkeypatch.setattr(logger, "propagate", False)
    library.addHandler(Recorder())

    coordinator = object()
    worker_first = SerializablePlugin(threshold=0.6, name="worker-a")
    worker_second = SerializablePlugin(threshold=0.9, name="worker-b")
    worker_first.call_count = 100
    plugin = LifecycleLoggingPlugin(name=lifecycle.name, config={"version": 1, "incremental": True})
    settings = DagliteSettings(max_parallel_processes=1, cache_store=str(tmp_path / "cache"))

    try:
        with session(
            backend="process",
            plugins={
                "lifecycle": plugin,
                "centralized": CentralizedLoggingPlugin(level=logging.WARNING),
                "coordinator": coordinator,
                "first": PluginWithTaskHooks(worker_first),
                "second": PluginWithTaskHooks(worker_second),
            },
            settings=settings,
        ):
            expected = [[("worker-a", 0.6, 1), ("worker-b", 0.9, 1)]]
            assert map_tasks(report_from_worker, [7]) == expected
            assert map_tasks(report_from_worker, [7]) == expected
    finally:
        file_handler.close()

    assert worker_first.call_count == 100
    assert worker_second.call_count == 0
    assert [record.getMessage() for record in records] == [
        "worker computed 7",
        "worker caught an exception",
    ]
    warning, error = records
    assert warning.process is not None and warning.process != os.getpid()
    assert warning.funcName == "report_from_worker"
    assert warning.pathname == __file__
    assert vars(warning)["job_id"] == "example"
    assert vars(warning)["daglite_task_name"] == "report_from_worker[0]"
    assert vars(warning)["daglite_task_key"] == "report_from_worker[0]"
    assert error.levelno == 35
    assert error.levelname == "WORKER_NOTICE"
    assert error.exc_text is not None and "ValueError: worker exception" in error.exc_text
    assert error.stack_info
    log_text = logfile.read_text(encoding="utf-8")
    assert log_text.count("WARNING|example.library|worker computed 7") == 1
    assert "Starting task using process backend" in log_text
    cached = "INFO|example.workflow|Task 'report_from_worker[0]' - Using cached result"
    assert log_text.splitlines().count(cached) == 1
    assert not (tmp_path / "run.log").exists()


@task
def _read_counter(_input: int) -> int:
    context = BackendContext.get() or SessionContext.get()
    assert context is not None and context.plugin_manager is not None
    manager = task_plugin_manager(context.plugin_manager)
    component = manager.get_plugin("PluginWithTaskHooks")
    assert isinstance(component, SerializablePlugin)
    return component.call_count


@pytest.mark.parametrize("backend", ["inline", "thread", "process"])
def test_one_plugin_registration_runs_task_hooks_on_every_backend(backend: str) -> None:
    plugin = PluginWithTaskHooks(SerializablePlugin())
    settings = DagliteSettings(max_parallel_processes=1, max_backend_threads=1, cache_store=None)
    with session(backend=backend, plugins=plugin, settings=settings):
        assert map_tasks(_read_counter, [0], backend=backend) == [1]
        assert map_tasks(_read_counter, [0], backend=backend) == [2]


class _BrokenWorker(SerializablePlugin):
    @classmethod
    def from_config(cls, config):
        raise ValueError("invalid plugin configuration")


def test_worker_initialization_failure_reaches_the_caller_with_plugin_name() -> None:
    settings = DagliteSettings(max_parallel_processes=1, cache_store=None)
    with session(plugins={"audit": PluginWithTaskHooks(_BrokenWorker())}, settings=settings):
        backend = BackendManager.get_active().get("process")
        with pytest.raises(
            RuntimeError,
            match="Could not initialize worker plugin 'audit': invalid plugin configuration",
        ):
            backend.submit(os.getpid, ()).result(timeout=15)


@task
def _log_identity(index: int) -> str:
    logger = logging.getLogger("example.identity")
    logger.warning("in task %d", index)
    logger.warning("override %d", index, extra={"daglite_task_key": "custom", "job_id": index})
    context = TaskContext.get()
    assert context is not None
    return str(context.metadata.id)


@pytest.mark.parametrize("backend", ["inline", "thread", "process"])
def test_task_context_on_standard_loggers(
    backend: str, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    logger = logging.getLogger("example.identity")
    monkeypatch.setattr(logger, "handlers", [caplog.handler])
    monkeypatch.setattr(logger, "propagate", False)
    monkeypatch.setattr(caplog.handler, "filters", [TaskContextFilter()])
    settings = DagliteSettings(max_parallel_processes=1, max_backend_threads=2, cache_store=None)
    with session(backend=backend, settings=settings):
        ids = map_tasks(_log_identity, [0, 1], backend=backend)
    logger.warning("after tasks")

    records = [r for r in caplog.records if r.name == logger.name]
    assert len(records) == 5
    fields = {r.getMessage(): vars(r) for r in records}
    assert ids[0] != ids[1]
    for index, task_id in enumerate(ids):
        name = f"_log_identity[{index}]"
        plain = fields[f"in task {index}"]
        assert plain["daglite_task_id"] == task_id
        assert plain["daglite_task_name"] == plain["daglite_task_key"] == name
        override = fields[f"override {index}"]
        assert override["daglite_task_id"] == task_id
        assert override["daglite_task_name"] == name
        assert override["daglite_task_key"] == "custom"
        assert override["job_id"] == index
    for field in ("daglite_task_id", "daglite_task_name", "daglite_task_key"):
        assert fields["after tasks"][field] == ""
