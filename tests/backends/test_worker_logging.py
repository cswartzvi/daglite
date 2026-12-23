"""Worker logs and task events progress independently and drain before final reporting."""

from __future__ import annotations

import logging
from concurrent.futures import ThreadPoolExecutor
from threading import Event

import pytest

from daglite import session
from daglite import task
from daglite.backends.manager import BackendManager
from daglite.plugins import TaskEvent
from daglite.plugins import event
from daglite.plugins import hook
from daglite.settings import DagliteSettings


@task
def _log_and_double(value: int) -> int:
    logging.getLogger("example.independent").warning("worker %d", value)
    return value * 2


@pytest.mark.parametrize("blocked", ["events", "logs"])
def test_worker_logs_and_task_events_progress_independently(
    blocked: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    entered, release = Event(), Event()
    logged, completed, leaving = Event(), Event(), Event()
    messages: list[str] = []
    phases: list[tuple[int | None, str]] = []
    reports: list[tuple[int, int]] = []

    def hold() -> None:
        entered.set()
        assert release.wait(timeout=15)

    class Recorder(logging.Handler):
        def emit(self, record: logging.LogRecord) -> None:
            message = record.getMessage()
            if blocked == "logs" and message == "worker 1":
                hold()
            messages.append(message)
            if message == "worker 2":
                logged.set()

    class Observer:
        @event.task
        def record(self, event: TaskEvent) -> None:
            if blocked == "events" and event.map_index == 0 and event.phase == "started":
                hold()
            phases.append((event.map_index, event.phase))
            if event.map_index == 1 and event.phase == "completed":
                completed.set()

        @hook.after_session_end
        def report(self) -> None:
            reports.append((len(messages), len(phases)))

    logger = logging.getLogger("example.independent")
    monkeypatch.setattr(logger, "handlers", [Recorder()])
    monkeypatch.setattr(logger, "propagate", False)
    monkeypatch.setattr(logger, "level", logging.WARNING)

    def run() -> None:
        settings = DagliteSettings(max_parallel_processes=1, cache_store=None)
        with session(plugins=Observer(), settings=settings):
            backend = BackendManager.get_active().get("process")
            assert backend.submit(_log_and_double, (1,), map_index=0).result(timeout=10) == 2
            # Submit only after the first callback is blocked, so delivery cannot win a race.
            assert entered.wait(timeout=5)
            assert backend.submit(_log_and_double, (2,), map_index=1).result(timeout=10) == 4
            leaving.set()

    with ThreadPoolExecutor(max_workers=1) as caller:
        running = caller.submit(run)
        try:
            assert leaving.wait(timeout=15)
            progress = logged if blocked == "events" else completed
            assert progress.wait(timeout=3)
            with pytest.raises(TimeoutError):
                running.result(timeout=0.25)
            assert not reports
        finally:
            release.set()
        running.result(timeout=10)

    assert messages == ["worker 1", "worker 2"]
    assert phases == [(0, "started"), (0, "completed"), (1, "started"), (1, "completed")]
    assert reports == [(2, 4)]
