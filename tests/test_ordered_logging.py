"""Verify the ordering seen by application handlers across execution boundaries."""

from __future__ import annotations

import asyncio
import logging
from pathlib import Path
from threading import Event
from threading import get_ident

import pytest

from daglite import async_session
from daglite import gather_tasks
from daglite import map_tasks
from daglite import session
from daglite import task
from daglite.logging import LifecycleLoggingPlugin
from daglite.logging import SessionLogHandler
from daglite.settings import DagliteSettings

_LOG = logging.getLogger("example.ordered")


@task
def double(value: int) -> int:
    _LOG.info("Computed %s", value * 2)
    return value * 2


@task
async def async_double(value: int) -> int:
    await asyncio.sleep(0)
    _LOG.info("Computed %s", value * 2)
    return value * 2


class _Gate(logging.Handler):
    """Hold the first lifecycle record until the caller has logged its result."""

    def __init__(self) -> None:
        super().__init__()
        self.entered = Event()
        self.release_gate = Event()
        self.timed_out = False
        self.records: list[logging.LogRecord] = []
        self.writers: list[int] = []

    def emit(self, record: logging.LogRecord) -> None:
        self.records.append(record)
        self.writers.append(get_ident())
        if "Starting task" in record.getMessage() and not self.entered.is_set():
            self.entered.set()
            self.timed_out = not self.release_gate.wait(timeout=10)


@pytest.fixture
def gate(monkeypatch: pytest.MonkeyPatch) -> _Gate:
    handler = _Gate()
    monkeypatch.setattr(_LOG, "handlers", [SessionLogHandler(handler)])
    monkeypatch.setattr(_LOG, "propagate", False)
    monkeypatch.setattr(_LOG, "level", logging.INFO)
    return handler


def _assert_receipt(gate: _Gate) -> None:
    assert not gate.timed_out
    start, started, body, completed, receipt, end = gate.records
    assert start.getMessage().startswith("Starting session")
    assert "Starting task" in started.getMessage()
    assert body.getMessage() == "Computed 6"
    assert "Completed task successfully" in completed.getMessage()
    assert receipt.getMessage() == "Received 6"
    assert "ended after" in end.getMessage()
    assert vars(started)["daglite_task_id"] == vars(body)["daglite_task_id"]
    assert vars(completed)["daglite_task_id"] == vars(body)["daglite_task_id"]
    assert vars(receipt)["daglite_task_id"] == ""
    assert len(set(gate.writers[1:-1])) == 1
    assert get_ident() not in gate.writers[1:-1]


@pytest.mark.parametrize("backend", ["inline", "thread", "process"])
def test_receipt_waits_in_the_same_queue_as_task_logs(backend: str, gate: _Gate) -> None:
    settings = DagliteSettings(cache_store=None, max_parallel_processes=1)
    with session(backend=backend, plugins=LifecycleLoggingPlugin(_LOG.name), settings=settings):
        try:
            [result] = map_tasks(double, [3])
            assert gate.entered.wait(timeout=5)
            _LOG.info("Received %s", result, extra={"local_only": lambda: result})
            assert len(gate.records) == 2
        finally:
            gate.release_gate.set()
    _assert_receipt(gate)


def test_async_receipt_preserves_context_and_order(gate: _Gate) -> None:
    async def run() -> None:
        async with async_session(plugins=LifecycleLoggingPlugin(_LOG.name)):
            try:
                [result] = await gather_tasks(async_double, [3])
                assert await asyncio.to_thread(gate.entered.wait, 5)
                _LOG.info("Received %s", result)
                assert len(gate.records) == 2
            finally:
                gate.release_gate.set()

    asyncio.run(run())
    _assert_receipt(gate)


def test_local_record_is_formatted_before_delivery(gate: _Gate) -> None:
    _LOG.info("before session")
    assert len(gate.records) == 1
    with session():
        try:
            _LOG.info("Starting task")
            assert gate.entered.wait(timeout=5)
            values = [1]
            _LOG.info("values %s", values)
            values.append(2)
            try:
                raise ValueError("bad input")
            except ValueError:
                _LOG.exception("failed")
        finally:
            gate.release_gate.set()
    _LOG.info("after session")
    assert not gate.timed_out
    assert [record.getMessage() for record in gate.records] == [
        "before session",
        "Starting task",
        "values [1]",
        "failed",
        "after session",
    ]
    assert "ValueError: bad input" in (gate.records[3].exc_text or "")
    assert gate.records[3].exc_info is None


def test_mixed_backends_share_one_file_in_submission_order(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "application.log"
    sink = logging.FileHandler(path)
    sink.setFormatter(logging.Formatter("%(message)s"))
    monkeypatch.setattr(_LOG, "handlers", [SessionLogHandler(sink)])
    monkeypatch.setattr(_LOG, "propagate", False)
    monkeypatch.setattr(_LOG, "level", logging.INFO)
    settings = DagliteSettings(max_parallel_processes=1, cache_store=None)
    backends = ["inline", "process", "thread", "multiprocessing", "inline", "process"]
    try:
        with session(plugins=LifecycleLoggingPlugin(_LOG.name), settings=settings):
            for index, backend in enumerate(backends):
                [result] = map_tasks(double, [index], backend=backend)
                _LOG.info("Received %d", result)
    finally:
        sink.close()
    lines = path.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 2 + 4 * len(backends)
    for index, backend in enumerate(backends):
        offset = 1 + 4 * index
        start, body, end, receipt = lines[offset : offset + 4]
        actual = "process" if backend == "multiprocessing" else backend
        assert f"Starting task using {actual} backend" in start
        assert body == f"Computed {2 * index}"
        assert "Completed task successfully" in end
        assert receipt == f"Received {2 * index}"
