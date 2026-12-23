"""A single consumer drains each source in order, including during shutdown."""

from __future__ import annotations

import logging
import pickle
from asyncio import CancelledError
from concurrent.futures import ThreadPoolExecutor
from queue import Queue
from threading import Event
from threading import get_ident
from unittest.mock import Mock

import pytest

from daglite._transport import Transport
from daglite._transport import WorkerSender


def test_local_and_worker_messages_share_a_consumer() -> None:
    received: list[tuple[object, int]] = []
    transport = Transport(lambda message: received.append((message, get_ident())))
    manager = Mock()
    manager.Queue.return_value = Queue()
    transport.start()
    try:
        with transport.worker_sender(manager) as worker:
            transport.dispatch("local-one")
            worker.send("worker-one")
            transport.dispatch("local-two")
            worker.send("worker-two")
    finally:
        transport.stop()

    (consumer,) = {thread for _, thread in received}
    assert consumer != get_ident()
    names = [name for name, _ in received]
    assert len(names) == 4
    assert names.index("local-one") < names.index("local-two")
    assert names.index("worker-one") < names.index("worker-two")


def test_local_queue_grows_during_a_burst_and_drains_before_shutdown() -> None:
    entered, release = Event(), Event()
    handled: list[object] = []

    def handle(message: object) -> None:
        if message == 0:
            entered.set()
            assert release.wait(timeout=5)
        handled.append(message)

    transport = Transport(handle)
    transport.start()
    with ThreadPoolExecutor(max_workers=1) as callers:
        try:
            transport.dispatch(0)
            assert entered.wait(timeout=5)
            for value in range(1, 4096):
                transport.dispatch(value)

            stopped = callers.submit(transport.stop)
            with pytest.raises(TimeoutError):
                stopped.result(timeout=0.05)
            assert handled == []
        finally:
            release.set()
            transport.stop()

    assert handled == list(range(4096))


def test_local_dispatch_after_shutdown_reports_the_failure(
    caplog: pytest.LogCaptureFixture,
) -> None:
    received: list[object] = []
    transport = Transport(received.append)
    transport.start()
    transport.stop()
    transport.dispatch("too late")
    assert received == []
    assert "Could not enqueue notification" in caplog.text
    assert "Transport is closed" in caplog.text


def test_bad_worker_data_does_not_interrupt_delivery(caplog: pytest.LogCaptureFixture) -> None:
    received: list[object] = []
    transport = Transport(received.append)
    worker: Queue[object] = Queue()
    transport.start()
    try:
        source = transport.add_source(worker)
        worker.put("not bytes")
        worker.put(b"invalid")
        worker.put(pickle.dumps("valid"))
        transport.remove_source(source)
    finally:
        transport.stop()
    assert received == ["valid"]
    assert "Could not decode a worker message" in caplog.text
    assert "invalid worker payload" in caplog.text


def test_worker_send_failures_leave_accepted_messages_intact(
    caplog: pytest.LogCaptureFixture,
) -> None:
    worker: Queue[bytes] = Queue()
    sender = WorkerSender(worker)
    sender.send("first")
    sender.send({"callback": lambda: None})
    sender.send("last")
    assert pickle.loads(worker.get_nowait()) == "first"
    assert pickle.loads(worker.get_nowait()) == "last"
    assert worker.empty()
    assert "Could not enqueue notification" in caplog.text


def test_disconnected_worker_does_not_prevent_other_sources_draining(
    caplog: pytest.LogCaptureFixture,
) -> None:
    received: list[object] = []
    transport = Transport(received.append)
    disconnected = Mock()
    disconnected.get_nowait.side_effect = EOFError
    worker: Queue[bytes] = Queue()
    transport.start()
    try:
        source = transport.add_source(disconnected)
        transport.add_source(worker)
        transport.remove_source(source)
        WorkerSender(worker).send("healthy")
    finally:
        transport.stop()
    assert received == ["healthy"]
    assert "transport closed before it drained" in caplog.text


@pytest.mark.parametrize("failure", [OSError, CancelledError])
def test_delivery_and_diagnostic_failures_do_not_abort_drain(
    monkeypatch: pytest.MonkeyPatch, failure: type[BaseException]
) -> None:
    deliver = Mock(side_effect=[failure("handler failed"), None])
    diagnostics = Mock(side_effect=failure("diagnostic failed"))
    monkeypatch.setattr(logging.getLogger("daglite._transport"), "exception", diagnostics)
    transport = Transport(deliver)
    transport.start()
    try:
        transport.dispatch("raises")
        transport.dispatch("after")
    finally:
        transport.stop()

    diagnostics.assert_called_once()
    assert [call.args[0] for call in deliver.call_args_list] == ["raises", "after"]
