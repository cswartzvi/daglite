"""A single consumer drains each source in order, including during shutdown."""

from __future__ import annotations

import logging
import pickle
from asyncio import CancelledError
from concurrent.futures import ThreadPoolExecutor
from contextvars import ContextVar
from ctypes import c_bool
from queue import Queue
from threading import Event
from threading import get_ident
from types import SimpleNamespace
from unittest.mock import MagicMock
from unittest.mock import Mock

import pytest

from daglite._transport import Transport
from daglite._transport import WorkerSender


def test_consumer_does_not_inherit_the_producer_context() -> None:
    active = ContextVar("active", default=False)
    observed: list[bool] = []
    transport = Transport(lambda _: observed.append(active.get()))
    token = active.set(True)
    try:
        transport.start()
        transport.dispatch("message")
        transport.stop()
        assert active.get()
    finally:
        active.reset(token)
    assert observed == [False]


def test_switching_to_a_shared_fifo_preserves_local_and_worker_order() -> None:
    entered, release = Event(), Event()
    received: list[object] = []

    def handle(message: object) -> None:
        if message == "before":
            entered.set()
            assert release.wait(timeout=5)
        received.append(message)

    manager = MagicMock()
    manager.__enter__.return_value = manager
    manager.Queue.return_value = Queue()
    context = SimpleNamespace(Manager=lambda: manager, RawValue=lambda kind: kind())
    # Local objects should not need to be picklable when a process pool is active.
    marker = Event()
    transport = Transport(handle)
    transport.start()
    try:
        transport.dispatch("before")
        assert entered.wait(timeout=5)
        transport.dispatch(1)
        transport.dispatch(2)
        with transport.worker_sender(context) as first:
            pass
        first.send("worker-one")
        transport.dispatch(marker)
        with transport.worker_sender(context) as second:
            pass
        second.send("worker-two")
        first.send("worker-three")
        transport.dispatch("received")
        manager.Queue.assert_called_once()
        manager.__exit__.assert_not_called()
    finally:
        release.set()
        transport.stop()
    assert received == [
        "before",
        1,
        2,
        "worker-one",
        marker,
        "worker-two",
        "worker-three",
        "received",
    ]
    manager.__exit__.assert_called_once()


@pytest.mark.parametrize("failure", ["send", "receive"])
def test_failed_ipc_preserves_local_messages(
    failure: str, caplog: pytest.LogCaptureFixture
) -> None:
    entered, release = Event(), Event()
    received: list[object] = []

    def handle(message: object) -> None:
        if message == "before":
            entered.set()
            assert release.wait(timeout=5)
        received.append(message)

    manager = MagicMock()
    queue = manager.__enter__.return_value.Queue.return_value
    queue.get_nowait.side_effect = EOFError
    context = SimpleNamespace(Manager=lambda: manager, RawValue=lambda kind: kind())
    transport = Transport(handle)
    transport.start()
    try:
        transport.dispatch("before")
        assert entered.wait(timeout=5)
        with transport.worker_sender(context) as sender:
            pass
        transport.dispatch("accepted")
        if failure == "send":
            queue.put_nowait.side_effect = BrokenPipeError
        transport.dispatch("current")
        transport.dispatch("after")
    finally:
        release.set()
        transport.stop()
    assert sender.failed.value
    assert received == ["before", "accepted", "current", "after"]
    assert "Worker transport closed" in caplog.text


def test_failed_ticket_send_drains_accepted_messages_before_local_fallback() -> None:
    entered, release, drained = Event(), Event(), Event()
    received: list[object] = []

    def handle(message: object) -> None:
        if message == "hold":
            entered.set()
            assert release.wait(timeout=5)
        received.append(message)
        if message == "fallback":
            drained.set()

    # Separate manager proxy connections let reads keep working after a failed write.
    manager = MagicMock()
    queue = Mock(wraps=Queue())
    manager.__enter__.return_value.Queue.return_value = queue
    context = SimpleNamespace(Manager=lambda: manager, RawValue=lambda kind: kind())
    transport = Transport(handle)
    transport.start()
    try:
        transport.dispatch("hold")
        assert entered.wait(timeout=5)
        with transport.worker_sender(context) as sender:
            pass
        sender.send("completed")
        transport.dispatch("received")
        sender.send("worker")
        queue.put_nowait.side_effect = BrokenPipeError
        transport.dispatch("failed ticket")
        assert sender.failed.value
        transport.dispatch("fallback")
        release.set()
        assert drained.wait(timeout=5)
        transport.dispatch("later")
    finally:
        release.set()
        transport.stop()
    assert received == [
        "hold",
        "completed",
        "received",
        "worker",
        "failed ticket",
        "fallback",
        "later",
    ]


def test_local_and_worker_messages_share_a_consumer() -> None:
    received: list[tuple[object, int]] = []
    transport = Transport(lambda message: received.append((message, get_ident())))
    queue: Queue[bytes] = Queue()
    failed = c_bool()
    worker = WorkerSender(queue, failed)
    transport.start()
    try:
        transport.start()  # Repeated startup must keep the same consumer.
        source = transport.add_source(queue, failed)
        assert source is not None
        transport.dispatch("local-one")
        worker.send("worker-one")
        transport.dispatch("local-two")
        worker.send("worker-two")
        transport.remove_source(source)
    finally:
        transport.stop()

    assert not failed.value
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


def test_closed_transport_rejects_local_messages_and_new_sources(
    caplog: pytest.LogCaptureFixture,
) -> None:
    received: list[object] = []
    transport = Transport(received.append)
    transport.start()
    transport.stop()
    transport.dispatch("too late")
    with pytest.raises(RuntimeError, match="Transport is closed"):
        transport.add_source(Queue(), c_bool())
    assert received == []
    assert "Could not enqueue notification" in caplog.text
    assert "Transport is closed" in caplog.text


def test_bad_worker_data_does_not_interrupt_delivery(caplog: pytest.LogCaptureFixture) -> None:
    received: list[object] = []
    transport = Transport(received.append)
    worker: Queue[object] = Queue()
    transport.start()
    try:
        source = transport.add_source(worker, c_bool())
        assert source is not None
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
    sender = WorkerSender(worker, c_bool())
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
    failed, healthy = c_bool(), c_bool()
    worker: Queue[bytes] = Queue()
    transport.start()
    try:
        source = transport.add_source(disconnected, failed)
        assert source is not None
        transport.add_source(worker, healthy)
        transport.remove_source(source)
        WorkerSender(worker, healthy).send("healthy")
    finally:
        transport.stop()
    assert received == ["healthy"]
    assert failed.value and not healthy.value
    assert "transport closed before it drained" in caplog.text


@pytest.mark.parametrize("failure", [OSError, CancelledError, SystemExit])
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


def test_consumer_failure_releases_sources_even_when_diagnostics_exit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    logger = logging.getLogger("daglite._transport")
    monkeypatch.setattr(logger, "exception", Mock(side_effect=SystemExit))
    monkeypatch.setattr(logger, "error", Mock(side_effect=SystemExit))
    transport = Transport(Mock())
    transport.start()
    worker: Queue[bytes] = Queue()
    failed = c_bool()
    source = transport.add_source(worker, failed)
    assert source is not None
    finished = transport._sources[source].finished
    faulty = Mock()
    faulty.get_nowait.side_effect = RuntimeError("consumer failed")
    try:
        transport.add_source(faulty, c_bool())
        assert finished.wait(timeout=5)
        assert failed.value
        transport.dispatch("too late")
        WorkerSender(worker, failed).send("too late")
        assert transport._local.empty()
        assert worker.empty()
        late = c_bool()
        assert transport.add_source(Queue(), late) is None
        assert late.value
    finally:
        transport.stop()

    with pytest.raises(RuntimeError, match="failed transport"):
        transport.start()
