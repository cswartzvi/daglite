"""Tests for serialized coordinator dispatch and notification draining."""

from __future__ import annotations

import pickle
from concurrent.futures import ThreadPoolExecutor
from queue import Queue
from threading import Event
from threading import get_ident

import pytest

from daglite.plugins.events import EventProcessor
from daglite.plugins.events import EventRegistry
from daglite.plugins.events import PluginEvent
from daglite.plugins.reporters import DirectEventReporter


class TestEventProcessor:
    def test_local_and_worker_notifications_share_one_consumer(self) -> None:
        received: list[tuple[str, int]] = []
        registry = EventRegistry()
        registry.register("event", lambda _, data: received.append((data["value"], get_ident())))
        processor = EventProcessor(registry)
        worker: Queue[bytes] = Queue()
        producer = get_ident()

        processor.start()
        try:
            source = processor.add_source(worker)
            for item in ("local-one", "local-two"):
                processor.dispatch(PluginEvent(type="event", data={"value": item}))
            for item in ("worker-one", "worker-two"):
                worker.put(pickle.dumps(PluginEvent(type="event", data={"value": item})))
            processor.remove_source(source)
        finally:
            processor.stop()

        threads = {thread for _, thread in received}
        assert len(threads) == 1
        assert producer not in threads
        assert [value for value, _ in received if value.startswith("local")] == [
            "local-one",
            "local-two",
        ]
        assert [value for value, _ in received if value.startswith("worker")] == [
            "worker-one",
            "worker-two",
        ]

    def test_overflow_drops_new_events_and_waits_for_accepted_handlers(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        entered, release = Event(), Event()
        handled: list[int] = []

        def handle(_, data) -> None:
            if data["value"] == 0:
                entered.set()
                assert release.wait(timeout=5)
            handled.append(data["value"])

        registry = EventRegistry()
        registry.register("event", handle)
        processor = EventProcessor(registry, max_pending=2)
        reporter = DirectEventReporter(processor.dispatch)
        processor.start()

        with ThreadPoolExecutor(max_workers=1) as callers:
            try:
                reporter.report("event", {"value": 0})
                assert entered.wait(timeout=5)
                for value in range(1, 20):
                    reporter.report("event", {"value": value})

                stopped = callers.submit(processor.stop)
                with pytest.raises(TimeoutError):
                    stopped.result(timeout=0.05)
                assert handled == []
            finally:
                release.set()
                processor.stop()

        assert handled == [0, 1, 2]
        assert "coordinator queue is full" in caplog.text

    def test_invalid_worker_event_does_not_interrupt_dispatch(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        received: list[int] = []
        registry = EventRegistry()
        registry.register("event", lambda _, data: received.append(data["value"]))
        processor = EventProcessor(registry)
        worker: Queue[bytes] = Queue()
        processor.start()
        try:
            source = processor.add_source(worker)
            worker.put(b"invalid")
            worker.put(pickle.dumps(PluginEvent(type="event", schema_version=2)))
            worker.put(pickle.dumps(PluginEvent(type="event", data={"value": 1})))
            processor.remove_source(source)
        finally:
            processor.stop()
        assert received == [1]
        assert "Could not decode a plugin event" in caplog.text
        assert "invalid plugin event envelope" in caplog.text
