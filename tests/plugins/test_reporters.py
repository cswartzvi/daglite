"""Unit tests for event reporter implementations (DirectEventReporter, ProcessEventReporter)."""

from __future__ import annotations

import pickle
import threading
from queue import Full
from queue import Queue
from unittest.mock import Mock
from uuid import uuid4

from daglite.plugins.reporters import DirectEventReporter
from daglite.plugins.reporters import ProcessEventReporter


class TestDirectEventReporter:
    """DirectEventReporter dispatches via in-process callback under a lock."""

    def test_report_and_is_direct(self) -> None:
        callback = Mock()
        session_id = uuid4()
        reporter = DirectEventReporter(callback, session_id=session_id)
        assert reporter.is_direct is True

        reporter.report("test_event", {"key": "value"})

        callback.assert_called_once()
        event = callback.call_args[0][0]
        assert event.type == "test_event"
        assert event.data["key"] == "value"
        assert event.session_id == session_id
        assert event.timestamp > 0
        assert event.thread_id == threading.get_ident()

    def test_thread_safety(self) -> None:
        callback = Mock()
        reporter = DirectEventReporter(callback)

        threads = [
            threading.Thread(target=reporter.report, args=(f"event_{i}", {"v": i}))
            for i in range(10)
        ]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        assert callback.call_count == 10

    def test_error_handling(self, caplog) -> None:
        callback = Mock(side_effect=ValueError("Callback error"))
        reporter = DirectEventReporter(callback)

        reporter.report("test_event", {"key": "value"})

        assert "Error reporting event test_event" in caplog.text
        assert "Callback error" in caplog.text


class TestProcessEventReporter:
    """ProcessEventReporter puts events onto a multiprocessing Queue."""

    def test_report_and_is_direct(self) -> None:
        queue: Queue[bytes] = Queue()
        reporter = ProcessEventReporter(queue)
        assert reporter.is_direct is False

        reporter.report("test_event", {"key": "value"})

        event = pickle.loads(queue.get(timeout=1))
        assert event.type == "test_event"
        assert event.data["key"] == "value"

    def test_error_handling(self, caplog) -> None:
        queue = Mock()
        queue.put_nowait.side_effect = RuntimeError("Queue error")
        reporter = ProcessEventReporter(queue)

        reporter.report("test_event", {"key": "value"})

        assert "Error reporting event test_event" in caplog.text
        assert "Queue error" in caplog.text

    def test_overflow_is_reported(self, caplog) -> None:
        queue = Mock()
        queue.put_nowait.side_effect = Full()
        reporter = ProcessEventReporter(queue)
        reporter.report("test_event", {})
        assert "worker queue is full" in caplog.text

    def test_unserializable_event_is_reported_and_valid_event_survives(self, caplog) -> None:
        queue: Queue[bytes] = Queue(maxsize=2)
        reporter = ProcessEventReporter(queue)
        reporter.report("invalid", {"callback": lambda: None})
        reporter.report("valid", {"value": 2})
        assert pickle.loads(queue.get(timeout=1)).type == "valid"
        assert queue.empty()
        assert "Error reporting event invalid" in caplog.text
