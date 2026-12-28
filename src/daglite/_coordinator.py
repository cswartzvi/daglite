"""Connect the session's transport, log receiver and plugin subscribers."""

from collections.abc import Sequence
from uuid import UUID

from daglite._transport import Transport
from daglite.logging._handlers import LocalLog
from daglite.logging._handlers import WorkerLog
from daglite.logging._receiver import worker_log_receiver
from daglite.logging.plugin import LifecycleLoggingPlugin
from daglite.plugins._dispatcher import EventDispatcher
from daglite.plugins._dispatcher import is_valid_event
from daglite.plugins._events import TaskPublisher


class Coordinator:
    """Write lifecycle and application logs in order, independently of other subscribers."""

    def __init__(self, session_id: UUID, plugins: Sequence[tuple[str, object]]) -> None:
        logging_plugins = []
        observers = []
        for name, plugin in plugins:
            if isinstance(plugin, LifecycleLoggingPlugin):
                logging_plugins.append((name, plugin))
            else:
                observers.append((name, plugin))

        self._logging = EventDispatcher(logging_plugins) if logging_plugins else None
        events = EventDispatcher(observers)
        for _, plugin in logging_plugins:
            plugin._configure()
        self._replay = worker_log_receiver(plugin for _, plugin in plugins)
        self._observers = Transport(events.dispatch) if events.has_observers else None
        self.transport = Transport(self._deliver, name="DagliteLogs")
        self.publisher = (
            TaskPublisher(session_id, self.transport.dispatch)
            if self._logging is not None or events.has_task_observers
            else None
        )

    def start(self) -> None:
        """Start observers before opening the ordered transport to producers."""
        if self._observers is not None:
            self._observers.start()
        self.transport.start()

    def check_can_wait(self) -> None:
        """Reject synchronous shutdown from a callback that must finish first."""
        self.transport.check_can_wait()
        if self._observers is not None:
            self._observers.check_can_wait()

    def stop(self) -> None:
        """Drain the ordered stream before closing the last subscriber queue."""
        self.check_can_wait()
        try:
            self.transport.stop()
        finally:
            if self._observers is not None:
                self._observers.stop()

    def _deliver(self, message: object) -> None:
        if isinstance(message, WorkerLog):
            self._replay(message)
        elif isinstance(message, LocalLog):
            message.target.handle(message.record)
        elif is_valid_event(message):
            if self._observers is not None:
                self._observers.dispatch(message)
            # Render in place. Enqueuing the lifecycle record again could put
            # it behind the worker's next log or the caller's receipt.
            if self._logging is not None:
                self._logging.dispatch(message)
