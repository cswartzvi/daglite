"""Connect the session's transport, log receiver and plugin subscribers."""

from collections.abc import Sequence
from uuid import UUID

from daglite._transport import Transport
from daglite.logging._handlers import WorkerLog
from daglite.logging._receiver import worker_log_receiver
from daglite.plugins._dispatcher import EventDispatcher
from daglite.plugins._events import TaskPublisher


class Coordinator:
    """Route accepted notifications to the session's reporting components."""

    def __init__(self, session_id: UUID, plugins: Sequence[tuple[str, object]]) -> None:
        self._events = EventDispatcher(plugins)
        self._replay = worker_log_receiver(plugin for _, plugin in plugins)
        self.transport = Transport(self._deliver)
        self.publisher = (
            TaskPublisher(session_id, self.transport.dispatch)
            if self._events.has_task_observers
            else None
        )

    def _deliver(self, message: object) -> None:
        if isinstance(message, WorkerLog):
            self._replay(message)
        else:
            self._events.dispatch(message)
