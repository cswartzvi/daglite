"""Publish task snapshots and dispatch typed lifecycle events through Pluggy."""

from __future__ import annotations

import logging
from collections.abc import Callable
from collections.abc import Sequence
from dataclasses import dataclass
from uuid import UUID

from daglite.plugins._lifecycle import CatalogEvent
from daglite.plugins._lifecycle import TaskEvent
from daglite.plugins._lifecycle import build_event_manager

logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class TaskPublisher:
    """Bind a session ID to its local or process queue only when tasks have observers."""

    session_id: UUID
    send: Callable[[TaskEvent], None]


class EventDispatcher:
    """Route supported lifecycle snapshots to the session's coordinator plugins."""

    def __init__(self, plugins: Sequence[tuple[str, object]]) -> None:
        self._observers = build_event_manager(plugins)
        self.has_task_observers = bool(self._observers.hook.task.get_hookimpls())

    def dispatch(self, event: object) -> None:
        """Validate the event family and schema before invoking its subscribers."""
        if isinstance(event, TaskEvent) and event.schema_version == 1:
            self._observers.hook.task(event=event)
        elif isinstance(event, CatalogEvent) and event.schema_version == 1:
            self._observers.hook.catalog(event=event)
        else:
            logger.warning("Ignoring an invalid plugin event envelope")
