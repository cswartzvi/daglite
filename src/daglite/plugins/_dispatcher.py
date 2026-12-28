"""Register and dispatch lifecycle event subscribers on the coordinator."""

from __future__ import annotations

import logging
from collections.abc import Sequence

from pluggy import HookspecMarker
from pluggy import PluginManager

from daglite.plugins._events import CatalogEvent
from daglite.plugins._events import TaskEvent

EVENT_NAMESPACE = "daglite_events"
_spec = HookspecMarker(EVENT_NAMESPACE)
logger = logging.getLogger(__name__)


class _EventSpecs:
    @_spec
    def task(self, event: TaskEvent) -> None:
        """Observe a task transition."""

    @_spec
    def catalog(self, event: CatalogEvent) -> None:
        """Observe catalog I/O."""


def build_event_manager(plugins: Sequence[tuple[str, object]]) -> PluginManager:
    """Reuse each coordinator instance under its original registration name."""
    manager = PluginManager(EVENT_NAMESPACE)
    manager.add_hookspecs(_EventSpecs)
    # Pluggy calls ordinary implementations last-registered first. Reverse
    # only the observer registrations so synchronous hooks retain their order.
    for name, plugin in reversed(plugins):
        manager.register(plugin, name=name)
        seen: set[str] = set()
        for caller in manager.get_hookcallers(plugin) or ():
            if caller.name in seen:
                raise TypeError(f"Plugin {name!r} has multiple @event.{caller.name} subscribers")
            seen.add(caller.name)
    manager.check_pending()
    return manager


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
