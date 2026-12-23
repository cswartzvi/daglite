"""Typed lifecycle notifications and their coordinator-only Pluggy registrations."""

from __future__ import annotations

import os
import time
from collections.abc import Sequence
from dataclasses import dataclass
from dataclasses import field
from threading import get_ident
from typing import Literal
from uuid import UUID

from pluggy import HookspecMarker
from pluggy import PluginManager

EVENT_NAMESPACE = "daglite_events"
_spec = HookspecMarker(EVENT_NAMESPACE)
TaskPhase = Literal[
    "started",
    "retrying",
    "retry_finished",
    "completed",
    "failed",
    "cache_hit",
    "cancelled",
    "closed",
]
FailureStage = Literal["body", "hook", "cache"]


@dataclass(frozen=True, slots=True, kw_only=True)
class _LifecycleEvent:
    session_id: UUID
    timestamp: float = field(default_factory=time.time)
    process_id: int = field(default_factory=os.getpid)
    thread_id: int = field(default_factory=get_ident)
    duration: float | None = None
    error_type: str | None = None
    schema_version: int = field(default=1, init=False, repr=False)


@dataclass(frozen=True, slots=True, kw_only=True)
class TaskEvent(_LifecycleEvent):
    """Snapshot of a task execution transition, without live inputs or results."""

    task_id: UUID
    name: str
    backend: str
    phase: TaskPhase
    parent_id: UUID | None = None
    map_index: int | None = None
    attempt: int | None = None
    succeeded: bool | None = None
    failure_stage: FailureStage | None = None


@dataclass(frozen=True, slots=True, kw_only=True)
class CatalogEvent(_LifecycleEvent):
    """Snapshot of a catalog operation, independent of the optional catalog extra."""

    operation_id: UUID
    field: str
    action: Literal["discover", "read", "write"]
    phase: Literal["started", "completed", "failed"]
    task_id: UUID | None = None
    partition: str | int | tuple[str | int, ...] | None = None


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
