"""Lifecycle snapshots and the publisher used by task execution."""

from __future__ import annotations

import os
import time
from collections.abc import Callable
from dataclasses import dataclass
from dataclasses import field
from threading import get_ident
from typing import Literal
from uuid import UUID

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


@dataclass(frozen=True, slots=True)
class TaskPublisher:
    """Bind a session ID to its local or process queue only when tasks have observers."""

    session_id: UUID
    send: Callable[[TaskEvent], None]
