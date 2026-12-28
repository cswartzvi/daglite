"""Execution context and ContextVar management for eager tasks."""

from __future__ import annotations

import time
from contextvars import ContextVar
from contextvars import Token
from dataclasses import dataclass
from dataclasses import field
from dataclasses import fields
from typing import TYPE_CHECKING, Any, ClassVar
from uuid import UUID
from uuid import uuid4

from typing_extensions import Self, override

if TYPE_CHECKING:
    from daglite._coordinator import Coordinator
    from daglite._transport import Transport
    from daglite.cache.store import CacheStore
    from daglite.plugins._events import TaskPublisher
    from daglite.plugins.manager import PluginManager
    from daglite.settings import DagliteSettings
    from daglite.tasks import TaskMetadata
else:
    CacheStore = Any
    PluginManager = Any
    Coordinator = Any
    Transport = Any
    TaskPublisher = Any
    DagliteSettings = Any
    TaskMetadata = Any


@dataclass
class BaseContext:
    """Base class for execution contexts."""

    __var__: ClassVar[ContextVar[Self | None]]
    _token: Token[Self | None] | None = field(default=None, init=False, repr=False)

    @classmethod
    def get(cls) -> Self | None:
        """Return the active instance of this context class, or `None` if none is active."""
        return cls.__var__.get()

    def __enter__(self) -> Self:
        if self._token is not None:
            raise RuntimeError("Context already entered. Context enter calls cannot be nested.")
        self._token = self.__var__.set(self)
        return self

    def __exit__(self, *_: Any) -> None:
        if not self._token:
            raise RuntimeError("Asymmetric use of context. Context exit called without an enter.")
        self.__var__.reset(self._token)
        self._token = None


class SerializableContext(BaseContext):
    """Base class for contexts that can be serialized to/from a dictionary."""

    def to_dict(self) -> dict[str, Any]:
        """Returns a dictionary representation of the context."""
        # NOTE: Subclasses can override this to add extra fields or remove fields.
        data = {}
        for field_ in fields(self):
            field_name = field_.name
            if field_name.startswith("_"):
                continue
            field_value = getattr(self, field_name)
            data[field_name] = field_value
        return data

    @classmethod
    def from_dict(cls, data: dict[str, Any], **kwargs: Any) -> Self:
        """Creates/restores the context from a dictionary representation."""
        # NOTE: Subclasses can override this to handle extra fields.
        combined_data = {**data, **kwargs}
        return cls(**combined_data)


@dataclass
class SessionContext(BaseContext):
    """
    Execution context for a session.

    Attributes:
        plugin_manager: Pluggy plugin manager for the session.
        _coordinator: Session reporting and notification routing.
        session_id: Unique identifier for this session.
        backend: Default backend for submissions, or `None` when inheriting from settings.
        cache_store: Default cache store to use for tasks, or `None` when inheriting from settings.
        settings: Settings snapshot for the session.
        timestamp: Unix timestamp when the context was created.
    """

    __var__ = ContextVar("session_context", default=None)

    plugin_manager: PluginManager
    _coordinator: Coordinator = field(repr=False)
    session_id: UUID = field(default_factory=uuid4)
    backend: str | None = None
    cache_store: CacheStore | None = None
    settings: DagliteSettings = field(default_factory=lambda: DagliteSettings())
    timestamp: float = field(default_factory=time.time)

    @property
    def _transport(self) -> Transport:
        """Return the session transport shared by local and process producers."""
        return self._coordinator.transport

    @property
    def _task_publisher(self) -> TaskPublisher | None:
        """Return the active destination for local task events."""
        return self._coordinator.publisher


@dataclass
class TaskContext(BaseContext):
    """
    Execution context for a task.

    Attributes:
        metadata: Metadata for the current task.
        cache_store: A cache store override for this task, or `None` to inherit from the session.
        timestamp: Unix timestamp when the context was created.
    """

    __var__ = ContextVar("task_context", default=None)

    metadata: TaskMetadata
    cache_store: CacheStore | None = None
    timestamp: float = field(default_factory=time.time)


@dataclass
class SubmitContext(BaseContext):
    """
    Per-submission dynamic execution context (e.g. map index).

    Attributes:
        map_index: Index of the current map iteration, or `None` if not inside a map.
        backend: Backend executing the submission, including an explicit map override.
    """

    __var__ = ContextVar("submit_dynamic_context", default=None)

    map_index: int | None = None
    backend: str | None = None


@dataclass
class BackendContext(SerializableContext):
    """
    Execution context for coordinating task submission to a backend.

    This context is used to pass information to worker processes when a task is submitted to
    a backend. It contains both session-level and task-level information, so that the worker
    can reconstruct the necessary infrastructure to execute the task.

    Attributes:
        backend: Name of the active backend.
        plugin_manager: Pluggy plugin manager for the session, or `None` outside a session.
        _task_publisher: Process workers supply their own destination instead of serializing
            the coordinator.
        cache_store: A cache store override for this task, or `None` to inherit from the session.
    """

    __var__ = ContextVar("submit_context", default=None)

    backend: str | None = None
    plugin_manager: PluginManager | None = None
    _task_publisher: TaskPublisher | None = field(default=None, repr=False)
    cache_store: CacheStore | None = None

    @classmethod
    def from_session(cls, backend: str | None = None) -> Self:
        """Creates a `BackendContext` from the active session context."""
        session = SessionContext.get()
        return cls(
            backend=backend,
            cache_store=session.cache_store if session else None,
            _task_publisher=session._task_publisher if session else None,
            plugin_manager=session.plugin_manager if session else None,
        )

    @override
    def to_dict(self) -> dict[str, Any]:
        from daglite.plugins.manager import serialize_plugin_manager

        def _store_path(store: Any) -> str | None:
            path = getattr(store, "base_path", None)
            if isinstance(path, str) and path:
                return path

            driver = getattr(store, "_driver", None)
            driver_path = getattr(driver, "base_path", None)
            if isinstance(driver_path, str) and driver_path:
                return driver_path

            return None

        data = super().to_dict()

        # Dehydrate the plugin manager to a serialized representation.
        if self.plugin_manager is not None:
            data["plugin_manager"] = serialize_plugin_manager(self.plugin_manager)

        # Serialize the cache store as a path string.
        if self.cache_store is not None:
            data["cache_store"] = _store_path(self.cache_store)

        return data

    @override
    @classmethod
    def from_dict(cls, data: dict[str, Any], **kwargs: Any) -> Self:
        from daglite.cache.store import CacheStore as _CacheStore
        from daglite.plugins.manager import deserialize_plugin_manager

        # Rehydrate the plugin manager from serialized representation.
        if "plugin_manager" in data and isinstance(data["plugin_manager"], dict):
            data["plugin_manager"] = deserialize_plugin_manager(data["plugin_manager"])

        # Rehydrate the cache store from its path.
        if isinstance(data.get("cache_store"), str):
            data["cache_store"] = _CacheStore(data["cache_store"])

        return super().from_dict(data, **kwargs)
