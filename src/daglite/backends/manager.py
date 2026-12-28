"""Backend manager — resolves backend names to `Backend` instances."""

from __future__ import annotations

import atexit
import logging
import threading
from contextvars import ContextVar
from contextvars import Token
from typing import TYPE_CHECKING, ClassVar

from daglite.backends.base import Backend

if TYPE_CHECKING:
    from daglite._context import SessionContext
    from daglite.settings import DagliteSettings

logger = logging.getLogger(__name__)


class BackendManager:
    """
    Resolves backend names to `Backend` instances and manages their lifecycle.

    Backends are created lazily on the first `get()` call for a given name and
    reused for subsequent calls within the same manager.

    Two modes of operation:

    1. **Session-scoped** — created by `session()` and activated via `activate()`.
       Stopped and deactivated when the session exits.
    2. **Global singleton** — created on first use outside a session, lives until interpreter
       shutdown (cleaned up via `atexit`).
    """

    _global: ClassVar[BackendManager | None] = None
    _global_lock: ClassVar[threading.Lock] = threading.Lock()
    _active: ClassVar[ContextVar[BackendManager | None]] = ContextVar(
        "_active_backend_manager", default=None
    )

    def __init__(self, session: SessionContext | None, settings: DagliteSettings) -> None:
        from daglite.backends.local import InlineBackend
        from daglite.backends.local import ProcessBackend
        from daglite.backends.local import ThreadBackend

        self._session = session
        self._settings = settings
        self._lock = threading.RLock()
        self._closed = False
        self._shutdown: tuple[int, threading.Event] | None = None
        self._backends: dict[str, Backend] = {}
        self._backend_types: dict[str, type[Backend]] = {
            "inline": InlineBackend,
            "sequential": InlineBackend,
            "synchronous": InlineBackend,
            "threading": ThreadBackend,
            "thread": ThreadBackend,
            "threads": ThreadBackend,
            "multiprocessing": ProcessBackend,
            "processes": ProcessBackend,
            "process": ProcessBackend,
        }

    # region Singleton

    @classmethod
    def get_active(cls) -> BackendManager:
        """
        Return the session-scoped manager if active, else the global singleton.

        The session-scoped manager is set via `activate()` and cleared via
        `deactivate()`.  The global singleton is created on first use and
        cleaned up at interpreter shutdown.
        """
        mgr = cls._active.get()
        if mgr is not None:
            return mgr
        return cls._get_global()

    def activate(self) -> Token[BackendManager | None]:
        """Push this manager as the active one for the current context."""
        return self._active.set(self)

    def deactivate(self, token: Token[BackendManager | None]) -> None:
        """Close this manager, stop its backends, and restore the previous manager."""
        try:
            self.close()
        finally:
            self._active.reset(token)

    def close(self) -> None:
        """Close submissions and wait for owned backends to stop."""
        self._stop_backends(closing=True)

    @classmethod
    def _get_global(cls) -> BackendManager:
        """Lazily create the global singleton with `atexit` cleanup."""
        if cls._global is None:
            with cls._global_lock:
                if cls._global is None:  # pragma: no branch - race guard
                    from daglite.settings import get_global_settings

                    cls._global = BackendManager(session=None, settings=get_global_settings())
                    atexit.register(cls._shutdown_global)
        return cls._global

    @classmethod
    def _shutdown_global(cls) -> None:  # pragma: no cover - atexit handler
        """Called at interpreter exit to stop global backends."""
        if cls._global is not None:
            try:
                cls._global.stop()
            except Exception:
                logger.exception("Failed to stop global backend manager at shutdown")
            cls._global = None

    # region Public API

    def get(self, backend_name: str | None = None) -> Backend:
        """
        Get or create a backend instance by name.

        Args:
            backend_name: Name of the backend. Falls back to the settings default
                when *None*.

        Returns:
            A started `Backend` instance.

        Raises:
            BackendError: If the name is not recognized or the manager is shutting down.
        """
        from daglite.exceptions import BackendError

        if not backend_name:
            backend_name = self._session.backend if self._session else self._settings.backend

        # At this point a backend name must be resolved from session or settings.
        assert backend_name is not None

        with self._lock:
            if self._closed or self._shutdown is not None:
                raise BackendError("Backend manager is stopping or closed.")

            if backend_name not in self._backends:
                try:
                    backend_class = self._backend_types[backend_name]
                except KeyError:
                    raise BackendError(
                        f"Unknown backend '{backend_name}'; "
                        f"available: {sorted(self._backend_types)}"
                    ) from None

                backend_instance = backend_class()
                backend_instance.start(self._session)
                self._backends[backend_name] = backend_instance

            return self._backends[backend_name]

    def register(self, name: str, backend_class: type[Backend]) -> None:
        """
        Register a custom backend class under *name*.

        This allows third-party backends (Dask, Ray, etc.) to be used via
        `map_tasks(task, items, backend="my_custom_backend")`.

        Args:
            name: Backend name (used in `map_tasks(backend=...)`.
            backend_class: A `Backend` subclass.
        """
        with self._lock:
            self._backend_types[name] = backend_class

    def stop(self) -> None:
        """
        Attempt to stop every backend, then raise the first shutdown error, if any.

        If another call is already stopping the backends, return immediately.
        """
        self._stop_backends(closing=False)

    def _stop_backends(self, *, closing: bool) -> None:
        """Stop the backends or, for session teardown, wait for an existing shutdown."""
        # A backend can be waiting for this very callback to finish draining its queue.
        if self._session is not None:
            self._session._coordinator.check_can_wait()

        caller = threading.get_ident()
        with self._lock:
            if closing:
                self._closed = True
            if self._shutdown is None:
                owner, finished = caller, threading.Event()
                self._shutdown = owner, finished
                backends = self._backends
                self._backends = {}
            else:
                owner, finished = self._shutdown
                backends = None

        if backends is None:
            # Only the session owner waits. A recursive call cannot wait for itself.
            if closing and owner != caller:
                finished.wait()
            return

        # A backend may wait for a worker that also calls get(). Leave the lock
        # free so that the worker can see that shutdown has started.
        first_error: BaseException | None = None
        try:
            for name, backend in backends.items():
                try:
                    backend.stop()
                except BaseException as exc:
                    if first_error is None:
                        first_error = exc
                    else:
                        logger.exception("Failed to stop backend %r", name)

            if first_error is not None:
                raise first_error
        finally:
            with self._lock:
                self._shutdown = None
                finished.set()
