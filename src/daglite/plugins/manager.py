"""Utility functions to manage the project-wide hook configuration."""

import importlib
import logging
import pickle
from collections.abc import Mapping
from inspect import isclass
from inspect import signature
from typing import Any, TypedDict

from pluggy import PluginManager
from pluggy import PluginValidationError

from daglite.plugins._decorators import reject_reporter
from daglite.plugins._dispatcher import build_event_manager
from daglite.plugins._worker import WorkerPluginError
from daglite.plugins.base import SerializablePlugin
from daglite.plugins.base import WorkerPluginProvider
from daglite.plugins.base import isinstance_serializable_plugin
from daglite.plugins.base import issubclass_serializable_plugin

from .hooks.markers import HOOK_NAMESPACE

logger = logging.getLogger(__name__)


class _DaglitePluginManager(PluginManager):
    def __init__(self) -> None:
        super().__init__(HOOK_NAMESPACE)
        self.worker_plugins: dict[str, SerializablePlugin] = {}
        self.task_hooks: PluginManager | None = None

    def register(self, plugin: object, name: str | None = None) -> str | None:
        """Reject obsolete plugin APIs before Pluggy stores the registration."""
        label = name or type(plugin).__qualname__
        if callable(getattr(plugin, "register_event_handlers", None)):
            raise TypeError(
                f"Plugin {label!r} defines register_event_handlers(), which was removed. "
                "Use @event.task or @event.catalog on the coordinator. "
                "Custom event topics are no longer supported."
            )

        # Pluggy validates only required positional arguments against the spec.
        for attr in dir(plugin):
            if self.parse_hookimpl_opts(plugin, attr) is not None:
                parameters = signature(getattr(plugin, attr)).parameters
                reject_reporter(f"Plugin {label!r} hook {attr!r}", parameters)
        return super().register(plugin, name=name)


class _WorkerPluginConfig(TypedDict):
    class_path: str
    config: dict[str, Any]


# region Public API


def register_plugins(*plugins: object, **named_plugins: object) -> None:
    """
    Register global plugin defaults for subsequent sessions.

    Args:
        plugins: Plugin instances. Daglite generates a distinct name for each instance.
        named_plugins: Plugin instances registered under the supplied keyword names.
    """
    manager = _get_global_plugin_manager()
    for plugin in plugins:
        _register_plugin(manager, plugin)
    for name, plugin in named_plugins.items():
        _register_plugin(manager, plugin, name=name)


def has_plugin(*plugin_types: type) -> bool:
    """
    Return True if at least one registered global plugin is an instance of any of the
    given types.

    Hookspec classes are excluded — only plugin *instances* are checked.  Uses
    `isinstance`, so subclasses match: checking for `LifecycleLoggingPlugin`
    also detects a registered `RichLifecycleLoggingPlugin`.

    Args:
        plugin_types: One or more types to check against.

    Returns:
        True if a matching plugin instance is registered, False otherwise.
    """
    manager = _get_global_plugin_manager()
    return any(isinstance(plugin, plugin_types) for plugin in manager.get_plugins())


# region Internal API


def _register_plugin(manager: PluginManager, plugin: object, *, name: str | None = None) -> None:
    if plugin is None or isclass(plugin):
        raise TypeError(
            "daglite expects plugins to be registered as instances. "
            "Have you forgotten the `()` when registering a plugin class?"
        )

    existing = manager.get_name(plugin)
    if name is None:
        if existing is not None:
            return
        base = type(plugin).__qualname__
        name = base
        suffix = 2
        while manager.has_plugin(name):
            name = f"{base}-{suffix}"
            suffix += 1
    elif not isinstance(name, str) or not name.strip():
        raise ValueError("Plugin registration requires a non-empty name.")

    if name != existing:
        # Invalid defaults would otherwise break every subsequent session.
        if manager is _PLUGIN_MANAGER:
            build_event_manager([(name, plugin)])
        try:
            manager.register(plugin, name=name)
        except PluginValidationError:
            # Pluggy stores the registration before validating the methods.
            manager.unregister(name=name)
            raise


def build_plugin_manager(plugins: object | None) -> PluginManager:
    """Create session managers for coordinator observers and local task hooks."""
    manager = _create_plugin_manager()
    for name, plugin in _get_global_plugin_manager().list_name_plugin():
        if plugin is not None:
            manager.register(plugin, name=name)

    if isinstance(plugins, Mapping):
        for name, plugin in plugins.items():
            _register_plugin(manager, plugin, name=name)
    elif isinstance(plugins, list):
        for plugin in plugins:
            _register_plugin(manager, plugin)
    elif plugins is not None:
        _register_plugin(manager, plugins)

    task_hooks = _create_plugin_manager()
    for name, plugin in manager.list_name_plugin():
        assert plugin is not None
        task_plugin = plugin
        if isinstance(plugin, WorkerPluginProvider):
            try:
                task_plugin = plugin.create_worker_plugin()
            except Exception as exc:
                raise WorkerPluginError(
                    f"Could not create task component for plugin {name!r}: {exc}"
                ) from exc
            if isclass(task_plugin) or not isinstance_serializable_plugin(task_plugin):
                raise TypeError(
                    f"Task component for plugin {name!r} must implement "
                    "to_config() and from_config()."
                )
            manager.worker_plugins[name] = task_plugin
        task_hooks.register(task_plugin, name=name)

    manager.task_hooks = task_hooks
    return manager


def task_plugin_manager(manager: PluginManager) -> PluginManager:
    """Resolve local task hooks while preserving managers already built in a worker."""
    if isinstance(manager, _DaglitePluginManager) and manager.task_hooks is not None:
        return manager.task_hooks
    return manager


def serialize_plugin_manager(
    plugin_manager: PluginManager,
) -> dict[str, _WorkerPluginConfig]:
    """Capture author-supplied task components under their registration names."""
    configs: dict[str, _WorkerPluginConfig] = {}
    if not isinstance(plugin_manager, _DaglitePluginManager):
        return configs

    from .hooks.specs import WorkerSideNodeSpecs

    node_hooks = vars(WorkerSideNodeSpecs)
    for name, plugin in plugin_manager.list_name_plugin():
        if plugin is None or name in plugin_manager.worker_plugins:
            continue
        if any(hook.name in node_hooks for hook in plugin_manager.get_hookcallers(plugin) or ()):
            raise TypeError(
                f"Plugin {name!r} defines task hooks but has no process worker component. "
                "The plugin must implement create_worker_plugin()."
            )

    for name, plugin in plugin_manager.worker_plugins.items():
        cls = type(plugin)
        class_path = f"{cls.__module__}.{cls.__qualname__}"
        if _resolve_class_from_path(class_path) is not cls:
            raise TypeError(f"Worker plugin {name!r} must have an importable class: {class_path}")
        try:
            config = plugin.to_config()
            if not isinstance(config, dict):
                raise TypeError("to_config() must return a dict.")
            pickle.dumps(config)
        except Exception as exc:
            raise TypeError(
                f"Could not serialize configuration for worker plugin {name!r}"
            ) from exc
        configs[name] = {"class_path": class_path, "config": config}
    return configs


def deserialize_plugin_manager(plugin_configs: dict[str, _WorkerPluginConfig]) -> PluginManager:
    """Rebuild worker plugins with fresh state under their original registration names."""
    manager = _create_plugin_manager()
    for name, entry in plugin_configs.items():
        class_path = entry["class_path"]
        plugin_class = _resolve_class_from_path(class_path)
        if not issubclass_serializable_plugin(plugin_class):
            raise WorkerPluginError(
                f"Could not import serializable worker plugin {name!r}: {class_path}"
            )
        try:
            plugin = plugin_class.from_config(entry["config"])
            if isclass(plugin) or not isinstance_serializable_plugin(plugin):
                raise TypeError("from_config() must return a serializable task component instance.")
            manager.register(plugin, name=name)
        except Exception as exc:
            raise WorkerPluginError(f"Could not initialize worker plugin {name!r}: {exc}") from exc
    return manager


def create_null_plugin_manager() -> PluginManager:
    """Create a PluginManager with no registered plugins."""
    return _create_plugin_manager()


def reset_global_plugin_manager() -> None:
    """
    Reset the global plugin manager to its initial (empty) state.

    This is intended for use in tests to ensure plugin state does not leak
    between test cases.  It should not be called in production code.
    """
    global _PLUGIN_MANAGER
    _PLUGIN_MANAGER = None


# region Helpers


def _get_global_plugin_manager() -> _DaglitePluginManager:
    """Recreate the global manager on the first use after a reset."""
    global _PLUGIN_MANAGER
    if _PLUGIN_MANAGER is None:
        _PLUGIN_MANAGER = _create_plugin_manager()
    return _PLUGIN_MANAGER


def _create_plugin_manager() -> _DaglitePluginManager:
    """Create a new PluginManager instance and register daglite's hook specs."""
    from .hooks.specs import SessionLifecycleSpecs
    from .hooks.specs import WorkerSideNodeSpecs

    manager = _DaglitePluginManager()
    manager.add_hookspecs(SessionLifecycleSpecs)
    manager.add_hookspecs(WorkerSideNodeSpecs)

    # Enable plugin hook tracing if configured
    from daglite.settings import get_global_settings

    settings = get_global_settings()
    if settings.enable_plugin_tracing:
        manager.trace.root.setwriter(logger.debug)
        manager.enable_tracing()

    return manager


_PLUGIN_MANAGER: _DaglitePluginManager | None = _create_plugin_manager()


def _resolve_class_from_path(path: str) -> type[Any] | None:
    """Resolve a dotted import path to a class/type object."""
    parts = path.split(".")

    for i in range(len(parts) - 1, 0, -1):
        module_name = ".".join(parts[:i])
        attr_parts = parts[i:]
        try:
            module = importlib.import_module(module_name)
        except Exception:
            continue

        obj: Any = module
        try:
            for attr in attr_parts:
                obj = getattr(obj, attr)
            if isinstance(obj, type):  # pragma: no branch
                return obj
        except AttributeError:  # pragma: no cover
            continue

    return None
