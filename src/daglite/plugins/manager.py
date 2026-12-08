"""Utility functions to manage the project-wide hook configuration."""

import importlib
import logging
import pickle
from inspect import isclass
from typing import Any, TypedDict

from pluggy import PluginManager

from daglite.plugins.base import PluginRegistration
from daglite.plugins.base import SerializablePlugin
from daglite.plugins.base import isinstance_event_handler_plugin
from daglite.plugins.base import isinstance_serializable_plugin
from daglite.plugins.base import issubclass_serializable_plugin
from daglite.plugins.events import EventRegistry

from .hooks.markers import HOOK_NAMESPACE

logger = logging.getLogger(__name__)


class _DaglitePluginManager(PluginManager):
    def __init__(self) -> None:
        super().__init__(HOOK_NAMESPACE)
        self.worker_plugins: dict[str, SerializablePlugin] = {}


class _WorkerPluginConfig(TypedDict):
    class_path: str
    config: dict[str, Any]


_PLUGIN_MANAGER: _DaglitePluginManager | None = None


# region Public API


def register_plugins(*plugins: object) -> None:
    """
    Register global plugin defaults for subsequent sessions.

    Plain plugin instances run in the coordinator process. Use a named
    `PluginRegistration` with worker placement for process workers.

    Args:
        plugins: Plugin instances or explicit registrations.
    """
    manager = _get_global_plugin_manager()
    for plugin in plugins:
        _register_plugin(manager, plugin)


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
    return any(
        isinstance(p, plugin_types)
        for p in (*manager.get_plugins(), *manager.worker_plugins.values())
    )


# region Internal API


def _register_plugin(manager: _DaglitePluginManager, registration: object) -> None:
    if isinstance(registration, PluginRegistration):
        name = registration.name
        plugin = registration.plugin
        placement = registration.placement
    else:
        plugin = registration
        name = manager.get_canonical_name(plugin)
        placement = "coordinator"

    if isclass(plugin):
        raise TypeError(
            "daglite expects plugins to be registered as instances. "
            "Have you forgotten the `()` when registering a plugin class?"
        )

    if not isinstance(registration, PluginRegistration) and manager.is_registered(plugin):
        return

    if name in manager.worker_plugins:
        if placement == "worker" and manager.worker_plugins[name] is plugin:
            return
        raise ValueError(f"Plugin name {name!r} is already registered.")

    if placement == "worker":
        if manager.has_plugin(name):
            raise ValueError(f"Plugin name {name!r} is already registered.")
        if not isinstance_serializable_plugin(plugin):
            raise TypeError(f"Worker plugin {name!r} must implement to_config() and from_config().")
        manager.worker_plugins[name] = plugin
    elif manager.get_name(plugin) != name:
        manager.register(plugin, name=name)


def build_plugin_manager(plugins: list[object], registry: EventRegistry) -> PluginManager:
    """Create a session plugin manager and register its coordinator callbacks."""
    manager = _create_plugin_manager()
    global_manager = _get_global_plugin_manager()
    for name, plugin in global_manager.list_name_plugin():
        if plugin is not None:
            manager.register(plugin, name=name)
    manager.worker_plugins.update(global_manager.worker_plugins)

    for plugin in plugins:
        _register_plugin(manager, plugin)

    for _, plugin in manager.list_name_plugin():
        if isinstance_event_handler_plugin(plugin):
            plugin.register_event_handlers(registry)
    return manager


def serialize_plugin_manager(
    plugin_manager: PluginManager,
) -> dict[str, _WorkerPluginConfig]:
    """Capture the configuration of explicitly placed worker plugins by registration name."""
    configs: dict[str, _WorkerPluginConfig] = {}
    if not isinstance(plugin_manager, _DaglitePluginManager):
        return configs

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
            raise TypeError(f"Could not import serializable worker plugin {name!r}: {class_path}")
        try:
            plugin = plugin_class.from_config(entry["config"])
        except Exception as exc:
            raise RuntimeError(f"Could not initialize worker plugin {name!r}") from exc
        manager.register(plugin, name=name)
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


def _initialize_plugin_system() -> _DaglitePluginManager:
    """Initializes hooks for the daglite library."""
    manager = _create_plugin_manager()
    global _PLUGIN_MANAGER
    _PLUGIN_MANAGER = manager
    return manager


def _get_global_plugin_manager() -> _DaglitePluginManager:
    """Returns initialized global plugin manager or raises an exception."""
    plugin_manager = _PLUGIN_MANAGER
    plugin_manager = _initialize_plugin_system() if plugin_manager is None else plugin_manager
    return plugin_manager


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
