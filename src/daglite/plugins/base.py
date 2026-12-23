"""Interfaces for Daglite plugins."""

from typing import Any, Protocol, runtime_checkable

from typing_extensions import TypeIs


@runtime_checkable
class SerializablePlugin(Protocol):
    """
    Plugin that can be serialized for cross-process execution.

    A task-side component implements this protocol so each process worker can
    reconstruct a fresh instance from configuration.

    Example:
    >>> class MyPlugin:
    ...     def __init__(self, threshold=0.5):
    ...         self.threshold = threshold
    ...         self.stats = {}  # Not serialized
    ...
    ...     def to_config(self):
    ...         return {"threshold": self.threshold}
    ...
    ...     @classmethod
    ...     def from_config(cls, config):
    ...         return cls(**config)
    """

    def to_config(self) -> dict[str, Any]:
        """
        Serialize plugin state to config dict.

        Should return only serializable constructor arguments, not runtime state.

        Returns:
            Serializable config dict
        """
        ...

    @classmethod
    def from_config(cls, config: dict[str, Any]) -> "SerializablePlugin":
        """
        Reconstruct plugin from config dict.

        Args:
            config: Config dict from to_config()

        Returns:
            New plugin instance
        """
        ...


@runtime_checkable
class WorkerPluginProvider(Protocol):
    """Supply the task-side hooks for a plugin registered by the application."""

    def create_worker_plugin(self) -> SerializablePlugin:
        """Build a component for local tasks and capture its process worker configuration."""
        ...


def isinstance_serializable_plugin(obj: Any) -> TypeIs[SerializablePlugin]:  # pragma: no cover
    """Type narrowing check for SerializablePlugin protocol."""
    return isinstance(obj, SerializablePlugin)


def issubclass_serializable_plugin(
    cls: Any,
) -> TypeIs[type[SerializablePlugin]]:  # pragma: no cover
    """Type narrowing check for SerializablePlugin protocol on classes."""
    return (
        isinstance(cls, type)
        and issubclass(cls, SerializablePlugin)
        and callable(getattr(cls, "from_config", None))
    )
