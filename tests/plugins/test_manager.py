"""
Unit tests for plugin manager functionality.

These tests verify the plugin manager's registration, serialization, and utility functions.

For execution-level plugin integration tests, see tests/integration/test_plugins.py.
"""

import pytest

from daglite.plugins.events import EventRegistry
from daglite.plugins.manager import _create_plugin_manager
from daglite.plugins.manager import _get_global_plugin_manager
from daglite.plugins.manager import _initialize_plugin_system
from daglite.plugins.manager import build_plugin_manager
from daglite.plugins.manager import deserialize_plugin_manager
from daglite.plugins.manager import register_plugins
from daglite.plugins.manager import serialize_plugin_manager
from tests.examples.plugins import CounterPlugin
from tests.examples.plugins import PluginWithTaskHooks
from tests.examples.plugins import SerializablePlugin


class TestPluginSystem:
    """Test basic plugin system functionality."""

    def test_hooks_initialize_on_import(self) -> None:
        """Hook manager is initialized when daglite is imported."""
        hook_manager = _get_global_plugin_manager()

        assert hook_manager is not None
        assert hook_manager.project_name == "daglite"


class TestHookManagerFunctions:
    """Test hook manager utility functions."""

    def test_initialize_hooks_idempotent(self) -> None:
        """initialize_hooks can be called multiple times safely."""
        # Already called on import, but should be safe to call again
        _initialize_plugin_system()
        _initialize_plugin_system()

        # Manager should still be accessible
        manager = _get_global_plugin_manager()
        assert manager is not None

    def test_get_hook_manager_returns_same_instance(self) -> None:
        """get_hook_manager returns the same global instance."""
        manager1 = _get_global_plugin_manager()
        manager2 = _get_global_plugin_manager()
        assert manager1 is manager2

    def test_register_hooks_validation(self) -> None:
        """register_hooks validates that hooks are instances."""
        # Should raise TypeError when passing class instead of instance
        with pytest.raises(
            TypeError, match="daglite expects plugins to be registered as instances"
        ):
            register_plugins(CounterPlugin)  # Missing ()

    def test_register_hooks_prevents_duplicates(self) -> None:
        """register_hooks doesn't register the same instance twice."""
        counter = CounterPlugin()
        hook_manager = _get_global_plugin_manager()

        # Get initial plugin count
        initial_count = len(hook_manager.get_plugins())

        # Register twice
        register_plugins(counter)
        after_first_count = len(hook_manager.get_plugins())

        register_plugins(counter)  # Should be no-op
        after_second_count = len(hook_manager.get_plugins())

        # Should only increase by 1, not 2
        assert after_first_count == initial_count + 1
        assert after_second_count == after_first_count

        # Cleanup
        hook_manager.unregister(counter)

    def test_create_plugin_manager_with_tracing_enabled(self) -> None:
        """Test plugin manager creation with tracing enabled."""
        from daglite.settings import DagliteSettings
        from daglite.settings import set_global_settings

        # Enable tracing in global settings
        settings = DagliteSettings(enable_plugin_tracing=True)
        set_global_settings(settings)

        # Create new manager
        manager = _create_plugin_manager()

        # Verify tracing is enabled (manager should have trace enabled)
        # Note: We can't directly test if tracing is working without side effects,
        # but we can verify the manager was created successfully
        assert manager is not None
        assert manager.project_name == "daglite"

        # Clean up
        set_global_settings(DagliteSettings())


class TestPluginPlacement:
    @pytest.fixture(autouse=True)
    def _clean_globals(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr("daglite.plugins.manager._PLUGIN_MANAGER", None)

    def test_coordinator_plugins_stay_in_session(self) -> None:
        plugin = object()
        register_plugins(local=plugin)
        manager = build_plugin_manager([], EventRegistry())
        assert manager.get_plugin("local") is plugin
        assert serialize_plugin_manager(manager) == {}

    def test_global_and_session_worker_names_survive_reconstruction(self) -> None:
        first = SerializablePlugin(threshold=0.6, name="first")
        second = SerializablePlugin(threshold=0.8, name="second")
        first.call_count = 12
        register_plugins(global_audit=PluginWithTaskHooks(first))
        manager = build_plugin_manager(
            {"session_audit": PluginWithTaskHooks(second)}, EventRegistry()
        )

        assert all(isinstance(plugin, PluginWithTaskHooks) for plugin in manager.get_plugins())
        configs = serialize_plugin_manager(manager)
        assert list(configs) == ["global_audit", "session_audit"]
        restored = deserialize_plugin_manager(configs)
        restored_first = restored.get_plugin("global_audit")
        restored_second = restored.get_plugin("session_audit")
        assert isinstance(restored_first, SerializablePlugin)
        assert isinstance(restored_second, SerializablePlugin)
        assert (restored_first.threshold, restored_first.name, restored_first.call_count) == (
            0.6,
            "first",
            0,
        )
        assert (restored_second.threshold, restored_second.name, restored_second.call_count) == (
            0.8,
            "second",
            0,
        )
        assert restored_first is not first
        assert restored_second is not second
        assert list(serialize_plugin_manager(build_plugin_manager([], EventRegistry()))) == [
            "global_audit"
        ]

    def test_unnamed_instances_get_distinct_registration_names(self) -> None:
        register_plugins(
            PluginWithTaskHooks(SerializablePlugin(name="first")),
            PluginWithTaskHooks(SerializablePlugin(name="second")),
        )
        restored = deserialize_plugin_manager(
            serialize_plugin_manager(build_plugin_manager([], EventRegistry()))
        )
        assert {name for name, _ in restored.list_name_plugin()} == {
            "PluginWithTaskHooks",
            "PluginWithTaskHooks-2",
        }

    def test_names_cannot_be_reused(self) -> None:
        register_plugins(audit=CounterPlugin())
        with pytest.raises(ValueError, match="Plugin name already registered: audit"):
            build_plugin_manager(
                {"audit": PluginWithTaskHooks(SerializablePlugin())}, EventRegistry()
            )

    def test_plain_task_hooks_are_rejected_before_a_process_runs(self) -> None:
        register_plugins(audit=SerializablePlugin())
        manager = build_plugin_manager([], EventRegistry())
        with pytest.raises(TypeError, match="Plugin 'audit' defines task hooks"):
            serialize_plugin_manager(manager)

    def test_worker_component_requires_configuration_methods(self) -> None:
        class BrokenAuthor:
            def create_worker_plugin(self) -> object:
                return object()

        with pytest.raises(TypeError, match="Task component for plugin 'audit' must implement"):
            build_plugin_manager({"audit": BrokenAuthor()}, EventRegistry())

    def test_local_worker_class_fails_before_pool_start(self) -> None:
        class LocalPlugin(SerializablePlugin):
            pass

        register_plugins(local=PluginWithTaskHooks(LocalPlugin()))
        with pytest.raises(TypeError, match="Worker plugin 'local' must have an importable class"):
            serialize_plugin_manager(build_plugin_manager([], EventRegistry()))

    def test_worker_configuration_must_be_serializable(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        plugin = SerializablePlugin()
        monkeypatch.setattr(plugin, "to_config", lambda: {"callback": lambda: None})
        register_plugins(audit=PluginWithTaskHooks(plugin))
        with pytest.raises(
            TypeError, match="Could not serialize configuration for worker plugin 'audit'"
        ):
            serialize_plugin_manager(build_plugin_manager([], EventRegistry()))

    def test_unknown_worker_class_fails_with_registration_name(self) -> None:
        with pytest.raises(
            RuntimeError, match="Could not import serializable worker plugin 'audit'"
        ):
            deserialize_plugin_manager(
                {"audit": {"class_path": "nonexistent.module.ClassName", "config": {}}}
            )
