"""Plugin registration, configuration and reconstruction tests."""

import logging
from collections.abc import Iterator
from uuid import uuid4

import pytest

from daglite.plugins.hooks.markers import hook_impl
from daglite.plugins.manager import build_plugin_manager
from daglite.plugins.manager import create_null_plugin_manager
from daglite.plugins.manager import deserialize_plugin_manager
from daglite.plugins.manager import has_plugin
from daglite.plugins.manager import register_plugins
from daglite.plugins.manager import reset_global_plugin_manager
from daglite.plugins.manager import serialize_plugin_manager
from daglite.settings import DagliteSettings
from daglite.settings import get_global_settings
from daglite.settings import set_global_settings
from tests.examples.plugins import CounterPlugin
from tests.examples.plugins import PluginWithTaskHooks
from tests.examples.plugins import SerializablePlugin


@pytest.fixture(autouse=True)
def _clean_globals() -> Iterator[None]:
    reset_global_plugin_manager()
    yield
    reset_global_plugin_manager()


class TestPluginSystem:
    def test_session_manager_dispatches_registered_hooks(self) -> None:
        counter = CounterPlugin()
        register_plugins(counter)
        manager = build_plugin_manager(None)
        manager.hook.before_session_start(session_id=uuid4())
        assert counter.before_session_count == 1

    def test_reset_is_idempotent(self) -> None:
        register_plugins(CounterPlugin())
        reset_global_plugin_manager()
        reset_global_plugin_manager()
        assert not has_plugin(CounterPlugin)
        register_plugins(CounterPlugin())
        assert has_plugin(CounterPlugin)

    def test_sessions_inherit_the_same_global_plugin(self) -> None:
        counter = CounterPlugin()
        register_plugins(counter=counter)
        first = build_plugin_manager(None)
        second = build_plugin_manager(None)
        assert first.get_plugin("counter") is second.get_plugin("counter") is counter

    def test_register_hooks_validation(self) -> None:
        with pytest.raises(
            TypeError, match="daglite expects plugins to be registered as instances"
        ):
            register_plugins(CounterPlugin)

    def test_register_hooks_prevents_duplicates(self) -> None:
        counter = CounterPlugin()
        register_plugins(counter)
        register_plugins(counter)
        manager = build_plugin_manager(None)
        assert manager.list_name_plugin() == [("CounterPlugin", counter)]

    def test_create_plugin_manager_with_tracing_enabled(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        previous = get_global_settings()
        try:
            set_global_settings(DagliteSettings(enable_plugin_tracing=True))
            manager = create_null_plugin_manager()
        finally:
            set_global_settings(previous)

        with caplog.at_level(logging.DEBUG, logger="daglite.plugins.manager"):
            manager.hook.before_session_start(session_id=uuid4())
        assert "before_session_start" in caplog.text


class TestRemovedPluginAPIs:
    def test_old_registration_is_rejected_without_calling_it(self) -> None:
        class Legacy(SerializablePlugin):
            def register_event_handlers(self, registry):
                pytest.fail("Legacy registration must not run")

        message = r"audit.*register_event_handlers.*@event.task.*@event.catalog"
        with pytest.raises(TypeError, match=message):
            register_plugins(audit=Legacy())
        with pytest.raises(TypeError, match=message):
            build_plugin_manager({"audit": Legacy()})
        with pytest.raises(TypeError, match=message):
            build_plugin_manager({"audit": PluginWithTaskHooks(Legacy())})
        register_plugins(audit=CounterPlugin())

    @pytest.mark.parametrize(
        "method",
        [
            lambda self, reporter: None,
            lambda self, reporter=None: None,
            lambda self, *, reporter: None,
            lambda self, *, reporter=None: None,
        ],
        ids=["required", "optional", "keyword-only", "optional-keyword-only"],
    )
    def test_legacy_marker_rejects_reporter_on_marked_methods_only(self, method) -> None:
        class Legacy(SerializablePlugin):
            observe = hook_impl(specname="before_node_execute")(method)

        class Replacement(CounterPlugin):
            def helper(self, reporter):
                pass

        message = r"audit.*observe.*reporter.*@event.task"
        with pytest.raises(TypeError, match=message):
            register_plugins(audit=Legacy())
        with pytest.raises(TypeError, match=message):
            build_plugin_manager({"audit": Legacy()})
        with pytest.raises(TypeError, match=message):
            build_plugin_manager({"audit": PluginWithTaskHooks(Legacy())})
        replacement = Replacement()
        register_plugins(audit=replacement)
        assert build_plugin_manager(None).get_plugin("audit") is replacement

    def test_reconstructed_worker_hooks_are_also_checked(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        manager = build_plugin_manager({"audit": PluginWithTaskHooks(SerializablePlugin())})
        config = serialize_plugin_manager(manager)

        @hook_impl
        def before_node_execute(self, metadata, reporter=None):
            pass

        monkeypatch.setattr(SerializablePlugin, "before_node_execute", before_node_execute)
        with pytest.raises(RuntimeError, match=r"audit.*reporter.*@event.task"):
            deserialize_plugin_manager(config)


class TestPluginPlacement:
    def test_coordinator_plugins_stay_in_session(self) -> None:
        plugin = object()
        register_plugins(local=plugin)
        manager = build_plugin_manager([])
        assert manager.get_plugin("local") is plugin
        assert serialize_plugin_manager(manager) == {}

    def test_global_and_session_worker_names_survive_reconstruction(self) -> None:
        first = SerializablePlugin(threshold=0.6, name="first")
        second = SerializablePlugin(threshold=0.8, name="second")
        first.call_count = 12
        register_plugins(global_audit=PluginWithTaskHooks(first))
        manager = build_plugin_manager({"session_audit": PluginWithTaskHooks(second)})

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
        assert list(serialize_plugin_manager(build_plugin_manager([]))) == ["global_audit"]

    def test_unnamed_instances_get_distinct_registration_names(self) -> None:
        register_plugins(
            PluginWithTaskHooks(SerializablePlugin(name="first")),
            PluginWithTaskHooks(SerializablePlugin(name="second")),
        )
        restored = deserialize_plugin_manager(serialize_plugin_manager(build_plugin_manager([])))
        assert {name for name, _ in restored.list_name_plugin()} == {
            "PluginWithTaskHooks",
            "PluginWithTaskHooks-2",
        }

    def test_names_cannot_be_reused(self) -> None:
        register_plugins(audit=CounterPlugin())
        with pytest.raises(ValueError, match="Plugin name already registered: audit"):
            build_plugin_manager({"audit": PluginWithTaskHooks(SerializablePlugin())})

    def test_plain_task_hooks_are_rejected_before_a_process_runs(self) -> None:
        register_plugins(audit=SerializablePlugin())
        manager = build_plugin_manager([])
        with pytest.raises(TypeError, match="Plugin 'audit' defines task hooks"):
            serialize_plugin_manager(manager)

    def test_worker_component_requires_configuration_methods(self) -> None:
        class BrokenAuthor:
            def create_worker_plugin(self) -> object:
                return object()

        with pytest.raises(TypeError, match="Task component for plugin 'audit' must implement"):
            build_plugin_manager({"audit": BrokenAuthor()})

    def test_local_worker_class_fails_before_pool_start(self) -> None:
        class LocalPlugin(SerializablePlugin):
            pass

        register_plugins(local=PluginWithTaskHooks(LocalPlugin()))
        with pytest.raises(TypeError, match="Worker plugin 'local' must have an importable class"):
            serialize_plugin_manager(build_plugin_manager([]))

    def test_worker_configuration_must_be_serializable(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        plugin = SerializablePlugin()
        monkeypatch.setattr(plugin, "to_config", lambda: {"callback": lambda: None})
        register_plugins(audit=PluginWithTaskHooks(plugin))
        with pytest.raises(
            TypeError, match="Could not serialize configuration for worker plugin 'audit'"
        ):
            serialize_plugin_manager(build_plugin_manager([]))

    def test_unknown_worker_class_fails_with_registration_name(self) -> None:
        with pytest.raises(
            RuntimeError, match="Could not import serializable worker plugin 'audit'"
        ):
            deserialize_plugin_manager(
                {"audit": {"class_path": "nonexistent.module.ClassName", "config": {}}}
            )
