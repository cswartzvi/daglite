"""Unit tests for daglite settings configuration."""

import pytest

from daglite.settings import DagliteSettings
from daglite.settings import get_global_settings
from daglite.settings import set_global_settings


class TestDagliteSettings:
    """Test DagliteSettings dataclass."""

    def test_default_settings_has_values(self) -> None:
        """Default settings have non-None computed values."""
        settings = DagliteSettings()
        assert settings.max_backend_threads > 0
        assert settings.max_parallel_processes > 0

    def test_settings_immutable(self) -> None:
        """Settings are frozen (immutable)."""
        settings = DagliteSettings()
        with pytest.raises(Exception):  # FrozenInstanceError in dataclasses
            settings.max_backend_threads = 100  # type: ignore


class TestGlobalSettings:
    """Test global settings management."""

    def test_get_global_settings_returns_default(self) -> None:
        """get_global_settings returns default instance if not set."""
        # Note: This test assumes no prior set_global_settings call
        # In practice, settings persist across tests due to global state
        settings = get_global_settings()
        assert isinstance(settings, DagliteSettings)

    def test_set_and_get_global_settings(self) -> None:
        """set_global_settings persists settings that can be retrieved."""
        custom = DagliteSettings(max_backend_threads=42, enable_plugin_tracing=True)
        set_global_settings(custom)

        settings1 = get_global_settings()
        settings2 = get_global_settings()

        assert settings1 is settings2  # Same instance
        assert settings1.max_backend_threads == 42
        assert settings1.enable_plugin_tracing is True

        # Clean up
        set_global_settings(DagliteSettings())


class TestSettingsEnvironmentVariables:
    """Test settings from environment variables."""

    @pytest.mark.parametrize("value", ["1", "true", "TRUE", "yes", "YES"])
    def test_plugin_tracing_enabled(self, monkeypatch: pytest.MonkeyPatch, value: str) -> None:
        monkeypatch.setenv("DAGLITE_TRACE_HOOKS", value)
        assert DagliteSettings().enable_plugin_tracing is True

    @pytest.mark.parametrize("value", ["0", "false", "no"])
    def test_plugin_tracing_disabled(self, monkeypatch: pytest.MonkeyPatch, value: str) -> None:
        monkeypatch.setenv("DAGLITE_TRACE_HOOKS", value)
        assert DagliteSettings().enable_plugin_tracing is False

    def test_plugin_tracing_default(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.delenv("DAGLITE_TRACE_HOOKS", raising=False)
        assert DagliteSettings().enable_plugin_tracing is False

    def test_settings_persist_across_calls(self) -> None:
        """Global settings persist across multiple get_global_settings calls."""

        custom_settings = DagliteSettings(max_backend_threads=24)
        set_global_settings(custom_settings)

        settings1 = get_global_settings()
        settings2 = get_global_settings()

        assert settings1.max_backend_threads == 24
        assert settings2.max_backend_threads == 24
        assert settings1 is settings2  # Same instance

        # Cleanup
        set_global_settings(DagliteSettings())
