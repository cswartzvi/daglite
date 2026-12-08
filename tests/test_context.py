"""Unit tests for BackendContext serialization round-trip and JSON safety."""

from __future__ import annotations

import json
from typing import Any, cast

import pytest

from daglite._context import BackendContext
from daglite._context import SubmitContext
from daglite.cache.store import CacheStore


@pytest.fixture()
def tmp_cache(tmp_path):
    return CacheStore(str(tmp_path / "cache"))


class TestBackendContextSerialization:
    """BackendContext.to_dict() / from_dict() round-trip."""

    def test_to_dict_is_json_serializable(self, tmp_cache):
        ctx = BackendContext(
            backend="process",
            cache_store=tmp_cache,
        )
        data = ctx.to_dict()
        # Must not raise
        json.dumps(data)

    def test_to_dict_strips_event_reporter(self, tmp_cache):
        from unittest.mock import MagicMock

        ctx = BackendContext(
            backend="process",
            event_reporter=MagicMock(),
            cache_store=tmp_cache,
        )
        data = ctx.to_dict()
        assert "event_reporter" not in data

    def test_to_dict_serializes_cache_store_path(self, tmp_path):
        cache_path = str(tmp_path / "cache")
        ctx = BackendContext(
            backend="thread",
            cache_store=CacheStore(cache_path),
        )
        data = ctx.to_dict()
        assert data["cache_store"] == cache_path

    def test_to_dict_uses_driver_base_path_fallback(self) -> None:
        class _Driver:
            base_path = "/tmp/driver-path"

        class _Store:
            base_path = None
            _driver = _Driver()

        ctx = BackendContext(backend="thread", cache_store=cast(Any, _Store()))
        data = ctx.to_dict()

        assert data["cache_store"] == "/tmp/driver-path"

    def test_to_dict_store_path_fallback_can_return_none(self) -> None:
        class _Store:
            base_path = None
            _driver = object()

        ctx = BackendContext(
            backend="thread",
            cache_store=cast(Any, _Store()),
        )
        data = ctx.to_dict()

        assert data["cache_store"] is None

    def test_to_dict_without_cache_store(self):
        ctx = BackendContext(backend="inline")
        data = ctx.to_dict()
        assert data["cache_store"] is None

    def test_round_trip(self, tmp_path):
        cache_path = str(tmp_path / "cache")
        original = BackendContext(
            backend="process",
            cache_store=CacheStore(cache_path),
        )
        data = original.to_dict()

        restored = BackendContext.from_dict(data)

        assert restored.backend == "process"
        assert restored.event_reporter is None
        assert isinstance(restored.cache_store, CacheStore)
        assert restored.cache_store.base_path == cache_path

    def test_round_trip_with_event_reporter(self, tmp_path):
        from unittest.mock import MagicMock

        cache_path = str(tmp_path / "cache")
        original = BackendContext(
            backend="process",
            cache_store=CacheStore(cache_path),
        )
        data = original.to_dict()

        mock_event = MagicMock()
        restored = BackendContext.from_dict(data, event_reporter=mock_event)

        assert restored.event_reporter is mock_event

    def test_round_trip_with_plugin_manager(self, tmp_path):
        from daglite.plugins.events import EventRegistry
        from daglite.plugins.manager import build_plugin_manager

        pm = build_plugin_manager(plugins=[], registry=EventRegistry())
        ctx = BackendContext(
            backend="process",
            plugin_manager=pm,
        )
        data = ctx.to_dict()

        # Plugin manager is serialized as a dict
        assert isinstance(data["plugin_manager"], dict)

        # JSON-safe
        json.dumps(data)

        restored = BackendContext.from_dict(data)
        assert restored.plugin_manager is not None

    def test_round_trip_without_cache_store(self):
        ctx = BackendContext(backend="inline")
        data = ctx.to_dict()
        restored = BackendContext.from_dict(data)
        assert restored.cache_store is None

    def test_json_round_trip(self, tmp_path):
        """Verify the dict survives JSON serialization (simulating machine boundaries)."""
        cache_path = str(tmp_path / "cache")
        ctx = BackendContext(
            backend="process",
            cache_store=CacheStore(cache_path),
        )
        data = ctx.to_dict()

        # Simulate JSON wire transfer
        wire = json.loads(json.dumps(data))

        restored = BackendContext.from_dict(wire)
        assert restored.backend == "process"
        assert isinstance(restored.cache_store, CacheStore)


class TestSubmitContext:
    """SubmitContext guards and dynamic field visibility."""

    def test_submit_context_exposes_map_index(self) -> None:
        with SubmitContext(map_index=7):
            assert SubmitContext._get() is not None
            assert SubmitContext._get().map_index == 7  # type: ignore[union-attr]


class TestContextGuards:
    """Double-enter and exit-without-enter raise RuntimeError."""

    def test_double_enter_raises(self) -> None:
        ctx = BackendContext(backend="inline")
        ctx.__enter__()
        try:
            with pytest.raises(RuntimeError, match="already entered"):
                ctx.__enter__()
        finally:
            ctx.__exit__(None, None, None)

    def test_exit_without_enter_raises(self) -> None:
        ctx = BackendContext(backend="inline")
        with pytest.raises(RuntimeError, match="exit called without"):
            ctx.__exit__(None, None, None)
