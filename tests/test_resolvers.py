"""Unit tests for context-chain resolution helpers."""

from __future__ import annotations

from pathlib import Path

from daglite._resolvers import _resolve_from_chain
from daglite._resolvers import resolve_cache_store
from daglite.cache.store import CacheStore


class TestResolveCacheStore:
    """``resolve_cache_store`` resolves various input types."""

    def test_cache_store_instance_returned(self, tmp_path: Path) -> None:
        store = CacheStore(str(tmp_path))
        assert resolve_cache_store(cache=store) is store

    def test_cache_string_creates_store(self, tmp_path: Path) -> None:
        result = resolve_cache_store(cache=str(tmp_path))
        assert isinstance(result, CacheStore)

    def test_cache_store_kwarg_instance_returned(self, tmp_path: Path) -> None:
        store = CacheStore(str(tmp_path))
        result = resolve_cache_store(cache=True, cache_store=store)
        assert result is store

    def test_cache_store_kwarg_string_creates_store(self, tmp_path: Path) -> None:
        result = resolve_cache_store(cache=True, cache_store=str(tmp_path))
        assert isinstance(result, CacheStore)


class TestFirstNonNone:
    """Unit tests for helper branch behavior."""

    def test_continues_when_value_is_none(self) -> None:
        first = type("First", (), {"backend": None})()
        second = type("Second", (), {"backend": "thread"})()

        assert _resolve_from_chain("backend", first, second, default="inline") == "thread"
