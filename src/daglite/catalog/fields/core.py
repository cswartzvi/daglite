"""Catalog field sentinels and field constructor functions."""

from __future__ import annotations

import logging
from collections.abc import Callable
from collections.abc import Mapping
from typing import Any, TypeVar, overload

from typing_extensions import override

from daglite.catalog._base import BaseFieldSentinel
from daglite.catalog._base import CatalogFieldInfo
from daglite.catalog._context import CatalogContext
from daglite.catalog._logging import instrument_call

R = TypeVar("R")


logger = logging.getLogger(__name__)


# region Standard field


@overload
def catalog_field(
    *,
    reader: Callable[[Mapping[str, Any]], R],
    writer: Callable[[R, Mapping[str, Any]], None] | None = ...,
    log: bool = ...,
) -> R: ...


@overload
def catalog_field(
    *,
    reader: None = ...,
    writer: Callable[[R, Mapping[str, Any]], None],
    log: bool = ...,
) -> R: ...


def catalog_field(
    *,
    reader: Callable[[Mapping[str, Any]], R] | None = None,
    writer: Callable[[R, Mapping[str, Any]], None] | None = None,
    log: bool = True,
) -> Any:
    """
    Declare a catalog entry with an explicit reader and optional writer.

    Args:
        reader: Callable that accepts the context mapping and returns the field value.
        writer: Callable that accepts (value, context mapping) and persists the data.
        log: When `False`, disable reader/writer instrumentation for this field.

    Returns:
        A field declaration for use as a class-level annotation on a `Catalog` subclass.
    """
    if reader is None and writer is None:  # pragma: no cover
        raise ValueError("At least one of 'reader' or 'writer' must be provided.")
    return _ExplicitCatalogField(reader, writer, log=log)


class _ExplicitCatalogField(BaseFieldSentinel):
    """A catalog field with explicit reader and optional writer callables."""

    def __init__(
        self,
        reader: Callable[[Mapping[str, Any]], R] | None = None,
        writer: Callable[[R, Mapping[str, Any]], None] | None = None,
        log: bool = True,
    ) -> None:
        self._reader: Any = reader
        self._writer: Any = writer
        self._log = log

    def resolve(self, name: str, annotation: Any) -> CatalogFieldInfo:
        label = f"catalog field '{name}'"

        if self._log:
            reader = (
                instrument_call(logger, label, verb=("loading", "loaded"), func=self._reader)
                if self._reader
                else None
            )

            writer = (
                instrument_call(logger, label, verb=("saving", "saved"), func=self._writer)
                if self._writer
                else None
            )
        else:
            reader = self._reader
            writer = self._writer

        # Only internal field operations see folder state. User callbacks receive parameters.
        return CatalogFieldInfo(
            reader=(lambda context: reader(context.parameters)) if reader is not None else None,
            writer=(lambda value, context: writer(value, context.parameters))
            if writer is not None
            else None,
        )


# region Subcatalog field


def subcatalog_field(*, allow_save: bool = True) -> Any:
    """
    Declares a nested catalog field.

    The child catalog's context is the parent catalog's context passed through verbatim.  Because
    `Catalog.load()` normalizes `dict` contexts to an immutable mapping, both catalogs share the
    same key space, and format-string path templates in the child resolve against the same context
    keys as the parent.

    Args:
        allow_save: Whether ordinary save() may persist the child. False also disables saving
            on its descendants. A disabled parent overrides True. Explicit save_to() exports
            selected fields with writers regardless of this option.

    The field annotation must be a `Catalog` subclass.
    """
    return _SubcatalogField(allow_save=allow_save)


class _SubcatalogField(BaseFieldSentinel):
    """Sentinel for a nested catalog field that inherits the parent context directly."""

    def __init__(self, *, allow_save: bool = True) -> None:
        self._allow_save = allow_save

    @override
    def get_format_params(self, annotation: Any = None) -> frozenset[str]:
        from daglite.catalog._base import Catalog  # deferred: avoids circular import

        if (
            annotation is not None
            and isinstance(annotation, type)
            and issubclass(annotation, Catalog)
        ):
            return annotation.__catalog_params__
        return frozenset()

    def resolve(self, name: str, annotation: Any) -> CatalogFieldInfo:
        from daglite.catalog._base import Catalog  # deferred: avoids circular import

        if not (isinstance(annotation, type) and issubclass(annotation, Catalog)):
            raise TypeError(
                f"Subcatalog field '{name}' requires a Catalog subclass annotation, "
                f"got {annotation!r}."
            )
        catalog_cls = annotation
        allow_save = self._allow_save

        def reader(context: CatalogContext) -> Any:
            # Pass both parameters and folder state explicitly when loading a child.
            return catalog_cls._load(context, allow_save=allow_save)

        return CatalogFieldInfo(reader=reader, allow_save=allow_save)
