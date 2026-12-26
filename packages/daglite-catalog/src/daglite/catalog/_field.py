from __future__ import annotations

from collections.abc import Callable
from functools import partial
from typing import Any

from daglite.catalog._context import CatalogContext
from daglite.catalog._context import PathTemplate


class BaseFieldSentinel:
    """
    Base for class-level sentinels placed by `catalog_field`, `file_field`, and similar.

    Replaced by descriptor instances on `Catalog` subclasses, which resolve the final reader/writer
    callables and metadata. The sentinels themselves are never exposed to user code.
    """

    def resolve(self, name: str, annotation: Any) -> CatalogFieldInfo:
        """Return the final field metadata given its name and type annotation."""
        raise NotImplementedError

    def get_format_params(self, annotation: Any = None) -> frozenset[str]:
        """Return the context keys required by this field's templates."""
        return frozenset()


class CatalogFieldInfo:
    """
    Resolved field operations using an explicit internal catalog context.

    Args:
        reader: Internal reader accepting CatalogContext. Public catalog_field callbacks
            are adapted to receive only its ordinary parameter mapping.
        writer: Internal writer accepting the value and CatalogContext.
        prepare_writer: Optional preflight step returning a ready-to-run write callback.
            It receives the value, context, and an explicit export flag so collections can
            preserve source paths for save() and rebase only for save_to().
        path: Optional filesystem path specification. It owns path validation, export
            eligibility, and folder-prefix composition; generic catalog code delegates to it.
        allow_save: Whether a nested catalog can save to its original location.
    """

    __slots__ = ("reader", "writer", "path", "_prepare_writer", "allow_save")

    def __init__(
        self,
        reader: Callable[[CatalogContext], Any] | None = None,
        writer: Callable[[Any, CatalogContext], None] | None = None,
        path: PathTemplate | None = None,
        prepare_writer: Callable[[Any, CatalogContext, bool], Callable[[], None]] | None = None,
        *,
        allow_save: bool = True,
    ) -> None:
        self.reader = reader
        self.writer = writer
        self.path = path
        self._prepare_writer = prepare_writer
        self.allow_save = allow_save

    def prepare_write(
        self, value: Any, context: CatalogContext, *, exporting: bool = False
    ) -> Callable[[], None]:
        """Bind a write, allowing collection fields to check all targets before any I/O."""
        if self._prepare_writer is not None:
            return self._prepare_writer(value, context, exporting)
        assert self.writer is not None
        return partial(self.writer, value, context)

    def read(self, context: CatalogContext) -> Any:
        """Load a value, resolving a folder child's context before invoking its reader."""
        assert self.reader is not None
        return self.reader(self.child_context(context))

    def child_context(self, context: CatalogContext) -> CatalogContext:
        """Extend a folder prefix, or pass context through for a plain subcatalog."""
        if self.path is not None and self.path.is_folder:
            return self.path.child_context(context)
        return context

    def check_context(self, context: CatalogContext) -> None:
        """Delegate filesystem path checks without performing I/O."""
        if self.path is not None:
            self.path.check(context)

    def can_export(self, context: CatalogContext) -> bool:
        """Let filesystem fields decide whether the destination can redirect their output."""
        return self.path is None or self.path.can_export(context)

    def has_static_destination(self, context: CatalogContext) -> bool:
        """Identify file writers or folder branches that export cannot redirect."""
        return (
            self.path is not None
            and (self.writer is not None or self.path.is_folder)
            and not self.can_export(context)
        )
