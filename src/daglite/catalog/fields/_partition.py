"""Shared lifecycle and filesystem operations for partition fields."""

from __future__ import annotations

import logging
import os
from abc import ABC
from abc import abstractmethod
from typing import TYPE_CHECKING, Any, Callable, Literal, TypeVar

from typing_extensions import override

from daglite.catalog._context import CatalogContext
from daglite.catalog._context import PathTemplate
from daglite.catalog._context import collect_format_params
from daglite.catalog._field import BaseFieldSentinel
from daglite.catalog._field import CatalogFieldInfo
from daglite.catalog._logging import display_path
from daglite.catalog._logging import instrument_context
from daglite.catalog.formats._base import FileFormat

if TYPE_CHECKING:
    from daglite.catalog.fields.fs import PartitionMap

R = TypeVar("R")
# Keep partition messages on the same logger as file and merge fields.
logger = logging.getLogger("daglite.catalog.fields.fs")


class PartitionField(BaseFieldSentinel, ABC):
    """Shared read and write lifecycle for glob and template partitions."""

    constructor_name: str

    def __init__(
        self,
        pattern: str,
        *,
        reader: Callable[[str], Any] | None,
        writer: Callable[[Any, str], None] | None,
        format: FileFormat[str, Any] | None,
        mode: Literal["read", "write", "both"],
        log: bool,
    ) -> None:
        if format is not None and (reader is not None or writer is not None):
            raise TypeError(
                f"{self.constructor_name}() accepts either format=... or reader=/writer=..., "
                f"not both."
            )
        if mode not in ("read", "write", "both"):
            raise ValueError(
                f"{self.constructor_name}() mode must be 'read', 'write', or 'both', got {mode!r}."
            )
        if mode != "write":
            if format is None and reader is None:
                raise TypeError(
                    f"{self.constructor_name}() requires reader=... or format=... to be specified."
                )
            if format is not None and format.reader is None:
                raise TypeError(
                    f"{self.constructor_name}() requires format=... to provide a reader."
                )
        elif (format.writer if format is not None else writer) is None:
            raise TypeError(
                f"{self.constructor_name}() mode='write' requires a writer, directly or via format."
            )
        self._pattern = pattern
        self._reader = reader
        self._writer = writer
        self._format = format
        self._mode = mode
        self._log = log
        self._format_params: frozenset[str] = collect_format_params(pattern)
        self._format_type: str = self._format.name if self._format is not None else ""
        self._effective_reader = self._format.reader if self._format is not None else self._reader
        self._effective_writer = self._format.writer if self._format is not None else self._writer
        if mode == "read":
            self._effective_writer = None
        elif mode == "write":
            self._effective_reader = None

    @override
    def get_format_params(self, annotation: Any = None) -> frozenset[str]:
        return self._format_params

    @override
    def resolve(self, name: str, annotation: Any) -> CatalogFieldInfo:
        path_spec = self.path_spec(name)
        reader_fn = self._effective_reader
        writer_fn = self._effective_writer
        active_reader = (
            _wrap_partition_reader(name, self._format_type, reader_fn)
            if self._log and reader_fn is not None
            else reader_fn
        )
        active_writer = (
            _wrap_partition_writer(name, self._format_type, writer_fn)
            if self._log and writer_fn is not None
            else writer_fn
        )

        def reader(ctx: CatalogContext) -> PartitionMap[Any, Any]:
            result = self.read_map(ctx, name, active_reader, active_writer is not None)
            if self._log:
                label = f"partition map {name!r} — {len(result)} partitions"
                with instrument_context(logger, label=label, verb=("loading", "loaded")):
                    return result
            return result

        def prepare_write(
            value: PartitionMap[Any, Any], ctx: CatalogContext, exporting: bool
        ) -> Callable[[], None]:
            assert active_writer is not None
            part_writer = active_writer
            export_target = self.export_target(value, ctx, name) if exporting else None
            targets: set[str] = set()
            pending: list[tuple[Any, str]] = []
            # Validation may load more partitions. Snapshot the final loaded/assigned entries
            # and check every destination before any field's writer can run.
            for key, part_value in value.loaded_items():
                source = value._paths[key]
                if export_target is None:
                    # Source paths were captured when discovering or creating the entry. Do not
                    # resolve a relative catalog context again after a working-directory change.
                    target = fsspec_abspath(source)
                else:
                    target = fsspec_abspath(export_target(key, source))
                identity = partition_destination_identity(target)
                if identity in targets:
                    raise ValueError(f"Multiple partitions resolve to destination {target!r}")
                targets.add(identity)
                pending.append((part_value, target))

            def write() -> None:
                for part_value, target in pending:
                    part_writer(part_value, target)

            return write

        def writer(value: PartitionMap[Any, Any], ctx: CatalogContext) -> None:
            prepare_write(value, ctx, exporting=False)()

        return CatalogFieldInfo(
            reader=reader,
            writer=writer if active_writer is not None else None,
            path=path_spec,
            prepare_writer=prepare_write if active_writer is not None else None,
        )

    @abstractmethod
    def path_spec(self, name: str) -> PathTemplate:
        """Return the template used to check and resolve paths."""

    @abstractmethod
    def read_map(
        self,
        context: CatalogContext,
        name: str,
        reader: Callable[[str], Any] | None,
        writable: bool,
    ) -> PartitionMap[Any, Any]:
        """Discover existing keys and prepare a lazy partition map."""

    @abstractmethod
    def export_target(
        self,
        value: PartitionMap[Any, Any],
        context: CatalogContext,
        name: str,
    ) -> Callable[[Any, str], str]:
        """Resolve a destination from a partition key and its source path."""


def fsspec_glob(pattern: str) -> list[str]:
    """Return a sorted list of full path strings matching *pattern* via fsspec."""
    try:
        import fsspec
    except ImportError as exc:
        raise ImportError(
            "fsspec is required for partition_field() and merge_field(). "
            "Install it with: pip install fsspec"
        ) from exc

    fs, path = fsspec.url_to_fs(pattern)
    matches = fs.glob(path)
    protocol = getattr(fs, "protocol", "file")
    if isinstance(protocol, (list, tuple)):
        protocol = protocol[0]
    if protocol in ("file", "local", "abstract"):
        return sorted(str(m) for m in matches)
    return sorted(f"{protocol}://{m}" for m in matches)


def fsspec_abspath(path: str) -> str:
    """
    Normalize a single path to an absolute string using its fsspec filesystem.

    Mirrors the path-format convention used by `fsspec_glob`: local paths become
    absolute POSIX strings; remote paths are returned as `protocol://path`.
    Partition readers (including empty write-only maps) normalize source patterns here;
    writers also use it for destinations. Normalization does not discover or read files.
    """
    try:
        import fsspec
    except ImportError as exc:
        raise ImportError("fsspec is required for partition fields; install fsspec.") from exc

    fs, resolved = fsspec.url_to_fs(path)
    protocol = getattr(fs, "protocol", "file")
    if isinstance(protocol, (list, tuple)):
        protocol = protocol[0]
    if protocol in ("file", "local", "abstract"):
        return str(fs._strip_protocol(path))  # already absolute for LocalFileSystem
    return f"{protocol}://{resolved}"


def partition_destination_identity(path: str) -> str:
    """Respect local case-insensitivity without folding case-sensitive remote keys."""
    return path if "://" in path else os.path.normcase(path)


def _wrap_partition_reader(
    name: str, format_type: str, reader: Callable[[str], R]
) -> Callable[[str], R]:
    """Wrap a partition reader so each individual partition load is logged."""
    format_display = f" ({format_type})" if format_type else ""

    def instrumented_reader(path: str) -> R:
        label = f"partition {name!r}{format_display} at {display_path(path)}"
        with instrument_context(logger=logger, label=label, verb=("loading", "loaded")):
            return reader(path)

    return instrumented_reader


def _wrap_partition_writer(
    name: str,
    format_type: str,
    writer: Callable[[R, str], None],
) -> Callable[[R, str], None]:
    """Wrap a partition writer so each individual partition save is logged."""
    format_display = f" ({format_type})" if format_type else ""

    def instrumented_writer(value: R, path: str) -> None:
        label = f"partition {name!r}{format_display} at {display_path(path)}"
        with instrument_context(logger=logger, label=label, verb=("saving", "saved")):
            writer(value, path)

    return instrumented_writer
