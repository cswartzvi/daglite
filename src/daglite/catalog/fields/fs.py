"""File-system catalog field sentinels and field constructor functions."""

from __future__ import annotations

import collections
import inspect
import logging
import os
import posixpath
import re
from collections.abc import Iterator
from collections.abc import MutableMapping
from pathlib import Path
from typing import Any, Callable, Concatenate, Generic, Literal, TypeVar, cast

from typing_extensions import TypeVar as DefaultTypeVar
from typing_extensions import override

from daglite._instrument import instrument_context
from daglite.catalog._base import BaseFieldSentinel
from daglite.catalog._base import CatalogFieldInfo
from daglite.catalog._context import CatalogContext
from daglite.catalog._context import PathTemplate
from daglite.catalog._context import collect_format_params as _collect_format_params
from daglite.catalog._context import is_absolute_path
from daglite.catalog._validation import make_type_adapter
from daglite.catalog.fields.core import _SubcatalogField
from daglite.catalog.formats._base import FileFormat

T = TypeVar("T")
R = TypeVar("R")
K = DefaultTypeVar("K", default=str)

logger = logging.getLogger(__name__)


def _display_path(path: str) -> str:
    """Render local paths with native separators and leave remote URLs intact."""
    if "://" in path:
        return path
    if os.name == "nt" and re.match(r"^/[A-Za-z]:/", path):
        path = path[1:]
    return str(Path(path).resolve())


# region Folder


def folder_field(template: str, *, allow_save: bool = True) -> Any:
    """
    Declare a child catalog rooted at a folder resolved from the parent's context.

    The field annotation must be a Catalog subclass. The child inherits the parent's context
    parameters and receives a separate folder root. Its file and glob paths must be relative.
    Nested folder fields apply the same root transformation to save_to() destinations.

    Args:
        template: Folder path or template, e.g. `"inputs"` or `"{input_dir}"`. Relative
            folders resolve under the parent's root, or the working directory if it has no root.
            Absolute paths and URIs set an explicit child root. No directories are created.
        allow_save: Whether ordinary save() may persist the child. A disabled parent overrides
            True. Explicit save_to() exports selected fields with writers regardless of this
            option. Literal absolute folder roots exclude their subtree from parent exports;
            literal relative folders can be redirected under an enclosing destination folder prefix.

    Returns:
        A field declaration for use on a Catalog subclass.

    Examples:
        >>> from daglite.catalog import Catalog, file_field, folder_field
        >>> class Inputs(Catalog):
        ...     path: str = file_field("orders.csv", reader=lambda path: path)
        >>> class Project(Catalog):
        ...     InputsType = Inputs
        ...     inputs: InputsType = folder_field("{data}/inputs")
        >>> Project.load({"data": "data"}).inputs.path
        'data/inputs/orders.csv'
    """
    return _FolderCatalogField(template, allow_save=allow_save)


class _FolderCatalogField(_SubcatalogField):
    """A subcatalog sentinel that composes folder prefixes outside the template key space."""

    def __init__(self, template: str, *, allow_save: bool) -> None:
        super().__init__(allow_save=allow_save)
        self._template = template
        self._format_params = _collect_format_params(template)

    @override
    def get_format_params(self, annotation: Any = None) -> frozenset[str]:
        return super().get_format_params(annotation) | self._format_params

    @override
    def resolve(self, name: str, annotation: Any) -> CatalogFieldInfo:
        info = super().resolve(name, annotation)
        info.path = PathTemplate(self._template, name, is_folder=True)
        return info


# region Single File


def file_field(
    template: str,
    *,
    reader: Callable[Concatenate[str, ...], R] | None = None,
    writer: Callable[Concatenate[R, str, ...], None] | None = None,
    format: FileFormat[str, R] | None = None,
    mode: Literal["read", "write", "both"] = "both",
    reader_args: dict[str, Any] | None = None,
    writer_args: dict[str, Any] | None = None,
    log: bool = True,
) -> Any:
    """
    Declare a file-based catalog entry.

    The *template* is a path string that may contain `{key}` placeholders resolved from the
    catalog context dict at field-access time (e.g. `"{base}/data.csv"`).

    Readers and writers receive a plain `str` path at runtime. In a folder-rooted catalog,
    paths resolve under that root and must be relative, including after template formatting.
    Unrooted catalogs retain their explicit template-based or working-directory paths.

    Args:
        template: Path template, e.g. `"{base}/{name}.csv"`.  Named placeholders are resolved
            from the context dict.  Positional placeholders are not allowed.
        reader: Callable receiving the path, followed by any supplied `reader_args`.
        writer: Optional callable receiving the value and path, followed by any supplied
            `writer_args`.
        format: Optional reusable :class:`~daglite.catalog.formats.FileFormat`.
            Mutually exclusive with *reader*/*writer*.
        mode: `"read"` suppresses writer; `"write"` suppresses reader; `"both"` keeps both.
        reader_args: Optional extra keyword arguments forwarded to *reader* on every call.
        writer_args: Optional extra keyword arguments forwarded to *writer* on every call.
        log: When `False`, disable load/save instrumentation for this field.

    Returns:
        A field sentinel for use as a class-level annotation on a `Catalog` subclass.
    """
    if format is not None and (reader is not None or writer is not None):
        raise TypeError("file_field() accepts either format=... or reader=/writer=..., not both.")
    if mode not in ("read", "write", "both"):
        raise ValueError(f"file_field() mode must be 'read', 'write', or 'both', got {mode!r}.")
    return _FileCatalogField(
        template,
        reader=reader,
        writer=writer,
        format=format,
        mode=mode,
        reader_args=reader_args,
        writer_args=writer_args,
        log=log,
    )


class _FileCatalogField(BaseFieldSentinel):
    """Sentinel for file-based fields; template resolution is handled here, not in the reader."""

    def __init__(
        self,
        template: str,
        *,
        reader: Callable[Concatenate[str, ...], R] | None,
        writer: Callable[Concatenate[R, str, ...], None] | None,
        format: FileFormat[str, R] | None,
        mode: Literal["read", "write", "both"],
        reader_args: dict[str, Any] | None,
        writer_args: dict[str, Any] | None,
        log: bool,
    ) -> None:
        self._template = template
        self._reader = reader
        self._writer = writer
        self._format = format
        self._mode = mode
        self._reader_args = reader_args or {}
        self._writer_args = writer_args or {}
        self._log = log

        if self._format is None and self._reader is None and self._writer is None:
            raise ValueError(
                "file_field() requires at least one of 'reader', 'writer', or 'format'."
            )
        if self._format is None and self._reader is None and mode != "write":
            raise ValueError("file_field() requires reader=... or format=... unless mode='write'.")

        # Resolve effective reader/writer (format takes precedence) and apply mode suppression.
        self._effective_reader = self._format.reader if self._format is not None else self._reader
        self._effective_writer = self._format.writer if self._format is not None else self._writer
        if mode == "write":
            self._effective_reader = None
        elif mode == "read":
            self._effective_writer = None

        if self._effective_reader is None and self._effective_writer is None:
            raise ValueError(
                f"file_field() mode={mode!r} leaves this field with neither a reader nor a "
                f"writer — the provided format/reader/writer do not support this mode."
            )

        self._format_display: str = (
            f" ({self._format.name})" if self._format is not None and self._format.name else ""
        )

        # Eagerly validate reader_args / writer_args signatures when possible.
        if reader_args and self._effective_reader is not None:
            _validate_extra_kwargs(self._effective_reader, reader_args, positional=1, kind="reader")
        if writer_args and self._effective_writer is not None:
            _validate_extra_kwargs(self._effective_writer, writer_args, positional=2, kind="writer")

        self._format_params: frozenset[str] = _collect_format_params(template)

    @override
    def get_format_params(self, annotation: Any = None) -> frozenset[str]:
        return self._format_params

    @override
    def resolve(self, name: str, annotation: Any) -> CatalogFieldInfo:
        path_spec = PathTemplate(self._template, name)

        # Defines a reader that resolves the template and applies instrumentation
        reader_fn = self._effective_reader  # For type checker narrowing
        reader: Callable[[CatalogContext], Any] | None = None
        if reader_fn is not None:

            def read(ctx: CatalogContext) -> Any:
                path = path_spec.resolve(ctx)
                if self._log:
                    label = f"file {name!r}{self._format_display} {_display_path(path)}"
                    with instrument_context(logger=logger, label=label, verb=("loading", "loaded")):
                        return reader_fn(path, **self._reader_args)
                return reader_fn(path, **self._reader_args)

            reader = read

        # Defines a writer that resolves the template and applies instrumentation
        writer_fn = self._effective_writer  # For type checker narrowing
        writer: Callable[[Any, CatalogContext], None] | None = None
        prepare_writer: Callable[[Any, CatalogContext, bool], Callable[[], None]] | None = None
        if writer_fn is not None:

            def prepare(value: Any, ctx: CatalogContext, _exporting: bool) -> Callable[[], None]:
                path = path_spec.resolve(ctx)

                def write_file() -> None:
                    if self._log:
                        label = f"file {name!r}{self._format_display} {_display_path(path)}"
                        with instrument_context(
                            logger=logger, label=label, verb=("saving", "saved")
                        ):
                            writer_fn(value, path, **self._writer_args)
                    else:
                        writer_fn(value, path, **self._writer_args)

                return write_file

            def write(value: Any, ctx: CatalogContext) -> None:
                prepare(value, ctx, False)()

            writer = write
            prepare_writer = prepare

        return CatalogFieldInfo(
            reader=reader,
            writer=writer,
            path=path_spec,
            prepare_writer=prepare_writer,
        )


# region Partitioned


def partition_field(
    pattern: str,
    *,
    reader: Callable[[str], Any] | None = None,
    writer: Callable[[Any, str], None] | None = None,
    format: FileFormat[str, Any] | None = None,
    mode: Literal["read", "write", "both"] = "both",
    log: bool = True,
) -> "PartitionMap[Any]":
    """
    Declare a multi-file catalog entry backed by a glob pattern.

    The field value is a mutable :class:`PartitionMap`. Reads discover files and load their
    values lazily. Assignments validate immediately. Creating new entries requires a writer
    and an enclosing folder_field(); keys are relative to that folder and must match the glob.
    Existing partitions can still be read, replaced, and saved without an enclosing folder.

    Args:
        pattern: Glob pattern template, e.g. `"*.csv"` within a folder-rooted catalog, or
            `"{base}/*.csv"` in an unrooted catalog. Rooted glob paths must be relative.
        reader: Callable `(path: str) -> value` applied to each matched file.
        writer: Optional callable `(value, path: str)` called once per loaded partition on save.
        format: Optional reusable :class:`~daglite.catalog.formats.FileFormat`.
            Mutually exclusive with *reader*/*writer*.
        mode: `"read"` suppresses the writer; `"both"` (default) discovers existing files and
            retains a supplied writer. `"write"` requires a writer and starts with an empty map,
            without discovery or file reads. It can overwrite destinations when saved.
        log: When `False`, disable load/save instrumentation.

    Returns:
        A field sentinel for use as a class-level annotation on a `Catalog` subclass.
    """
    return cast(
        PartitionMap,
        _PartitionField(pattern, reader=reader, writer=writer, format=format, mode=mode, log=log),
    )


class PartitionMap(MutableMapping[K, T], Generic[T, K]):
    """
    A mutable, lazily loaded mapping over file-based partitions.

    Glob fields use string path keys, including canonical paths and unique suffix aliases.
    Template fields use scalar or tuple identities. The first type argument is the value type;
    the optional second argument is the key type and defaults to str for existing annotations.
    New glob entries use relative file paths beneath the enclosing folder_field().
    Assigning a typed value validates it before changing the map; saves check mutations again.
    Only loaded or assigned values are written. Writers create any required parent directories.

    invalidate() clears cached reads but preserves explicit assignments. Deletion and clear()
    remove entries from this map and future saves; they never delete files from storage.
    """

    def __init__(
        self,
        paths: dict[K, str],
        reader: Callable[[str], T] | None,
        *,
        source_prefix: str = "",
        create_path: Callable[[K], str] | None = None,
        key_normalizer: Callable[[K], K] | None = None,
    ) -> None:
        self._paths = dict(paths)
        self._reader = reader
        self._source_prefix = source_prefix
        self._create_path = create_path
        self._key_normalizer = key_normalizer
        self._assigned: set[K] = set()
        self._cache: dict[K, T] = {}
        self._value_adapter: Any = None
        self._key_adapter: Any = None
        self._binding: tuple[Any, ...] | None = None
        self._suffix_index: dict[str, list[K]] = collections.defaultdict(list)
        self._destination_index: dict[str, set[K]] = collections.defaultdict(set)

        for path in self._paths:
            self._index_path(path)

    def _index_path(self, key: K) -> None:
        self._destination_index[_partition_destination_identity(self._paths[key])].add(key)
        if self._key_normalizer is None:
            parts = cast(str, key).replace("\\", "/").lstrip("/").split("/")
            for i in range(len(parts)):
                self._suffix_index["/".join(parts[i:])].append(key)

    def __getitem__(self, key: K) -> T:
        canonical = self._resolve_key(key)
        if canonical not in self._cache:
            assert self._reader is not None
            value = self._reader(self._paths[canonical])
            if self._value_adapter is not None:
                value = self._value_adapter.validate_python(value)
            self._cache[canonical] = value
        return self._cache[canonical]

    def __setitem__(self, key: K, value: T) -> None:
        if self._key_normalizer is not None:
            key = self._key_normalizer(key)
        elif not isinstance(key, str):
            raise TypeError("Partition keys must be strings")
        canonical = self._find_key(key)
        is_new = canonical is None
        path: str | None = None
        if is_new:
            if self._create_path is None:
                requirement = (
                    "a writer"
                    if self._key_normalizer is not None
                    else ("a writer and an enclosing folder_field()")
                )
                raise TypeError(f"Creating a partition requires {requirement}")
            path = self._create_path(key)
            canonical = key if self._key_normalizer is not None else cast(K, path)
            identity = _partition_destination_identity(path)
            aliases = self._destination_index.get(identity)
            if aliases:
                raise ValueError(
                    f"Partition path {key!r} aliases existing partitions "
                    f"{sorted(aliases, key=repr)!r}"
                )
        assert canonical is not None
        # Validate before changing keys, caches, or the suffix index. Keys are never coerced:
        # their exact identity must agree with the template's filename round trip.
        if self._key_adapter is not None:
            self._key_adapter.validate_python(canonical, strict=True)
        validated = self._value_adapter.validate_python(value) if self._value_adapter else value
        if is_new:
            assert path is not None
            self._paths[canonical] = path
            self._index_path(canonical)
        self._cache[canonical] = validated
        self._assigned.add(canonical)

    def __delitem__(self, key: K) -> None:
        canonical = self._resolve_key(key)
        source_path = self._paths.pop(canonical)
        self._cache.pop(canonical, None)
        self._assigned.discard(canonical)
        identity = _partition_destination_identity(source_path)
        aliases = self._destination_index[identity]
        aliases.remove(canonical)
        if not aliases:
            del self._destination_index[identity]
        if self._key_normalizer is None:
            parts = cast(str, canonical).replace("\\", "/").lstrip("/").split("/")
            for i in range(len(parts)):
                suffix = "/".join(parts[i:])
                matches = self._suffix_index[suffix]
                matches.remove(canonical)
                if not matches:
                    del self._suffix_index[suffix]

    def clear(self) -> None:
        """Remove all entries from the map without reading or deleting any files."""
        self._paths.clear()
        self._cache.clear()
        self._assigned.clear()
        self._suffix_index.clear()
        self._destination_index.clear()

    def __contains__(self, key: object) -> bool:
        try:
            self._resolve_key(cast(K, key))
            return True
        except (KeyError, TypeError, ValueError):
            return False

    def _resolve_key(self, key: K) -> K:
        """
        Resolve a logical identity, or a glob field's canonical key with suffix fallback.

        Template keys are normalized and matched exactly. Glob fields accept exact matches,
        plain filenames (`chicago.csv`), relative paths
        (`data/chicago.csv`, `./data/chicago.csv`), or full absolute paths.
        Both forward slashes and Windows backslashes are accepted as separators.
        Raises `KeyError` when the key matches zero or more than one path.
        """
        canonical = self._find_key(key)
        if canonical is None:
            raise KeyError(key)
        return canonical

    def _find_key(self, key: K) -> K | None:
        """Find an existing key without confusing a missing key with an ambiguous one."""
        if self._key_normalizer is not None:
            key = self._key_normalizer(key)
            return key if key in self._paths else None
        if not isinstance(key, str):
            raise TypeError("Partition keys must be strings")
        if key in self._paths:
            return key
        norm = key.replace("\\", "/")
        norm = (norm[2:] if norm.startswith("./") else norm).lstrip("/")
        matches = self._suffix_index.get(norm, [])
        if len(matches) == 1:
            return matches[0]
        if not matches:
            return None
        raise KeyError(f"{key!r} is ambiguous — matches: {sorted(matches, key=repr)}")

    def __iter__(self) -> Iterator[K]:
        return iter(self._paths)

    def __len__(self) -> int:
        return len(self._paths)

    def __repr__(self) -> str:
        loaded = sorted(self._cache.keys(), key=repr)
        return f"PartitionMap(keys={sorted(self._paths.keys(), key=repr)!r}, loaded={loaded!r})"

    def loaded_items(self) -> Iterator[tuple[K, T]]:
        """Iterate over `(key, value)` pairs for loaded or assigned partitions."""
        yield from self._cache.items()

    def invalidate(self, *keys: K) -> None:
        """
        Discard cached reads for keys, or all cached reads if no keys are supplied.

        Explicitly assigned values are preserved, including newly created partitions.
        Keys accept the same suffixes as lookup. Unknown or ambiguous keys raise KeyError
        before any values are discarded. File discovery is unchanged; invalidate the owning
        catalog field to discover added or removed files.
        """
        canonical = [self._resolve_key(key) for key in keys] if keys else list(self._cache)
        for key in canonical:
            if key not in self._assigned:
                self._cache.pop(key, None)

    def validate(self, *, partitions: Literal["loaded", "all"] = "loaded") -> None:
        """
        Strictly check cached values, optionally loading every discovered partition first.

        Untyped maps can load partitions but have no value-type constraint to check.
        Validation preserves cached object identities.
        """
        if partitions not in ("loaded", "all"):
            raise ValueError(f"Unknown partition validation mode: {partitions!r}")
        if partitions == "all":
            for key in self:
                self[key]
        if self._value_adapter is not None:
            for value in self._cache.values():
                self._value_adapter.validate_python(value, strict=True)

    @classmethod
    def __get_pydantic_core_schema__(cls, source_type: Any, handler: Any) -> Any:
        from typing import get_args

        import pydantic_core

        args = get_args(source_type)
        if not args:
            return pydantic_core.core_schema.is_instance_schema(cls)

        value_adapter = make_type_adapter(args[0]) if args[0] is not Any else None
        key_adapter = make_type_adapter(args[1]) if len(args) > 1 and args[1] is not Any else None

        def validator(value: PartitionMap[T, K]) -> PartitionMap[T, K]:
            if not isinstance(value, PartitionMap):  # pragma: no cover
                raise ValueError(f"Expected PartitionMap, got {type(value).__name__!r}")
            if value._binding is not None:
                if value._binding != args:
                    raise ValueError(
                        "PartitionMap is already bound to a different key or value type"
                    )
                return value
            if key_adapter is not None:
                for key in value:
                    key_adapter.validate_python(key, strict=True)
            if value_adapter is not None:
                # Coerce only values already in memory. Install nothing if any entry fails.
                cache = {
                    key: value_adapter.validate_python(item) for key, item in value._cache.items()
                }
                value._cache = cache
            value._value_adapter = value_adapter
            value._key_adapter = key_adapter
            value._binding = args
            return value

        return pydantic_core.core_schema.no_info_plain_validator_function(validator)


class _PartitionField(BaseFieldSentinel):
    """Sentinel for glob-based multi-file fields."""

    _constructor_name = "partition_field"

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
                f"{self._constructor_name}() accepts either format=... or reader=/writer=..., "
                f"not both."
            )
        if mode not in ("read", "write", "both"):
            raise ValueError(
                f"{self._constructor_name}() mode must be 'read', 'write', or 'both', got {mode!r}."
            )
        if mode != "write":
            if format is None and reader is None:
                raise TypeError(
                    f"{self._constructor_name}() requires reader=... or format=... to be specified."
                )
            if format is not None and format.reader is None:
                raise TypeError(
                    f"{self._constructor_name}() requires format=... to provide a reader."
                )
        elif (format.writer if format is not None else writer) is None:
            raise TypeError(
                f"{self._constructor_name}() mode='write' requires a writer, "
                f"directly or via format."
            )
        self._pattern = pattern
        self._reader = reader
        self._writer = writer
        self._format = format
        self._mode = mode
        self._log = log
        self._format_params: frozenset[str] = _collect_format_params(pattern)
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
        path_spec = self._path_spec(name)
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
            result = self._read_map(ctx, name, active_reader, active_writer is not None)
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
            export_target = self._export_target(value, ctx, name) if exporting else None
            targets: set[str] = set()
            pending: list[tuple[Any, str]] = []
            # Validation may load more partitions. Snapshot the final loaded/assigned entries
            # and check every destination before any field's writer can run.
            for key, part_value in value.loaded_items():
                source = value._paths[key]
                if export_target is None:
                    # Source paths were captured when discovering or creating the entry. Do not
                    # resolve a relative catalog context again after a working-directory change.
                    target = _fsspec_abspath(source)
                else:
                    target = _fsspec_abspath(export_target(key, source))
                identity = _partition_destination_identity(target)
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

    def _path_spec(self, name: str) -> PathTemplate:
        return PathTemplate(self._pattern, name)

    def _read_map(
        self,
        context: CatalogContext,
        name: str,
        reader: Callable[[str], Any] | None,
        writable: bool,
    ) -> PartitionMap[Any, Any]:
        resolved = self._path_spec(name).resolve(context)
        matched = _fsspec_glob(resolved) if reader is not None else []
        source_pattern = _fsspec_abspath(resolved)
        create_path: Callable[[str], str] | None = None
        folder = (
            _fsspec_abspath(context.folder_prefix or ".")
            if context.folder_prefix is not None
            else None
        )
        if writable and folder is not None:

            def build_new_path(key: str) -> str:
                return _new_partition_path(key, folder, source_pattern)

            create_path = build_new_path
        return PartitionMap(
            paths={p: p for p in matched},
            reader=reader,
            source_prefix=_partition_prefix(source_pattern),
            create_path=create_path,
        )

    def _export_target(
        self,
        value: PartitionMap[Any, Any],
        context: CatalogContext,
        name: str,
    ) -> Callable[[Any, str], str]:
        prefix = _partition_prefix(_fsspec_abspath(self._path_spec(name).resolve(context)))

        def target(key: Any, source: str) -> str:
            relative = (
                source[len(value._source_prefix) :]
                if value._source_prefix and source.startswith(value._source_prefix)
                else source.rsplit("/", 1)[-1]
            )
            return prefix + relative

        return target


# region Merged


def merge_field(
    pattern: str,
    *,
    merge: Callable[[list[Any]], Any],
    reader: Callable[[str], Any] | None = None,
    format: FileFormat[str, Any] | None = None,
    log: bool = True,
) -> Any:
    """
    Declare a catalog entry that eagerly reads multiple files and combines them into one value.

    This is the 'read all, combine' counterpart to partition_field. Use partition_field when you
    need lazy per-key access; use merge_field when you need a single combined value (e.g. a
    concatenated DataFrame) and don't mind eagerly loading all partitions at once.

    Args:
        pattern: Glob pattern template, e.g. `"*.csv"` within a folder-rooted catalog, or
            `"{base}/*.csv"` in an unrooted catalog. Rooted glob paths must be relative.
        merge: Callable that combines a list of per-file values into one, e.g. `pd.concat`.
        reader: Callable `(path: str) -> T` applied to each matched file.
        format: Optional reusable :class:`~daglite.catalog.formats.FileFormat`.
            Mutually exclusive with *reader*.
        log: When `False`, disable load/save instrumentation.

    Returns:
        A field sentinel for use as a class-level annotation on a `Catalog` subclass.
    """
    if format is not None and reader is not None:
        raise TypeError("merge_field() accepts either format=... or reader=..., not both.")
    if format is None and reader is None:
        raise TypeError("merge_field() requires either reader=... or format=... to be specified.")
    if format is not None and format.reader is None:
        raise TypeError("merge_field() requires format=... to provide a reader.")
    return _MergeField(pattern, merge=merge, reader=reader, format=format, log=log)


class _MergeField(BaseFieldSentinel):
    """Sentinel for merge-based multi-file fields."""

    def __init__(
        self,
        pattern: str,
        *,
        merge: Callable[..., Any],
        reader: Callable[[str], Any] | None,
        format: FileFormat[str, Any] | None,
        log: bool,
    ) -> None:
        self._pattern = pattern
        self._merge = merge
        self._reader = reader
        self._format = format
        self._log = log
        self._format_params: frozenset[str] = _collect_format_params(pattern)

        self._effective_reader = self._format.reader if self._format is not None else self._reader
        if self._effective_reader is None:
            raise TypeError("merge_field() requires a reader, either directly or via format=...")

    @override
    def get_format_params(self, annotation: Any = None) -> frozenset[str]:
        return self._format_params

    @override
    def resolve(self, name: str, annotation: Any) -> CatalogFieldInfo:
        path_spec = PathTemplate(self._pattern, name)
        reader_fn = self._effective_reader

        def reader(ctx: CatalogContext) -> Any:
            assert reader_fn is not None  # For type checker narrowing
            resolved = path_spec.resolve(ctx)
            matched = _fsspec_glob(resolved)
            label = f"merge field {name!r} ({_display_path(resolved)})"
            if self._log:
                with instrument_context(logger, label=label, verb=("loading", "loaded")):
                    return self._merge([reader_fn(p) for p in matched])
            return self._merge([reader_fn(p) for p in matched])

        return CatalogFieldInfo(
            reader=reader,
            path=path_spec,
        )


# region Internal


def _fsspec_glob(pattern: str) -> list[str]:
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


def _glob_prefix(resolved: str, *, fallback: str = "") -> str:
    """
    Return the invariant directory prefix of a glob pattern.

    Finds the first glob metacharacter (`*`, `?`, `[`) and returns everything
    up to and including the last `/` that precedes it.  This ensures the prefix is
    always a proper directory boundary even when a metachar appears mid-segment
    (e.g. `/data/train_*/*.csv` → `/data/`).

    When the pattern contains no metacharacters, *fallback* is returned instead
    (default `""` for readers; callers that need a write-target directory may pass
    the full resolved string as the fallback).
    """
    m = re.search(r"[*?\[]", resolved)
    if m is None:
        return fallback
    slash_pos = resolved.rfind("/", 0, m.start())
    return resolved[: slash_pos + 1]


def _partition_prefix(pattern: str) -> str:
    """Return the canonical invariant directory used to rebase partition paths."""
    directory = pattern.rsplit("/", 1)[0] + "/" if "/" in pattern else ""
    return _glob_prefix(pattern, fallback=directory)


def _partition_destination_identity(path: str) -> str:
    """Respect local case-insensitivity without folding case-sensitive remote keys."""
    return path if "://" in path else os.path.normcase(path)


def _new_partition_path(key: str, folder: str, pattern: str) -> str:
    """Resolve a literal relative entry under its folder and require it to match the glob."""
    from fsspec.utils import glob_translate

    normalized = key.replace("\\", "/")
    if not normalized or is_absolute_path(normalized) or normalized.endswith("/"):
        raise ValueError("New partition keys must be relative file paths")
    if ".." in normalized.split("/"):
        raise ValueError("New partition keys cannot contain '..' path components")
    relative = posixpath.normpath(normalized)
    if relative == ".":
        raise ValueError("New partition keys must name a file")
    prefix = _fsspec_abspath(folder or ".")
    path = _fsspec_abspath(prefix + ("" if prefix.endswith("/") else "/") + relative)
    if re.fullmatch(glob_translate(pattern), path) is None:
        raise ValueError(f"Partition key {key!r} does not match the declared glob {pattern!r}")
    return path


def _fsspec_abspath(path: str) -> str:
    """
    Normalize a single path to an absolute string using its fsspec filesystem.

    Mirrors the path-format convention used by `_fsspec_glob`: local paths become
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


def _validate_extra_kwargs(
    callable_: Callable[..., Any],
    kwargs: dict[str, Any],
    *,
    positional: int,
    kind: str,
) -> None:
    """Raise TypeError if the positional inputs and extra keywords cannot bind."""
    try:
        sig = inspect.signature(callable_)
    except (ValueError, TypeError):
        return
    try:
        sig.bind(*([None] * positional), **kwargs)
    except TypeError as exc:
        raise TypeError(
            f"file_field() {kind} does not accept keyword argument(s) {sorted(kwargs)} "
            f"with {positional} positional arguments: {exc}"
        ) from exc


def _wrap_partition_reader(
    name: str, format_type: str, reader: Callable[[str], R]
) -> Callable[[str], R]:
    """Wrap a partition reader so each individual partition load is logged."""
    format_display = f" ({format_type})" if format_type else ""

    def instrumented_reader(path: str) -> R:
        label = f"partition {name!r}{format_display} at {_display_path(path)}"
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
        label = f"partition {name!r}{format_display} at {_display_path(path)}"
        with instrument_context(logger=logger, label=label, verb=("saving", "saved")):
            writer(value, path)

    return instrumented_writer
