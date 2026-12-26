"""Reversible filename templates for scalar and composite partition identities."""

from __future__ import annotations

import glob
import re
import string
from collections.abc import Callable
from typing import Any, Literal, cast

from typing_extensions import override

from daglite.catalog._context import CatalogContext
from daglite.catalog._context import PathTemplate
from daglite.catalog._context import is_absolute_path
from daglite.catalog.fields._partition import PartitionField
from daglite.catalog.fields._partition import fsspec_abspath
from daglite.catalog.fields._partition import fsspec_glob
from daglite.catalog.fields.fs import PartitionMap
from daglite.catalog.formats._base import FileFormat

_PartitionKey = str | int | tuple[str | int, ...]


def partition_template_field(
    template: str,
    *,
    partition_keys: tuple[str, ...],
    reader: Callable[[str], Any] | None = None,
    writer: Callable[[Any, str], None] | None = None,
    format: FileFormat[str, Any] | None = None,
    mode: Literal["read", "write", "both"] = "both",
    log: bool = True,
) -> Any:
    """
    Declare lazy partitions identified by values extracted from a filename template.

    Args:
        template: Filename template. Partition fields support strings (``{customer}`` or
            ``{customer:s}``) and integers (``{year:d}``, ``{year:04d}``). Other named fields
            are fixed context parameters supplied to load() and save_to(). Folder prefixes
            compose normally; an explicit context-based path needs no enclosing folder. Each
            path component may contain several partition fields separated by literal text,
            optionally followed by a fixed filename extension (for example,
            ``{year:04d}/{first}-{last}.csv``). Separator characters are reserved: none of the
            fields sharing that component may contain them.
        partition_keys: Names and key order. One field uses a scalar key; multiple fields use
            a tuple in this order. Names must occur exactly once in the template.
        reader: Callable receiving each matched file path.
        writer: Optional callable receiving a partition value and destination path.
        format: Reusable reader/writer pair, mutually exclusive with reader/writer.
        mode: Read existing partitions, read and write them, or start an empty write-only map.
        log: Whether to instrument map loading and partition reads/writes.

    Returns:
        A field declaration producing PartitionMap[Value, Key]. Values validate on assignment;
        logical keys must round-trip through their filename without ambiguity or information loss.

    Raises:
        ValueError: For unsupported key formats, repeated fields, malformed key declarations,
            adjacent partition fields, or context fields/literal prefixes beside partition fields.
            Noncanonical matching filenames raise when discovered. Writers remain responsible
            for creating parent directories.

    Examples:
        >>> from daglite.catalog import Catalog, PartitionMap, partition_template_field
        >>> class Reports(Catalog):
        ...     years: PartitionMap[str, int] = partition_template_field(
        ...         "{base}/{year:04d}.txt",
        ...         partition_keys=("year",),
        ...         writer=lambda value, path: None,
        ...         mode="write",
        ...     )
        >>> reports = Reports.load({"base": "reports"})
        >>> reports.years[2026] = "summary"
        >>> list(reports.years)
        [2026]
    """
    return _TemplatePartitionField(
        template,
        partition_keys=partition_keys,
        reader=reader,
        writer=writer,
        format=format,
        mode=mode,
        log=log,
    )


def _escape_literal(value: str) -> str:
    """Preserve literal braces through a later format pass."""
    return value.replace("{", "{{").replace("}", "}}")


class _TemplateCodec:
    """Validate the supported grammar before any context or filesystem is available."""

    def __init__(self, template: str, keys: tuple[str, ...]) -> None:
        if (
            not isinstance(keys, tuple)
            or not keys
            or any(not isinstance(key, str) or not key.isidentifier() for key in keys)
        ):
            raise ValueError("partition_keys must be a nonempty tuple of named identifiers")
        if len(set(keys)) != len(keys):
            raise ValueError("partition_keys must be unique")
        self.keys = keys
        self.parts = tuple(string.Formatter().parse(template))
        self.types: dict[str, type[str] | type[int]] = {}
        self.parameters: set[str] = set()
        self.specs: dict[str, str] = {}
        self.separators: dict[str, str] = {}
        context_parts: list[str] = []
        for literal, name, spec, conversion in self.parts:
            context_parts.append(_escape_literal(literal))
            if name is None:
                continue
            assert spec is not None
            if not name.isidentifier() or conversion is not None or "{" in spec or "}" in spec:
                raise ValueError(
                    "Templates require simple named fields without conversions or nested formats"
                )
            field = "{" + name + (":" + spec if spec else "") + "}"
            if name not in keys:
                self.parameters.add(name)
                context_parts.append(field)
                continue
            if name in self.types:
                raise ValueError(f"Partition field {name!r} must occur exactly once")
            if spec in ("", "s"):
                self.types[name] = str
            elif spec == "d" or re.fullmatch(r"0[1-9][0-9]*d", spec):
                self.types[name] = int
            else:
                raise ValueError(f"Unsupported partition format {spec!r} for {name!r}")
            self.specs[name] = spec
            context_parts.append(_escape_literal(field))
        missing = set(keys) - self.types.keys()
        if missing:
            raise ValueError(f"Partition fields missing from template: {sorted(missing)}")
        # Separators are literal and their characters cannot occur in the component's keys.
        # This gives each field a fixed boundary without searching for possible interpretations.
        components = re.split(r"[/\\]", template)
        for index, component in enumerate(components):
            literals = [""]
            fields: list[str] = []
            for literal, field, _, _ in string.Formatter().parse(component):
                literals[-1] += literal
                if field is not None:
                    fields.append(field)
                    literals.append("")
            if not any(field in self.types for field in fields):
                continue
            suffix = literals[-1]
            valid_suffix = not suffix or (
                index == len(components) - 1 and re.fullmatch(r"(?:\.[^./\\]+)+", suffix)
            )
            if literals[0] or any(field not in self.types for field in fields) or not valid_suffix:
                raise ValueError(
                    "Partition components require literal separators between key fields, "
                    "with an optional fixed filename extension and no context fields or prefixes"
                )
            if any(not literal for literal in literals[1:-1]):
                raise ValueError("Adjacent partition fields require a literal separator")
            for field in fields:
                self.separators[field] = "".join(literals[1:-1])
        self.context_template = "".join(context_parts)

    def normalize(self, key: _PartitionKey) -> _PartitionKey:
        """Check exact scalar/tuple shape and constrain values to individual path components."""
        values = (key,) if len(self.keys) == 1 else key
        if not isinstance(values, tuple) or len(values) != len(self.keys):
            raise ValueError(f"Expected a tuple with {len(self.keys)} partition key components")
        for name, value in zip(self.keys, values):
            self.check_component(name, value)
        return key

    def check_component(self, name: str, value: Any) -> None:
        """Reject type coercion, custom formatting, and components that could escape a path."""
        if type(value) is not self.types[name]:
            raise TypeError(f"Partition component {name!r} requires {self.types[name].__name__}")
        if isinstance(value, str) and (
            not value
            or value in (".", "..")
            or "/" in value
            or "\\" in value
            or "\x00" in value
            or is_absolute_path(value)
        ):
            raise ValueError(
                f"Partition component {name!r} must be a nonempty relative path component"
            )

        formatted = format(value, self.specs[name])
        if any(character in formatted for character in self.separators[name]):
            raise ValueError(
                f"Partition component {name!r} contains a reserved separator character "
                f"from {self.separators[name]!r}"
            )

    def bind(self, context: CatalogContext, name: str) -> _BoundTemplate:
        """Bind fixed parameters and capture a canonical source/destination template."""
        # Reuse the ordinary path contract for missing parameters and enclosing folder rules.
        PathTemplate(self.context_template, name).check(context)
        # The first key starts a path component, so everything before it is a fixed directory.
        prefix_parts: list[str] = []
        pieces: list[str] = []
        partition_started = False
        for literal, field, spec, _ in self.parts:
            if field is not None and field not in self.types:
                try:
                    literal += format(context.parameters[field], spec or "")
                except KeyError as exc:
                    raise KeyError(
                        f"Catalog field {name!r}: missing context parameter {field!r}"
                    ) from exc
                field = None
            if partition_started:
                pieces.append(_escape_literal(literal))
            else:
                prefix_parts.append(literal)
            if field is not None:
                partition_started = True
                pieces.append("{" + field + (":" + spec if spec else "") + "}")
        prefix = "".join(prefix_parts)
        folder = context.folder_prefix
        if folder:
            separator = "" if folder.endswith(("/", "\\")) else "/"
            prefix = folder + separator + prefix
        # Resolve only the fixed prefix before escaping it. Absolute-path resolution can add
        # literal braces from the working directory; only declared key fields remain unescaped.
        prefix = fsspec_abspath(prefix or ".")
        separator = "" if prefix.endswith(("/", "\\")) else "/"
        template = _escape_literal(prefix) + separator + "".join(pieces)
        return _BoundTemplate(template, self, name)


class _BoundTemplate:
    """Bind a direct key-capture pattern to a canonical template and discovery glob."""

    def __init__(self, template: str, codec: _TemplateCodec, name: str) -> None:
        self.template = template
        self.codec = codec
        self.name = name
        self._literals = [""]
        self._fields: list[str] = []
        discovery: list[str] = []
        for literal, field, spec, _ in string.Formatter().parse(template):
            self._literals[-1] += literal
            discovery.append(glob.escape(literal))
            if field is None:
                continue
            self._fields.append(field)
            self._literals.append("")
            discovery.append("*")
        self.pattern = "".join(discovery)

    def _values(self, key: _PartitionKey) -> dict[str, str | int]:
        self.codec.normalize(key)
        values = (key,) if len(self.codec.keys) == 1 else key
        assert isinstance(values, tuple)
        return dict(zip(self.codec.keys, cast(tuple[str | int, ...], values)))

    def path_for_key(self, key: _PartitionKey) -> str:
        """Format a validated scalar or tuple key into its captured destination."""
        return self.template.format_map(self._values(key))

    def key_for_path(self, path: str) -> _PartitionKey | None:
        """Capture keys directly and reject reserved separators or noncanonical formatting."""
        if not path.startswith(self._literals[0]):
            return None
        position = len(self._literals[0])
        values: dict[str, str | int] = {}
        for index, field in enumerate(self._fields):
            following = self._literals[index + 1]
            if index == len(self._fields) - 1:
                # A fixed extension can also occur inside the final key. Strip it once
                # from the right, preserving keys such as "report.csv" under "{key}.csv".
                if not path.endswith(following):
                    return None
                end = len(path) - len(following)
            else:
                # Separator characters are reserved, so only the first boundary can be valid.
                # Never search alternative splits when a later component fails to match.
                end = path.find(following, position + 1)
                if end < 0:
                    return None
            raw = path[position:end]
            if not raw or any(character in raw for character in "/\\\x00"):
                return None
            if self.codec.types[field] is int:
                if re.fullmatch(r"-?[0-9]+", raw) is None:
                    return None
                values[field] = int(raw)
            else:
                values[field] = raw
            position = end + len(following)
        ordered = tuple(values[field] for field in self.codec.keys)
        key = ordered[0] if len(ordered) == 1 else ordered
        if self.path_for_key(key) != path:
            raise ValueError(
                f"Catalog field {self.name!r}: noncanonical partition filename {path!r}"
            )
        return key


class _TemplatePartitionField(PartitionField):
    """Template identity and naming on the existing partition lifecycle."""

    constructor_name = "partition_template_field"

    def __init__(
        self,
        template: str,
        *,
        partition_keys: tuple[str, ...],
        reader: Callable[[str], Any] | None,
        writer: Callable[[Any, str], None] | None,
        format: FileFormat[str, Any] | None,
        mode: Literal["read", "write", "both"],
        log: bool,
    ) -> None:
        self._codec = _TemplateCodec(template, partition_keys)
        super().__init__(template, reader=reader, writer=writer, format=format, mode=mode, log=log)

    @override
    def get_format_params(self, annotation: Any = None) -> frozenset[str]:
        return frozenset(self._codec.parameters)

    @override
    def path_spec(self, name: str) -> PathTemplate:
        return PathTemplate(self._codec.context_template, name)

    @override
    def read_map(
        self,
        context: CatalogContext,
        name: str,
        reader: Callable[[str], Any] | None,
        writable: bool,
    ) -> PartitionMap[Any, Any]:
        bound = self._codec.bind(context, name)
        paths: dict[_PartitionKey, str] = {}
        if reader is not None:
            for path in fsspec_glob(bound.pattern):
                key = bound.key_for_path(path)
                if key is not None:
                    if key in paths:
                        raise ValueError(f"Multiple files identify partition {key!r}")
                    paths[key] = path
        return PartitionMap(
            paths,
            reader,
            create_path=bound.path_for_key if writable else None,
            key_normalizer=self._codec.normalize,
        )

    @override
    def export_target(
        self,
        value: PartitionMap[Any, Any],
        context: CatalogContext,
        name: str,
    ) -> Callable[[Any, str], str]:
        bound = self._codec.bind(context, name)
        return lambda key, source: bound.path_for_key(key)
