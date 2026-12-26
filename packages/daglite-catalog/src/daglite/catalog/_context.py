"""Explicit catalog parameters and filesystem path resolution."""

from __future__ import annotations

import re
import string
import types
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class CatalogContext:
    """Template parameters and their enclosing folder prefix, stored separately."""

    parameters: Mapping[str, Any]
    folder_prefix: str | None = None


def collect_format_params(template: str) -> frozenset[str]:
    """Extract named template parameters, rejecting positional fields."""
    params: set[str] = set()
    for _, field_name, _, _ in string.Formatter().parse(template):
        if field_name is None:
            continue
        bare = field_name.split(".")[0].split("[")[0]
        if bare == "" or bare.isdigit():
            raise ValueError(
                f"Positional format fields {{{{0}}}}, {{{{1}}}}, {{{{}}}} are not allowed in "
                f"catalog field path templates. Use named fields like {{{{name}}}} instead. "
                f"Template: {template!r}"
            )
        params.add(bare)
    return frozenset(params)


def is_absolute_path(path: str) -> bool:
    """Recognize local absolute, Windows drive-qualified, and URI paths on every OS."""
    return path.startswith(("/", "\\")) or bool(re.match(r"^[a-zA-Z][a-zA-Z0-9+.-]*:", path))


@dataclass(frozen=True)
class PathTemplate:
    """Resolve a filesystem field's path and decide whether export can redirect it."""

    template: str
    field_name: str
    is_folder: bool = False

    def can_export(self, context: CatalogContext) -> bool:
        """Allow parameterized destinations or relative paths beneath a folder prefix."""
        return bool(collect_format_params(self.template)) or (
            context.folder_prefix is not None and not is_absolute_path(self.template)
        )

    def check(self, context: CatalogContext) -> None:
        """Check folder-scoped file/glob paths without reading or writing anything."""
        if context.folder_prefix is not None and not self.is_folder:
            self.resolve(context)

    def resolve(self, context: CatalogContext) -> str:
        """Format the path, enforce folder rules, and prepend the enclosing prefix."""
        try:
            path = self.template.format_map(context.parameters)
        except KeyError as exc:
            raise KeyError(
                f"Catalog field {self.field_name!r}: missing key {exc} in template "
                f"{self.template!r}. Available context keys: {sorted(context.parameters)}."
            ) from exc
        prefix = context.folder_prefix
        absolute = is_absolute_path(path)
        if prefix is not None and absolute and not self.is_folder:
            raise ValueError(
                f"Catalog field {self.field_name!r}: absolute path {path!r} is not allowed in a "
                f"folder-rooted catalog. Use a relative file or glob path; set the absolute "
                f"root on folder_field() instead."
            )
        if not prefix or absolute:
            return path
        if prefix.endswith("://"):
            return prefix + path
        return prefix.rstrip("/\\") + "/" + path

    def child_context(self, parent: CatalogContext) -> CatalogContext:
        """Resolve a folder prefix while preserving the user's template parameters."""
        return CatalogContext(types.MappingProxyType(dict(parent.parameters)), self.resolve(parent))
