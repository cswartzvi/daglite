"""Native Pydantic adapters for catalog field annotations."""

from __future__ import annotations

from typing import Any

_INSTALL = (
    "Pydantic >=2.12,<3 is required. Run pip install daglite-catalog "
    "or pip install 'daglite[catalog]'."
)

try:
    from pydantic import ConfigDict
    from pydantic import PydanticUserError
    from pydantic import TypeAdapter
    from pydantic.version import version_short
except ImportError as exc:
    raise ImportError(_INSTALL) from exc

major, minor = map(int, version_short().split("."))
if major != 2 or minor < 12:
    raise ImportError(_INSTALL)


def make_type_adapter(annotation: Any) -> TypeAdapter[Any]:
    """Allow arbitrary field types while respecting types with their own configuration."""
    try:
        return TypeAdapter(annotation, config=ConfigDict(arbitrary_types_allowed=True))
    except PydanticUserError as exc:
        if exc.code != "type-adapter-config-unused":
            raise
        return TypeAdapter(annotation)
