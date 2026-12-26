"""Native Pydantic adapters for catalog field annotations."""

from __future__ import annotations

from typing import Any

from daglite.integrations._pydantic import ConfigDict
from daglite.integrations._pydantic import PydanticUserError
from daglite.integrations._pydantic import TypeAdapter


def make_type_adapter(annotation: Any) -> TypeAdapter[Any]:
    """Allow arbitrary field types while respecting types with their own configuration."""
    try:
        return TypeAdapter(annotation, config=ConfigDict(arbitrary_types_allowed=True))
    except PydanticUserError as exc:
        if exc.code != "type-adapter-config-unused":
            raise
        return TypeAdapter(annotation)
