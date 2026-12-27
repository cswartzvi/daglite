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


class CachedValidation(dict[str, Any]):
    """Mark a catalog recheck in Pydantic's per-call validation context."""


def validate_cached(adapter: TypeAdapter[Any], value: Any) -> None:
    """Check a cached value without applying load-time transformations."""
    checked = adapter.validate_python(value, strict=True, context=CachedValidation())
    if _changed(value, checked):
        raise ValueError("Validation would change a cached value. Correct or reassign it first.")


def _changed(value: Any, checked: Any) -> bool:
    """Detect normalization of built-in values, even under strict validation."""
    if value is checked:
        return False
    if type(value) is not type(checked):
        return True
    # Pydantic rebuilds containers. Comparing them directly can call elementwise
    # equality on arrays or consume lazy objects. Pandera checks its own frames.
    if type(value) in (list, tuple):
        return len(value) != len(checked) or any(_changed(a, b) for a, b in zip(value, checked))
    if type(value) is dict:
        return value.keys() != checked.keys() or any(
            _changed(item, checked[key]) for key, item in value.items()
        )
    return (
        type(value) in (str, bytes, bool, int, float, complex, set, frozenset) and value != checked
    )


def make_type_adapter(annotation: Any) -> TypeAdapter[Any]:
    """Allow arbitrary field types while respecting types with their own configuration."""
    try:
        return TypeAdapter(annotation, config=ConfigDict(arbitrary_types_allowed=True))
    except PydanticUserError as exc:
        if exc.code != "type-adapter-config-unused":
            raise
        return TypeAdapter(annotation)
