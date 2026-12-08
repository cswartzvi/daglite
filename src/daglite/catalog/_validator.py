"""Cross-field validator decorator for Catalog subclasses."""

from __future__ import annotations

from typing import Callable

_VALIDATOR_META_ATTR = "__daglite_catalog_validators__"


class CatalogValidatorInfo:
    """
    Metadata stamped on a method by `@catalog_validator`.

    Args:
        field: Name of the catalog field that triggers this validator on first load.
        requires: Other catalog fields that must be loaded before validation runs.
        func: The validator method (unbound).
    """

    __slots__ = ("field", "requires", "func")

    def __init__(self, field: str, requires: tuple[str, ...], func: Callable[..., None]) -> None:
        self.field = field
        self.requires = requires
        self.func = func

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, CatalogValidatorInfo):  # pragma: no branch
            return NotImplemented  # pragma: no cover
        return (
            self.field == other.field
            and self.requires == other.requires
            and self.func is other.func
        )

    def __hash__(self) -> int:  # pragma: no cover
        return hash((self.field, self.requires, id(self.func)))


def catalog_validator(
    field: str, *, requires: list[str]
) -> Callable[[Callable[..., None]], Callable[..., None]]:
    """
    Declares a cross-field validator that fires when *field* is first loaded.

    The decorated method receives the primary field value and all required dependency
    fields as keyword arguments whose names match the field names.  Raise any exception
    to signal a validation failure.

    Dependencies listed in *requires* are loaded and cached automatically before the
    primary field is loaded, so they are always available when the validator runs.  If
    a dependency is already cached it is not re-read.

    Args:
        field: Name of the catalog field whose first load triggers this validator.
        requires: Names of other catalog fields needed by the validator.

    Returns:
        A decorator that stamps `CatalogValidatorInfo` metadata on the method and
        returns it unchanged.

    Examples:
        >>> from daglite.catalog import Catalog, catalog_field, catalog_validator
        >>> def load_names(ctx):
        ...     return ["alice", "bob"]
        >>> def load_refs(ctx):
        ...     return ["alice"]
        >>> class MyData(Catalog):
        ...     names: list = catalog_field(reader=load_names)
        ...     refs: list = catalog_field(reader=load_refs)
        ...
        ...     @catalog_validator("refs", requires=["names"])
        ...     def check_refs(self, refs, names):
        ...         bad = set(refs) - set(names)
        ...         if bad:
        ...             raise ValueError(f"Unknown refs: {bad}")
        >>> data = MyData.load(None)
        >>> data.refs
        ['alice']
    """

    def decorator(func: Callable[..., None]) -> Callable[..., None]:
        # Stamp the validator metadata on the function (can be multiple validators per function).
        existing: list[CatalogValidatorInfo] = getattr(func, _VALIDATOR_META_ATTR, [])
        info = CatalogValidatorInfo(field=field, requires=tuple(requires), func=func)
        setattr(func, _VALIDATOR_META_ATTR, [*existing, info])
        return func

    return decorator
