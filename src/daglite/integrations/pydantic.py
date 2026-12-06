"""
Pydantic call validation with defaults for data-processing functions.

`validate` is a preset of `pydantic.validate_call`. It enables
`arbitrary_types_allowed=True` and `validate_return=True` and raises native Pydantic
errors. Arbitrary types receive instance checks; dataframe content validation requires
schema metadata such as `PanderaValidator`.

Passing `config=` replaces the entire preset configuration rather than merging it.
Return validation may coerce results and repeat dataframe checks performed on inputs.

Examples:
    >>> from daglite.integrations.pydantic import validate
    >>> @validate
    ... def add(a: int, b: int) -> int:
    ...     return a + b
    >>> add(1, 2)
    3
    >>> @validate(validate_return=False)
    ... def unchecked_result() -> int:
    ...     return "unchecked"
    >>> unchecked_result()
    'unchecked'
"""

from __future__ import annotations

from collections.abc import Callable
from functools import partial
from typing import Any, Protocol, TypeVar, cast, overload

from daglite.integrations._pydantic import ConfigDict
from daglite.integrations._pydantic import validate_call as _validate_call

__all__ = ["validate"]

_F = TypeVar("_F", bound=Callable[..., Any])


class _Validate(Protocol):
    """Preserve decorated signatures for both forms of the call-validation preset."""

    @overload
    def __call__(
        self,
        func: _F,
        /,
        *,
        config: ConfigDict | None = ...,
        validate_return: bool = True,
    ) -> _F: ...

    @overload
    def __call__(
        self,
        func: None = None,
        /,
        *,
        config: ConfigDict | None = ...,
        validate_return: bool = True,
    ) -> Callable[[_F], _F]: ...


# Keep Pydantic's caller-namespace resolution intact for postponed local annotations.
# A callable protocol expresses overloads that partial cannot expose to type checkers.
validate = cast(
    _Validate,
    partial(
        _validate_call,
        config=ConfigDict(arbitrary_types_allowed=True),
        validate_return=True,
    ),
)
"""
Validate function arguments and return values using Pydantic with alternate defaults.

Returns the decorated function, or a decorator when no function is supplied.

Args:
    func (Callable[..., Any] | None): The function to decorate. Omit it to configure a decorator.
    config (ConfigDict | None): Replacement Pydantic configuration. The preset enables arbitrary
        types; explicitly passing ``None`` restores Pydantic's configuration defaults.
    validate_return (bool): Whether to validate and potentially coerce the return value.
        Defaults to True.
"""
