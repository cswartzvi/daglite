"""Pandera validation for native dataframe types."""

from __future__ import annotations

from typing import Any, TypeVar, cast, final

from daglite.integrations._pydantic import GetCoreSchemaHandler
from daglite.integrations._pydantic import InstanceOf

try:
    from pandera.api.dataframe.container import DataFrameSchema
    from pandera.api.dataframe.model import DataFrameModel
    from pandera.errors import SchemaError
    from pandera.errors import SchemaErrors
except ImportError as exc:  # pragma: no cover
    raise ImportError(
        "The 'pandera' library is required for 'daglite.integrations.pandera'. "
        "Please install it with 'pip install daglite[pandera]'."
    ) from exc

from pydantic_core import CoreSchema
from pydantic_core import core_schema as _core_schema

T = TypeVar("T")

__all__ = ["PanderaValidator", "validate"]


def _check_schema(
    schema: type[DataFrameModel] | DataFrameSchema[Any],
) -> type[DataFrameModel] | DataFrameSchema[Any]:
    """Require a Pandera model class or schema instance without importing a backend."""
    if not (
        isinstance(schema, DataFrameSchema)
        or (isinstance(schema, type) and issubclass(schema, DataFrameModel))
    ):
        raise TypeError(
            "schema must be a pandera DataFrameModel subclass or DataFrameSchema instance."
        )
    return schema


@final
class PanderaValidator:
    """
    Validate a native dataframe using a Pandera model class or schema instance.

    Use as `Annotated` metadata to preserve the native dataframe type for static analysis.
    Supports dataframe backends such as pandas and polars without importing them. The schema
    must match the annotated dataframe's backend.

    Validation returns Pandera's result, including any coercion or filtering configured on the
    schema. Pandera validation errors are converted to `ValueError` for Pydantic; other exceptions
    are not intercepted.

    This adapter validates Python objects. It does not define JSON input, JSON serialization,
    or JSON schema generation for native dataframes.

    Args:
        schema: A Pandera `DataFrameModel` subclass or `DataFrameSchema` instance.
        **validate_kwargs: Keyword arguments forwarded to `schema.validate()`, such as `lazy`,
            `head`, `tail`, `sample`, and `inplace`.

    Examples:
        >>> from typing import Annotated
        >>> import pandas as pd
        >>> import pandera.pandas as pa
        >>> from pydantic import TypeAdapter
        >>> class SensorSchema(pa.DataFrameModel):
        ...     reading: int = pa.Field(ge=0)
        >>> SensorDf = Annotated[pd.DataFrame, PanderaValidator(SensorSchema)]
        >>> df = pd.DataFrame({"reading": [1, 2]})
        >>> TypeAdapter(SensorDf).validate_python(df).equals(df)
        True
        >>> schema = pa.DataFrameSchema({"reading": pa.Column(int, pa.Check.ge(0))})
        >>> SensorDfLazy = Annotated[pd.DataFrame, PanderaValidator(schema, lazy=True)]
        >>> TypeAdapter(SensorDfLazy).validate_python(df).equals(df)
        True
    """

    def __init__(
        self,
        schema: type[DataFrameModel] | DataFrameSchema[Any],
        **validate_kwargs: Any,
    ) -> None:
        self._schema = _check_schema(schema)
        self._validate_kwargs = validate_kwargs

    def __get_pydantic_core_schema__(
        self,
        source_type: Any,
        handler: GetCoreSchemaHandler,
    ) -> CoreSchema:
        return _core_schema.no_info_after_validator_function(
            self._validate,
            handler(InstanceOf[source_type]),
        )

    def _validate(self, value: Any) -> Any:
        """Validates while translating only Pandera validation failures for Pydantic."""
        try:
            return validate(value, self._schema, **self._validate_kwargs)
        except SchemaErrors as exc:
            raise ValueError("\n".join(str(error) for error in exc.schema_errors)) from exc
        except SchemaError as exc:
            raise ValueError(str(exc)) from exc


def validate(
    df: T,
    schema_or_model: type[DataFrameModel] | DataFrameSchema[Any],
    *,
    head: int | None = None,
    tail: int | None = None,
    sample: int | None = None,
    random_state: int | None = None,
    lazy: bool = False,
    inplace: bool = False,
) -> T:
    """
    Validate a native dataframe against a Pandera schema or model.

    Suitable for ``df.pipe(validate, schema_or_model)``. Static analysis retains the input's
    native dataframe type rather than Pandera's schema-parameterized subtype. Pandera's result
    is returned, including coercion and filtering; custom dataframe subclasses are not
    guaranteed to survive these operations. Native Pandera exceptions propagate unchanged.

    For Polars LazyFrames, Pandera defaults to schema-level checks. ``lazy=True`` aggregates
    validation errors; it does not select Polars lazy execution or enable data-level checks.

    Args:
        df: DataFrame to validate.
        schema_or_model: Schema or model to validate against.
        head: Validate first n rows. Rows overlapping with `tail` or `sample` are de-duplicated.
        tail: Validate last n rows. Rows overlapping with `head` or `sample` are de-duplicated.
        sample: Validate a random sample of rows. Rows overlapping with `head` or `tail` are
            de-duplicated.
        random_state: Random seed for sampling.
        lazy: If True, lazily evaluates dataframe against all validation checks and raises a
            `SchemaErrors`. Otherwise raises `SchemaError` as soon as one fails.
        inplace: If True, applies coercion to the original dataframe, otherwise returns a copy.

    Returns:
        The validated dataframe, preserving its native backend and eager or lazy frame kind.

    Raises:
        TypeError: If the schema is not a Pandera model class or schema instance.

    Examples:
        >>> import pandas as pd
        >>> import pandera.pandas as pa
        >>> schema = pa.DataFrameSchema({"value": pa.Column(int, coerce=True)})
        >>> pd.DataFrame({"value": ["1", "2"]}).pipe(validate, schema)["value"].tolist()
        [1, 2]
    """
    schema = _check_schema(schema_or_model)
    return cast(
        T,
        schema.validate(
            df,
            head=head,
            tail=tail,
            sample=sample,
            random_state=random_state,
            lazy=lazy,
            inplace=inplace,
        ),
    )
