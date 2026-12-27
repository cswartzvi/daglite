"""Pandera validation for native dataframe types."""

from __future__ import annotations

from typing import Any, final

from pydantic import GetCoreSchemaHandler
from pydantic import InstanceOf
from pydantic import ValidationInfo
from pydantic_core import CoreSchema
from pydantic_core import core_schema

from daglite.catalog._validation import CachedValidation

try:
    from pandera.api.dataframe.container import DataFrameSchema
    from pandera.api.dataframe.model import DataFrameModel
    from pandera.errors import SchemaError
    from pandera.errors import SchemaErrors
except ModuleNotFoundError as exc:
    if exc.name != "pandera":
        raise
    raise ImportError(
        "Pandera is required for 'daglite.catalog.pandera'. "
        "Run pip install 'daglite-catalog[pandera]'."
    ) from exc

__all__ = ["PanderaValidator"]


@final
class PanderaValidator:
    """
    Validate a native dataframe using a Pandera model class or schema instance.

    Use as `Annotated` metadata to preserve the native dataframe type for static analysis.
    The schema must match the annotated dataframe's backend. For Polars LazyFrames, Pandera
    checks the schema by default. The `lazy` option controls error aggregation.

    Reads and assignments apply the schema's coercion and filtering. When a catalog rechecks
    a cached frame, it disables `inplace` and rejects changes to the frame. For Polars
    LazyFrames, the catalog compares schemas without collecting rows. The adapter translates
    Pandera validation failures to `ValueError` for Pydantic. Other exceptions propagate unchanged.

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
        if not (
            isinstance(schema, DataFrameSchema)
            or (isinstance(schema, type) and issubclass(schema, DataFrameModel))
        ):
            raise TypeError(
                "schema must be a pandera DataFrameModel subclass or DataFrameSchema instance."
            )
        self._schema = schema
        self._validate_kwargs = validate_kwargs

    def __get_pydantic_core_schema__(
        self,
        source_type: Any,
        handler: GetCoreSchemaHandler,
    ) -> CoreSchema:
        return core_schema.with_info_after_validator_function(
            self._validate,
            handler(InstanceOf[source_type]),
        )

    def _validate(self, value: Any, info: ValidationInfo) -> Any:
        """Validates while translating only Pandera validation failures for Pydantic."""
        cached = isinstance(info.context, CachedValidation)
        options = self._validate_kwargs
        if cached and options.get("inplace"):
            options = {**options, "inplace": False}
        try:
            result = self._schema.validate(value, **options)
        except SchemaErrors as exc:
            raise ValueError("\n".join(str(error) for error in exc.schema_errors)) from exc
        except SchemaError as exc:
            raise ValueError(str(exc)) from exc

        if not cached:
            return result
        if not _same_frame(value, result):
            raise ValueError("Pandera validation would change a cached dataframe.")
        return value


def _same_frame(original: Any, checked: Any) -> bool:
    """Compare eager frames by content and lazy frames by schema without collecting rows."""
    if original is checked:
        return True
    if hasattr(type(original), "collect_schema"):
        return _same_polars_frame(original, checked)
    # pandas equality ignores changes to index and column label dtypes.
    for left, right in zip(original.axes, checked.axes):
        if not left.identical(right):
            return False
        if hasattr(left, "dtypes") and not left.dtypes.equals(right.dtypes):
            return False  # MultiIndex levels
    return original.equals(checked)


def _same_polars_frame(original: Any, checked: Any) -> bool:
    """Check dtypes separately because Polars can consider distinct numeric dtypes equal."""
    from polars import LazyFrame
    from polars import Object

    schema = original.collect_schema()
    if schema != checked.collect_schema():
        return False
    if isinstance(original, LazyFrame):
        return True
    if Object not in schema.values():
        return original.equals(checked)
    # Polars reports even unchanged Object columns as unequal. Compare references
    # so revalidation doesn't invoke arbitrary Python equality methods.
    return original.height == checked.height and all(
        all(a is b for a, b in zip(original[name], checked[name]))
        if dtype == Object
        else original[name].equals(checked[name])
        for name, dtype in schema.items()
    )
