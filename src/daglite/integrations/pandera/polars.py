"""Polars specific support for Pandera integration."""

from __future__ import annotations

try:
    import polars as pl
    from pandera.polars import DataFrameModel
    from pandera.polars import DataFrameSchema
except ImportError as exc:  # pragma: no cover
    raise ImportError(
        "Pandera's Polars backend is required for 'daglite.integrations.pandera.polars'. "
        "Please install it with 'pip install daglite[pandera,polars]'."
    ) from exc

__all__ = ["to_polars_schema"]


def to_polars_schema(schema_or_model: DataFrameSchema | type[DataFrameModel]) -> pl.Schema:
    """
    Extracts ordered column names and Polars dtypes from a Pandera schema or model.

    Checks, nullability, optional columns, and other Pandera constraints are not represented
    in the result. A schema-wide dtype takes precedence over individual column dtypes.
    Regex columns require a concrete dataframe to resolve their names and are not supported.

    Args:
        schema_or_model: Pandera schema or dataframe model to convert.

    Returns:
        A Polars schema using Pandera's resolved native dtypes, in declared column order.

    Raises:
        TypeError: If the input is not a Polars Pandera model class or schema instance.
        ValueError: If a column uses a regex name or has no resolved dtype.

    Examples:
        >>> import pandera.polars as pa
        >>> dict(to_polars_schema(pa.DataFrameSchema({"value": pa.Column(int)})))
        {'value': Int64}
    """
    error_message = (
        "Expected a pandera.polars.DataFrameModel subclass or "
        "pandera.polars.DataFrameSchema instance."
    )

    # We need to accept both model classes and schema instances
    if isinstance(schema_or_model, type):
        if not issubclass(schema_or_model, DataFrameModel):
            raise TypeError(error_message)
        schema = schema_or_model.to_schema()
    elif isinstance(schema_or_model, DataFrameSchema):
        schema = schema_or_model
    else:
        raise TypeError(error_message)

    dtypes = {}
    for name, column in schema.columns.items():
        if column.regex:
            raise ValueError(f"Cannot resolve regex column {name!r} without a dataframe.")
        dtype = schema.dtype if schema.dtype is not None else column.dtype
        if dtype is None:
            raise ValueError(f"Column {name!r} has no dtype; a Polars schema requires one.")
        dtypes[name] = dtype.type
    return pl.Schema(dtypes)
