from __future__ import annotations

import pandas as pd
import pandera.pandas as pa_pandas
import pandera.polars as pa
import polars as pl
import pytest

from daglite.integrations.pandera.polars import to_polars_schema


class TestToPolarsSchema:
    @pytest.mark.parametrize("as_model", [True, False], ids=["model", "schema"])
    def test_model_and_schema_preserve_order(self, as_model):
        class Schema(pa.DataFrameModel):
            z: str
            a: int
            b: float

        result = to_polars_schema(Schema if as_model else Schema.to_schema())

        assert result == pl.Schema({"z": pl.String, "a": pl.Int64, "b": pl.Float64})
        assert result.names() == ["z", "a", "b"]

    @pytest.mark.parametrize(
        "dtype",
        [
            pl.Datetime("ns", "UTC"),
            pl.List(pl.Int32),
            pl.Decimal(precision=12, scale=3),
            pl.Struct({"value": pl.Float64}),
        ],
    )
    def test_parameterized_dtype(self, dtype):
        schema = pa.DataFrameSchema({"value": pa.Column(dtype)})

        assert to_polars_schema(schema) == pl.Schema({"value": dtype})

    def test_schema_wide_dtype_takes_precedence(self):
        schema = pa.DataFrameSchema({"a": pa.Column(), "b": pa.Column(str)}, dtype=pl.Int32)

        assert to_polars_schema(schema) == pl.Schema({"a": pl.Int32, "b": pl.Int32})

    def test_empty_schema(self):
        assert to_polars_schema(pa.DataFrameSchema()) == pl.Schema()

    def test_missing_dtype(self):
        with pytest.raises(ValueError, match="Column 'value' has no dtype"):
            to_polars_schema(pa.DataFrameSchema({"value": pa.Column()}))

    def test_regex_column(self):
        schema = pa.DataFrameSchema({"^value_.*": pa.Column(int, regex=True)})

        with pytest.raises(ValueError, match="Cannot resolve regex column"):
            to_polars_schema(schema)

    @pytest.mark.parametrize(
        "schema",
        [
            None,
            object(),
            pa.DataFrameSchema,
            pa_pandas.DataFrameSchema({"value": pa_pandas.Column(int)}),
            pd.DataFrame(),
        ],
    )
    def test_invalid_input(self, schema):
        with pytest.raises(TypeError, match="pandera.polars.DataFrameModel subclass"):
            to_polars_schema(schema)

    def test_non_polars_model(self):
        class Schema(pa_pandas.DataFrameModel):
            value: int

        with pytest.raises(TypeError, match="pandera.polars.DataFrameModel subclass"):
            to_polars_schema(Schema)  # ty: ignore[invalid-argument-type]  # pyright: ignore[reportArgumentType]
