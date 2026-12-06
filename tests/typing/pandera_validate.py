"""Static checks that Pandera validation retains native dataframe annotations."""

from __future__ import annotations

from typing import assert_type

import pandas as pd
import pandera.pandas as pa_pandas
import pandera.polars as pa_polars
import polars as pl

from daglite.integrations.pandera import validate


def check_pandas(df: pd.DataFrame, schema: pa_pandas.DataFrameSchema) -> None:
    assert_type(validate(df, schema), pd.DataFrame)
    assert_type(df.pipe(validate, schema), pd.DataFrame)  # ty: ignore[type-assertion-failure]


def check_polars(df: pl.DataFrame, schema: pa_polars.DataFrameSchema) -> None:
    assert_type(validate(df, schema), pl.DataFrame)
    assert_type(df.pipe(validate, schema), pl.DataFrame)  # ty: ignore[type-assertion-failure]


def check_polars_lazy(df: pl.LazyFrame, schema: pa_polars.DataFrameSchema) -> None:
    assert_type(validate(df, schema), pl.LazyFrame)
    assert_type(df.pipe(validate, schema), pl.LazyFrame)  # ty: ignore[type-assertion-failure]
