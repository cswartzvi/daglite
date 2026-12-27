"""Static checks for Pandera-validated Polars catalog fields."""

from typing import Annotated, assert_type

from daglite.catalog import Catalog
from daglite.catalog import catalog_field
from daglite.catalog.integrations.pandera import PanderaValidator


def check_polars() -> None:
    # Doctest collection imports this module even when Polars is unavailable.
    import pandera.polars as pa
    import polars as pl

    validator = PanderaValidator(pa.DataFrameSchema())

    class Inputs(Catalog):
        eager: Annotated[pl.DataFrame, validator] = catalog_field(reader=lambda _: pl.DataFrame())
        lazy: Annotated[pl.LazyFrame, validator] = catalog_field(reader=lambda _: pl.LazyFrame())

    inputs = Inputs.load()
    assert_type(inputs.eager, pl.DataFrame)
    assert_type(inputs.lazy, pl.LazyFrame)
