"""Static checks for Pandera-validated pandas catalog fields."""

from typing import Annotated, assert_type

import pandas as pd
import pandera.pandas as pa

from daglite.catalog import Catalog
from daglite.catalog import catalog_field
from daglite.catalog.integrations.pandera import PanderaValidator


def check_pandas() -> None:
    validator = PanderaValidator(pa.DataFrameSchema())

    class Inputs(Catalog):
        frame: Annotated[pd.DataFrame, validator] = catalog_field(reader=lambda _: pd.DataFrame())

    assert_type(Inputs.load().frame, pd.DataFrame)
