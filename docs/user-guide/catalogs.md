# Catalogs

A catalog declares where data comes from and where it can be saved. Fields load on first access, validate against their type annotations, and cache their values. Install `daglite-catalog` to use catalogs in any Python application without the Daglite workflow runtime.

```sh
pip install daglite-catalog
```

For workflows with catalogs, install `daglite[catalog]`. Both installations support the
same imports. See [Installation](../getting-started/installation.md#try-the-workspace-before-release)
to try the local packages before release.

## Read inputs and save an output

```python
from pathlib import Path

from daglite.catalog import Catalog, file_field


def read_measurements(path: str) -> list[int]:
    return [int(line) for line in Path(path).read_text().splitlines()]


def write_total(total: int, path: str) -> None:
    Path(path).write_text(f"{total}\n")


class Measurements(Catalog):
    readings: list[int] = file_field("{root}/readings.txt", reader=read_measurements, mode="read")
    total: int = file_field("{root}/total.txt", writer=write_total, mode="write")


data = Measurements.load({"root": "data"})
data.total = sum(data.readings)
data.save()
```

Here, `data/readings.txt` contains one integer per line. Loading the catalog binds the paths. Reading `data.readings` opens the input file, and `data.save()` writes the assigned total. Calling `save_to({"root": "another-directory"})` exports writable values to a different location. Readers and writers own any directory creation and file format details.

Ordinary saves validate the selected values before writing. If a later writer fails, `CatalogSaveError` reports the failed field and the fields that already completed. Use `catalog_field()` for callable readers or writers that take the catalog parameters directly, and `catalog_validator()` to validate across fields.

Reads and assignments can normalize values. Once a field or partition is cached, `validate()`, `save()` and `save_to()` check the object you hold. For example, if a string constraint strips whitespace and you append `" two "` to a cached list, validation fails before any writer runs. You can fix the entry in place or reassign the list to apply the constraint again.

Pydantic models follow their own `revalidate_instances` setting. Set it to `"always"` on the model to recheck mutated instances. When Pydantic rebuilds a model, the catalog compares its declared fields and extras, including fields excluded from serialization.

## Organize related files

Use `subcatalog_field()` to group fields under a shared context. Use `folder_field()` to give a child catalog a path prefix. Within a folder, file paths and glob patterns are relative to that prefix.

`partition_field()` discovers files from a glob. `partition_template_field()` uses typed keys extracted from filenames, such as the integer year in `report-{year:04d}.csv`. Both expose a `PartitionMap` whose values load on demand. Writing a new partition requires a writer and a destination that the declaration can resolve. The map preserves the original path or template key during a save.

## Validate DataFrames

Install `daglite-catalog[pandera,pandas]` or `daglite-catalog[pandera,polars]` for the backend you use.
The catalog loads Pandera only when you import `daglite.catalog.pandera`.
Wrap a native dataframe type in `Annotated` to keep that type in the catalog's public interface.

Use standard CPython for the Polars extra on Python 3.14. Polars 2.2 does not publish a wheel for the free-threaded Python 3.14 build.

```python
from typing import Annotated

import pandas as pd
import pandera.pandas as pa

from daglite.catalog import Catalog, file_field
from daglite.catalog.formats.pandas import pandas_csv
from daglite.catalog.pandera import PanderaValidator


class ReadingSchema(pa.DataFrameModel):
    reading: int = pa.Field(ge=0)


Readings = Annotated[pd.DataFrame, PanderaValidator(ReadingSchema)]


class ReadingFiles(Catalog):
    readings: Readings = file_field("{root}/readings.csv", format=pandas_csv, mode="read")
```

Pandera can coerce types and filter columns on read or assignment. When rechecking a cached frame, the catalog disables `inplace=True` and checks both Pandera's result and the result of any later validators. If you add a column that `strict="filter"` or a Pydantic `AfterValidator` would remove, validation fails and the column stays in the cached frame.

With Polars, use the corresponding Pandera backend and reader. For a `LazyFrame`, the catalog compares schemas without collecting rows. Changes to row values alone are outside that check.

```python
from typing import Annotated

import pandera.polars as pa
import polars as pl

from daglite.catalog import Catalog, file_field
from daglite.catalog.pandera import PanderaValidator


schema = pa.DataFrameSchema({"reading": pa.Column(int, pa.Check.ge(0))})
Readings = Annotated[pl.DataFrame, PanderaValidator(schema)]


class PolarsReadingFiles(Catalog):
    readings: Readings = file_field("{root}/readings.csv", reader=pl.read_csv, mode="read")
```

## Migrating experimental validation helpers

If you used the experimental helpers in an earlier checkout, import `PanderaValidator` as shown above.
The old import paths have no aliases. Pydantic still validates catalog fields automatically.

- For the former call-validation preset, use `@pydantic.validate_call(config=pydantic.ConfigDict(arbitrary_types_allowed=True), validate_return=True)`.
- For standalone Pandera validation, use `schema.validate(df)` or `df.pipe(schema.validate)`.
- If you used `to_polars_schema`, define a `pl.Schema` explicitly. The catalog no longer converts Pandera schemas to Polars schemas.
