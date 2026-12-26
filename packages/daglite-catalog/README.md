# Daglite Catalog

Declare typed inputs and outputs in ordinary Python. A catalog reads each field on
first access, validates the result with Pydantic, and caches it. You choose when
to save changes. No workflow engine or session is required.

## Installation

Use Python 3.11 or later.

```sh
pip install daglite-catalog
```

To try the standalone package from the Daglite repository before release, run
`uv sync --no-default-groups --package daglite-catalog` from the repository root,
then launch `uv run --no-sync python`.

## Example

```python
from daglite.catalog import Catalog, catalog_field


class Measurements(Catalog):
    readings: list[int] = catalog_field(reader=lambda params: params["values"])


data = Measurements.load({"values": ["3", "7"]})
assert data.readings == [3, 7]
```

Use `file_field` for paths, `folder_field` for related files, and `partition_field`
for collections of files. Pair a reader and writer in a reusable
`daglite.catalog.formats.FileFormat`.

The `daglite.integrations.pydantic.validate` decorator checks function arguments and
return values. For dataframe validation with `daglite.integrations.pandera.PanderaValidator`,
install `daglite-catalog[pandera,pandas]` or `daglite-catalog[pandera,polars]`.
The Polars integration also provides `daglite.integrations.pandera.polars.to_polars_schema`.

To combine catalogs with Daglite workflows, install `daglite[catalog]`. Both
installations provide the same `daglite.catalog` and `daglite.integrations` modules.

See the [catalog guide](https://cswartzvi.github.io/daglite/user-guide/catalogs/)
for examples of file I/O, saving, and schema validation.
