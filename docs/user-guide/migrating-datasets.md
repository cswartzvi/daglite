# Migrating datasets to catalogs

If you’re upgrading a workflow from Daglite `0.9.0b6`, install `daglite[catalog]` to get both packages. For data access alone, install `daglite-catalog`. See [Installation](../getting-started/installation.md) for commands to try the split from a source checkout.

Declare inputs and outputs as typed catalog fields. Load the catalog with the paths or template parameters for the current run. Read an input by accessing its field, and persist an output by assigning to its field and calling `save()`.

| In `0.9.0b6` | In the catalog API |
| --- | --- |
| `load_dataset(key, return_type, ...)` | Declare a `file_field` with a reader and annotate it with the expected Python type. The catalog loads and validates it on first access. |
| `save_dataset(key, value, ...)` or `@task(dataset=..., dataset_format=...)` | Declare a field with a writer. Assign the task result and call `save()` where the workflow should persist it, including on cache hits. |
| `session(dataset_store=...)`, the task's `dataset_store` override, or `DAGLITE_DATASET_STORE` | Pass explicit path parameters to `Catalog.load()`. Use `folder_field` for a group of files under a common root or `save_to()` to export to another destination. |
| Dataset subclasses, format entry points, and dataset storage drivers | Supply readers and writers directly or package them in a reusable `FileFormat`. The file handler owns format options and directory creation. |
| Dataset load and save hooks | Put application-specific behavior in the reader or writer. Catalog lifecycle callbacks are planned separately. |

This workflow saves a task result as JSON.

```python
import json
from pathlib import Path

from daglite import task, workflow
from daglite.catalog import Catalog, file_field


def write_json(values: list[int], path: str) -> None:
    Path(path).write_text(json.dumps(values), encoding="utf-8")


class Output(Catalog):
    values: list[int] = file_field("{path}", writer=write_json, mode="write")


@task(cache=True)
def square(values: list[int]) -> list[int]:
    return [value**2 for value in values]


@workflow
def transform(values: list[int], path: str) -> None:
    output = Output.load({"path": path})
    output.values = square(values)
    output.save()


transform(values=[1, 2, 3], path="squared.json")
```

When a writer fails, `save()` raises `CatalogSaveError` at the call site. Its `failed_field` and `completed_fields` identify the failed write and any writes that already finished, and the original exception is available as `__cause__`.

Existing files stay in place. Use a reader for the file's existing format, or use the published `0.9.0b6` in a separate environment to export legacy data to a format your new catalog can read. See [Catalogs](catalogs.md) for more examples.
