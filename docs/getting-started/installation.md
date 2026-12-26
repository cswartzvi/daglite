# Installation

Both packages support Python 3.11 and later. Choose the installation that fits your application.

| Use case | Install | Python import |
| --- | --- | --- |
| Tasks, workflows, and the CLI | `pip install daglite` | `from daglite import task, workflow` |
| Standalone catalogs | `pip install daglite-catalog` | `from daglite.catalog import Catalog` |
| Workflows with catalogs | `pip install 'daglite[catalog]'` | Both imports above |

The catalog uses Pydantic for validation. A workflow-only install runs without it.
Both catalog installations use the same `daglite.catalog` and `daglite.integrations`
imports and preserve the `daglite.catalog` logger prefix. If you previously installed
Pydantic alongside `daglite` to use catalogs, install `daglite[catalog]` now.

For Pandera validation in workflows, install `daglite[catalog,pandera,pandas]`
or `daglite[catalog,pandera,polars]` for your dataframe backend.

## Try the workspace before release

From the repository root, run one of these commands to install the local packages in `.venv`.

| Use case | Command |
| --- | --- |
| Workflows only | `uv sync --no-default-groups` |
| Catalogs only | `uv sync --no-default-groups --package daglite-catalog` |
| Both | `uv sync --no-default-groups --extra catalog` |

Use `uv run --no-sync python` to try the selected installation without changing the environment.

See [Catalogs](../user-guide/catalogs.md) for an example and options for dataframe validation.
