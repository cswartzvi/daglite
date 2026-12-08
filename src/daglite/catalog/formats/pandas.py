"""Pandas-specific catalog field constructors."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    import pandas as pd

from daglite.catalog.formats._base import FileFormat


def _read_csv(path: str, **kwargs: Any) -> pd.DataFrame:
    try:
        import pandas as pd
    except ImportError as exc:
        raise ImportError(
            "pandas is required to read CSV files with the pandas_csv format. "
            "Install it with: pip install daglite[pandas]"
        ) from exc

    return pd.read_csv(path, **kwargs)


def _write_csv(value: pd.DataFrame, path: str, **kwargs: Any) -> None:
    options: dict[str, Any] = {"index": False, **kwargs}
    value.to_csv(path, **options)


pandas_csv = FileFormat(name="csv", reader=_read_csv, writer=_write_csv)
