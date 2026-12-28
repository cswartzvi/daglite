"""Dataframe comparisons shared by Pandera and the final catalog validation check."""

from __future__ import annotations

import sys
from typing import Any


def frame_changed(original: Any, checked: Any) -> bool:
    """Detect changes to native frames without importing optional backends."""
    if original is checked:
        return False
    # A native frame's backend is already loaded. Check the actual classes so
    # unrelated objects with similar attributes keep their own validation rules.
    pandas = sys.modules.get("pandas")
    if isinstance(original, getattr(pandas, "DataFrame", ())):
        return not _same_pandas_frame(original, checked)
    polars = sys.modules.get("polars")
    if isinstance(original, (getattr(polars, "DataFrame", ()), getattr(polars, "LazyFrame", ()))):
        return not _same_polars_frame(original, checked)
    return False


def _same_pandas_frame(original: Any, checked: Any) -> bool:
    # pandas equality ignores changes to index and column label dtypes.
    for left, right in zip(original.axes, checked.axes):
        if not left.identical(right):
            return False
        if hasattr(left, "dtypes") and not left.dtypes.equals(right.dtypes):
            return False  # MultiIndex levels
    return original.equals(checked)


def _same_polars_frame(original: Any, checked: Any) -> bool:
    """Check dtypes separately because Polars can consider distinct numeric dtypes equal."""
    from polars import LazyFrame
    from polars import Object

    schema = original.collect_schema()
    if schema != checked.collect_schema():
        return False
    if isinstance(original, LazyFrame):
        return True
    if Object not in schema.values():
        return original.equals(checked)
    # Polars reports even unchanged Object columns as unequal. Compare references
    # so revalidation doesn't invoke arbitrary Python equality methods.
    return original.height == checked.height and all(
        all(a is b for a, b in zip(original[name], checked[name]))
        if dtype == Object
        else original[name].equals(checked[name])
        for name, dtype in schema.items()
    )
