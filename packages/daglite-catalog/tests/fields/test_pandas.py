"""Tests for daglite.catalog.fields.pandas field constructors."""

from __future__ import annotations

from types import SimpleNamespace
from typing import TYPE_CHECKING

import pytest

from daglite.catalog import Catalog
from daglite.catalog import file_field
from daglite.catalog.formats.pandas import pandas_csv

if TYPE_CHECKING:
    import pandas as pd
else:
    pd = SimpleNamespace(DataFrame=object)


def _import_pandas():
    pandas_module = pytest.importorskip("pandas")
    globals()["pd"] = pandas_module
    return pandas_module


# ---------------------------------------------------------------------------
# TestCsvField
# ---------------------------------------------------------------------------


class TestCsvField:
    def test_reusable_pandas_csv_format(self, tmp_path):
        pd = _import_pandas()
        pd.DataFrame({"a": [1, 2, 3]}).to_csv(tmp_path / "data.csv", index=False)

        class Data(Catalog):
            data: pd.DataFrame = file_field("{base}/data.csv", format=pandas_csv)

        result = Data.load({"base": str(tmp_path)}).data
        assert list(result["a"]) == [1, 2, 3]

    def test_reads_csv_from_context_path(self, tmp_path):
        pd = _import_pandas()
        pd.DataFrame({"a": [1, 2, 3]}).to_csv(tmp_path / "data.csv", index=False)

        class Data(Catalog):
            data: pd.DataFrame = file_field("{base}/data.csv", format=pandas_csv)

        result = Data.load({"base": str(tmp_path)}).data
        assert list(result["a"]) == [1, 2, 3]

    def test_csv_uses_subdirectory_context(self, tmp_path):
        pd = _import_pandas()
        subdir = tmp_path / "sub"
        subdir.mkdir()
        pd.DataFrame({"v": [10]}).to_csv(subdir / "v.csv", index=False)

        class Data(Catalog):
            v: pd.DataFrame = file_field("{base}/v.csv", format=pandas_csv)

        assert list(Data.load({"base": str(subdir)}).v["v"]) == [10]

    def test_write_roundtrip(self, tmp_path):
        pd = _import_pandas()
        original = pd.DataFrame({"col": [1, 2, 3]})

        class Data(Catalog):
            df: pd.DataFrame = file_field("{base}/out.csv", format=pandas_csv)

        data = Data.load({"base": str(tmp_path)})
        data.df = original
        data.save()

        data2 = Data.load({"base": str(tmp_path)})
        assert list(data2.df["col"]) == [1, 2, 3]

    def test_mode_read_skipped_by_save_catalog(self, tmp_path):
        pd = _import_pandas()
        pd.DataFrame({"a": [1]}).to_csv(tmp_path / "a.csv", index=False)

        class Data(Catalog):
            a: pd.DataFrame = file_field("{base}/a.csv", mode="read", format=pandas_csv)

        data = Data.load({"base": str(tmp_path)})
        _ = data.a
        data.save()  # mode="read" — no writer attached; must not raise
