"""Tests for Pandera validation of catalog fields."""

from __future__ import annotations

import sys
from importlib import import_module
from typing import Annotated

import pandas as pd
import pandera.pandas as pa
import pytest
from pandera.typing import Series
from pydantic import AfterValidator
from pydantic import BaseModel
from pydantic import BeforeValidator
from pydantic import TypeAdapter
from pydantic import ValidationError

from daglite.catalog import Catalog
from daglite.catalog import catalog_field
from daglite.catalog.pandera import PanderaValidator


class NativeSchema(pa.DataFrameModel):
    a: Series[int] = pa.Field(ge=0, le=10)


def test_missing_pandera_submodule_preserves_original_error(monkeypatch):
    module = "daglite.catalog.pandera"
    missing = "pandera.api.dataframe.container"
    monkeypatch.delitem(sys.modules, module)
    monkeypatch.setitem(sys.modules, missing, None)

    with pytest.raises(ModuleNotFoundError) as error:
        import_module(module)
    assert error.value.name == missing


class TestPanderaValidator:
    @pytest.fixture(params=[NativeSchema, NativeSchema.to_schema()], ids=["model", "schema"])
    def schema(self, request):
        return request.param

    def test_catalog_revalidates_mutated_frame_before_saving(self):
        writes = []

        class Data(Catalog):
            frame: Annotated[pd.DataFrame, PanderaValidator(NativeSchema)] = catalog_field(
                reader=lambda ctx: ctx["frame"],
                writer=lambda frame, ctx: writes.append(frame),
            )

        invalid = Data.load({"frame": pd.DataFrame({"a": [-1]})})
        with pytest.raises(ValidationError, match="greater_than_or_equal_to"):
            _ = invalid.frame

        data = Data.load({"frame": pd.DataFrame({"a": [1]})})
        data.frame.loc[0, "a"] = -1
        with pytest.raises(ValidationError, match="greater_than_or_equal_to"):
            data.save()
        assert not writes

        data.frame.loc[0, "a"] = 2
        data.save()
        assert writes[0].equals(pd.DataFrame({"a": [2]}))

    def test_native_dataframe_accepted(self, schema):
        annotation = Annotated[pd.DataFrame, PanderaValidator(schema)]

        class Payload(BaseModel):
            df: annotation  # pyright: ignore

        df = pd.DataFrame({"a": [1, 2, 3]})
        result = Payload(df=df).df
        assert type(result) is pd.DataFrame
        assert result.equals(df)

    @pytest.mark.parametrize("lazy", [False, True])
    def test_invalid_dataframe_rejected(self, schema, lazy):
        adapter = TypeAdapter(Annotated[pd.DataFrame, PanderaValidator(schema, lazy=lazy)])  # pyright: ignore[reportArgumentType]

        with pytest.raises(ValidationError, match="greater_than_or_equal_to") as exc_info:
            adapter.validate_python(pd.DataFrame({"a": [-1, 99]}))

        if lazy:
            assert "less_than_or_equal_to" in str(exc_info.value)

    @pytest.mark.parametrize("value", ["not a dataframe", {"a": [1]}, None])
    def test_non_dataframe_rejected(self, schema, value):
        adapter = TypeAdapter(Annotated[pd.DataFrame, PanderaValidator(schema)])  # pyright: ignore[reportArgumentType]

        with pytest.raises(ValidationError) as exc_info:
            adapter.validate_python(value)

        assert exc_info.value.errors()[0]["type"] == "is_instance_of"

    def test_optional_annotation(self, schema):
        annotation = Annotated[pd.DataFrame, PanderaValidator(schema)]
        adapter = TypeAdapter(annotation | None)  # pyright: ignore

        assert adapter.validate_python(None) is None
        result = adapter.validate_python(pd.DataFrame({"a": [1]}))
        assert result is not None
        assert result.equals(pd.DataFrame({"a": [1]}))

    def test_validation_options(self, schema):
        df = pd.DataFrame({"a": [1, -1]})
        adapter = TypeAdapter(Annotated[pd.DataFrame, PanderaValidator(schema, head=1)])  # pyright: ignore[reportArgumentType]

        assert adapter.validate_python(df).equals(df)

    def test_coercion_result_returned(self):
        schema = pa.DataFrameSchema({"a": pa.Column(int, coerce=True)})
        adapter = TypeAdapter(Annotated[pd.DataFrame, PanderaValidator(schema)])  # pyright: ignore[reportArgumentType]
        df = pd.DataFrame({"a": ["1", "2"]})

        result = adapter.validate_python(df)

        assert result.equals(pd.DataFrame({"a": [1, 2]}))
        assert df["a"].tolist() == ["1", "2"]

    def test_surrounding_validators_preserved(self, schema):
        calls = []

        def before(value):
            calls.append("before")
            return value

        def after(value):
            calls.append("after")
            return value

        annotation = Annotated[
            pd.DataFrame, BeforeValidator(before), PanderaValidator(schema), AfterValidator(after)
        ]
        TypeAdapter(annotation).validate_python(pd.DataFrame({"a": [1]}))  # pyright: ignore[reportArgumentType]

        assert calls == ["before", "after"]

    def test_invalid_options_propagate(self, schema):
        adapter = TypeAdapter(
            Annotated[pd.DataFrame, PanderaValidator(schema, invalid_option=True)]  # pyright: ignore[reportArgumentType]
        )

        with pytest.raises(TypeError, match="invalid_option"):
            adapter.validate_python(pd.DataFrame({"a": [1]}))

    def test_programming_errors_propagate(self, schema, monkeypatch):
        def broken(*args, **kwargs):
            raise RuntimeError("broken validation")

        monkeypatch.setattr(schema, "validate", broken)
        adapter = TypeAdapter(Annotated[pd.DataFrame, PanderaValidator(schema)])  # pyright: ignore[reportArgumentType]

        with pytest.raises(RuntimeError, match="broken validation"):
            adapter.validate_python(pd.DataFrame({"a": [1]}))

    @pytest.mark.parametrize("schema", [None, object(), pa.DataFrameSchema, pa.Column(int)])
    def test_invalid_schema_rejected(self, schema):
        with pytest.raises(TypeError, match="DataFrameModel subclass or DataFrameSchema instance"):
            PanderaValidator(schema)

    @pytest.mark.parametrize("as_model", [True, False], ids=["model", "schema"])
    def test_polars_backend(self, as_model):
        pl = pytest.importorskip("polars")
        pa_polars = pytest.importorskip("pandera.polars")

        class PolarsSchema(pa_polars.DataFrameModel):
            a: int = pa_polars.Field(ge=0)

        schema = PolarsSchema if as_model else PolarsSchema.to_schema()
        adapter = TypeAdapter(Annotated[pl.DataFrame, PanderaValidator(schema)])  # pyright: ignore[reportArgumentType]
        df = pl.DataFrame({"a": [1, 2]})

        assert adapter.validate_python(df).equals(df)
        with pytest.raises(ValidationError):
            adapter.validate_python(pl.DataFrame({"a": [-1]}))

    def test_polars_lazyframe_checks_schema(self):
        pytest.importorskip("polars")
        import pandera.polars as pandera
        import polars as pl

        schema = pandera.DataFrameSchema({"a": pandera.Column(int, pandera.Check.ge(0))})

        class Payload(BaseModel):
            frame: Annotated[pl.LazyFrame, PanderaValidator(schema)]

        # Pandera checks the schema alone by default for lazy frames.
        df = pl.DataFrame({"a": [-1]})
        assert Payload(frame=df.lazy()).frame.collect().equals(df)
        with pytest.raises(ValidationError):
            Payload(frame=pl.DataFrame({"a": ["invalid"]}).lazy())

    def test_repeated_fields_use_independent_models(self):
        class Small(pa.DataFrameModel):
            a: Series[int] = pa.Field(le=5)

        class Large(pa.DataFrameModel):
            a: Series[int] = pa.Field(ge=10)

        class Payload(BaseModel):
            small: Annotated[pd.DataFrame, PanderaValidator(Small)]
            large: Annotated[pd.DataFrame, PanderaValidator(Large)]

        result = Payload(
            small=pd.DataFrame({"a": [2]}),
            large=pd.DataFrame({"a": [12]}),
        )
        assert result.small["a"].iloc[0] == 2
        assert result.large["a"].iloc[0] == 12
        with pytest.raises(ValidationError):
            Payload(
                small=pd.DataFrame({"a": [12]}),
                large=pd.DataFrame({"a": [2]}),
            )

    def test_json_schema_not_supported(self):
        from pydantic.errors import PydanticInvalidForJsonSchema

        adapter = TypeAdapter(Annotated[pd.DataFrame, PanderaValidator(NativeSchema)])  # pyright: ignore[reportArgumentType]
        with pytest.raises(PydanticInvalidForJsonSchema):
            adapter.json_schema()

    def test_dataframe_subclass(self):
        class DerivedFrame(pd.DataFrame):
            @property
            def _constructor(self):
                return DerivedFrame

        df = DerivedFrame({"a": [1, 2]})
        adapter = TypeAdapter(Annotated[pd.DataFrame, PanderaValidator(NativeSchema)])  # pyright: ignore[reportArgumentType]
        result = adapter.validate_python(df)
        assert isinstance(result, pd.DataFrame)
        assert result.equals(df)
