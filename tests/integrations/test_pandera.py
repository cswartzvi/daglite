"""Tests for daglite.integrations.pandera."""

from __future__ import annotations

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

from daglite.integrations.pandera import PanderaValidator
from daglite.integrations.pandera import validate


class NativeSchema(pa.DataFrameModel):
    a: Series[int] = pa.Field(ge=0, le=10)


class TestPanderaValidator:
    @pytest.fixture(params=[NativeSchema, NativeSchema.to_schema()], ids=["model", "schema"])
    def schema(self, request):
        return request.param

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


class TestPanderaValidate:
    @pytest.fixture(params=["pandas", "polars", "polars-lazy"])
    def backend(self, request):
        if request.param == "pandas":
            return pa, pd.DataFrame
        pl = pytest.importorskip("polars")
        pa_polars = pytest.importorskip("pandera.polars")
        return pa_polars, pl.LazyFrame if request.param == "polars-lazy" else pl.DataFrame

    @pytest.mark.parametrize("as_model", [True, False], ids=["model", "schema"])
    def test_pipe_preserves_native_frame_kind(self, backend, as_model):
        pandera, frame = backend

        class Schema(pandera.DataFrameModel):
            a: int

        schema = Schema if as_model else Schema.to_schema()
        df = frame({"a": [1, 2]})

        result = df.pipe(validate, schema)

        assert type(result) is type(df)
        if hasattr(result, "collect"):
            assert result.collect().equals(df.collect())
        else:
            assert result.equals(df)

    @pytest.mark.parametrize("lazy", [False, True])
    def test_native_errors_propagate(self, backend, lazy):
        pandera, frame = backend
        schema = pandera.DataFrameSchema({"a": pandera.Column(int)})
        expected = pa.errors.SchemaErrors if lazy else pa.errors.SchemaError

        with pytest.raises(expected):
            frame({"a": ["invalid"]}).pipe(validate, schema, lazy=lazy)

    def test_coercion_and_filtering_returned(self, backend):
        pandera, frame = backend
        schema = pandera.DataFrameSchema({"a": pandera.Column(int, coerce=True)}, strict="filter")
        df = frame({"a": ["1", "2"], "extra": [3, 4]})

        result = df.pipe(validate, schema)

        if hasattr(result, "collect"):
            result = result.collect()
            df = df.collect()
        expected = frame({"a": [1, 2]})
        if hasattr(expected, "collect"):
            expected = expected.collect()
        assert result.equals(expected)
        assert "extra" in df.columns

    @pytest.mark.parametrize("as_model", [True, False], ids=["model", "schema"])
    def test_head_option(self, as_model):
        df = pd.DataFrame({"a": [1, -1]})
        schema = NativeSchema if as_model else NativeSchema.to_schema()

        assert df.pipe(validate, schema, head=1).equals(df)
        with pytest.raises(pa.errors.SchemaError):
            df.pipe(validate, schema)

    def test_inplace_option(self):
        df = pd.DataFrame({"a": ["1", "2"]})
        schema = pa.DataFrameSchema({"a": pa.Column(int, coerce=True)})

        result = validate(df, schema, inplace=True)

        assert result is df
        assert df["a"].tolist() == [1, 2]

    def test_polars_lazyframe_default_checks_schema_only(self):
        pl = pytest.importorskip("polars")
        pandera = pytest.importorskip("pandera.polars")
        schema = pandera.DataFrameSchema({"a": pandera.Column(int, pandera.Check.ge(0))})
        df = pl.DataFrame({"a": [-1]})

        assert df.lazy().pipe(validate, schema).collect().equals(df)
        with pytest.raises(pa.errors.SchemaError):
            df.pipe(validate, schema)

    @pytest.mark.parametrize("schema", [None, object(), pa.DataFrameSchema, pa.Column(int)])
    def test_invalid_schema(self, schema):
        with pytest.raises(TypeError, match="DataFrameModel subclass or DataFrameSchema instance"):
            validate(pd.DataFrame({"a": [1]}), schema)

    def test_programming_errors_propagate(self, monkeypatch):
        schema = NativeSchema.to_schema()
        failure = RuntimeError("broken check")

        def broken(*args, **kwargs):
            raise failure

        monkeypatch.setattr(schema, "validate", broken)
        with pytest.raises(RuntimeError) as exc_info:
            validate(pd.DataFrame({"a": [1]}), schema)
        assert exc_info.value is failure
