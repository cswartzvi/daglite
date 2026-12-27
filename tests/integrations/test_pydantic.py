from __future__ import annotations

import asyncio
import inspect
from typing import Annotated

import pandas as pd
import pandera.pandas as pa
import pytest
from pandera.typing import Series
from pydantic import ConfigDict
from pydantic import Field
from pydantic import PydanticSchemaGenerationError
from pydantic import ValidationError

from daglite.integrations.pandera import PanderaValidator
from daglite.integrations.pydantic import validate


class FlexSchema(pa.DataFrameModel):
    a: Series[int] = pa.Field(ge=0, le=10)


FlexDf = Annotated[pd.DataFrame, PanderaValidator(FlexSchema)]


class TestValidate:
    def test_bare_decorator(self):
        @validate
        def add(a: int, b: int) -> int:
            return a + b

        assert add(1, 2) == 3

    def test_called_with_no_args(self):
        @validate()
        def add(a: int, b: int) -> int:
            return a + b

        assert add(1, 2) == 3

    def test_validates_return_by_default(self):
        @validate
        def bad() -> int:
            return "oops"  # type: ignore

        with pytest.raises(ValidationError):
            bad()

    def test_validate_return_disabled(self):
        @validate(validate_return=False)
        def bad() -> int:
            return "oops"  # type: ignore

        assert bad() == "oops"

    def test_arbitrary_types_allowed(self):
        @validate
        def fn(df: pd.DataFrame) -> pd.DataFrame:
            return df

        df = pd.DataFrame({"a": [1]})
        result = fn(df)
        assert result.equals(df)

    def test_rejects_wrong_arbitrary_type(self):
        @validate
        def fn(df: pd.DataFrame) -> pd.DataFrame:
            return df

        with pytest.raises(ValidationError):
            fn("not a dataframe")  # type: ignore

    def test_pandera_annotated_schema(self):
        @validate
        def fn(df: FlexDf) -> FlexDf:
            return df

        valid = pd.DataFrame({"a": [1, 2, 3]})
        result = fn(valid)
        assert result.equals(valid)

    def test_pandera_annotated_schema_invalid(self):
        @validate
        def fn(df: FlexDf) -> FlexDf:
            return df

        invalid = pd.DataFrame({"a": [99, -1]})
        with pytest.raises(ValidationError):
            fn(invalid)

    def test_mixed_annotated_and_bare_dataframe(self):
        @validate
        def fn(validated: FlexDf, raw: pd.DataFrame) -> FlexDf:
            return validated

        valid = pd.DataFrame({"a": [1, 2]})
        raw = pd.DataFrame({"x": [99]})
        result = fn(valid, raw)
        assert result.equals(valid)

    def test_coercion(self):
        @validate
        def fn(x: int) -> int:
            return x

        assert fn("42") == 42  # type: ignore

    def test_untyped_params_pass_through(self):
        @validate
        def fn(x, y: int = 5):
            return (x, y)

        assert fn("hello", 3) == ("hello", 3)

    def test_raw_validation_error_details(self):
        @validate
        def fn(x: int, y: int) -> int:
            return x + y

        with pytest.raises(ValidationError) as exc_info:
            fn("a", "b")  # ty: ignore[invalid-argument-type]  # pyright: ignore[reportArgumentType]

        assert exc_info.value.error_count() == 2
        assert [error["type"] for error in exc_info.value.errors()] == [
            "int_parsing",
            "int_parsing",
        ]

    def test_config_replaces_defaults(self):
        @validate(config=ConfigDict(strict=True))
        def fn(x: int) -> int:
            return x

        with pytest.raises(ValidationError, match="int_type"):
            fn("1")  # ty: ignore[invalid-argument-type]  # pyright: ignore[reportArgumentType]

        with pytest.raises(PydanticSchemaGenerationError):

            @validate(config=ConfigDict(strict=True))
            def frame(df: pd.DataFrame) -> pd.DataFrame:
                return df

    def test_explicit_none_config_uses_pydantic_defaults(self):
        with pytest.raises(PydanticSchemaGenerationError):

            @validate(config=None)
            def frame(df: pd.DataFrame) -> pd.DataFrame:
                return df

    @pytest.mark.parametrize("configured", [False, True])
    def test_postponed_local_annotation(self, configured):
        LocalPositiveInt = Annotated[int, Field(gt=0)]
        decorator = validate() if configured else validate

        @decorator
        def fn(value: LocalPositiveInt) -> int:  # pyright: ignore[reportInvalidTypeForm]
            return value

        assert fn(1) == 1
        with pytest.raises(ValidationError, match="greater_than"):
            fn(-1)

    def test_original_function_and_signature_preserved(self):
        def fn(value: int, *, offset: int = 1) -> int:
            return value + offset

        decorated = validate(fn)

        assert inspect.signature(decorated) == inspect.signature(fn)
        assert decorated.__name__ == "fn"
        assert decorated.raw_function is fn  # ty: ignore[missing-attribute]  # pyright: ignore[reportFunctionMemberAccess]

    def test_function_exceptions_propagate(self):
        failure = RuntimeError("failed processing")

        @validate
        def fn(value: int) -> int:
            raise failure

        with pytest.raises(RuntimeError) as exc_info:
            fn(1)

        assert exc_info.value is failure

    def test_async_validation(self):
        @validate
        async def fn(value: int) -> int:
            return value

        assert inspect.iscoroutinefunction(fn)
        assert asyncio.run(fn("1")) == 1  # ty: ignore[invalid-argument-type]  # pyright: ignore[reportArgumentType]
        with pytest.raises(ValidationError):
            asyncio.run(fn("bad"))  # ty: ignore[invalid-argument-type]  # pyright: ignore[reportArgumentType]

    def test_async_return_validation(self):
        @validate
        async def fn() -> int:
            return "bad"  # ty: ignore[invalid-explicit-return]  # pyright: ignore[reportReturnType]

        with pytest.raises(ValidationError):
            asyncio.run(fn())
