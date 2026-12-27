from __future__ import annotations

from dataclasses import dataclass

import pytest
from pydantic import BaseModel
from pydantic import ConfigDict
from pydantic import PydanticUserError
from pydantic import TypeAdapter
from pydantic import ValidationError
from typing_extensions import TypedDict

from daglite.catalog._validation import make_type_adapter


class ModelValue(BaseModel):
    model_config = ConfigDict(strict=True)
    value: int


@dataclass
class DataclassValue:
    value: int


class DictValue(TypedDict):
    value: int


class TestCatalogValidation:
    def test_arbitrary_types(self):
        class NativeValue:
            pass

        adapter = make_type_adapter(NativeValue)
        value = NativeValue()

        assert isinstance(adapter, TypeAdapter)
        assert adapter.validate_python(value) is value
        with pytest.raises(ValidationError):
            adapter.validate_python(object())

    @pytest.mark.parametrize("annotation", [ModelValue, DataclassValue, DictValue])
    def test_types_with_owned_config(self, annotation):
        adapter = make_type_adapter(annotation)

        result = adapter.validate_python({"value": 1})

        assert (result["value"] if isinstance(result, dict) else result.value) == 1

    def test_model_config_preserved(self):
        adapter = make_type_adapter(ModelValue)

        with pytest.raises(ValidationError, match="int_type"):
            adapter.validate_python({"value": "1"})

    def test_unrelated_user_errors_propagate(self, monkeypatch):
        failure = PydanticUserError("invalid annotation", code="undefined-annotation")

        def broken(*args, **kwargs):
            raise failure

        monkeypatch.setattr("daglite.catalog._validation.TypeAdapter", broken)

        with pytest.raises(PydanticUserError) as exc_info:
            make_type_adapter(int)

        assert exc_info.value is failure
