"""Static checks for the Pydantic preset's signature-preserving overloads."""

from __future__ import annotations

from typing import assert_type

from pydantic import ConfigDict

from daglite.integrations.pydantic import validate


@validate
def bare(value: int, *, label: str) -> str:
    return label * value


@validate()
def factory(value: int) -> int:
    return value


@validate(config=ConfigDict(strict=True), validate_return=False)
def configured(value: float) -> float:
    return value


@validate
async def asynchronous(value: int) -> int:
    return value


def check_signatures() -> None:
    assert_type(bare(1, label="a"), str)
    assert_type(factory(1), int)
    assert_type(configured(1.0), float)
    assert_type(validate(factory)(1), int)
    assert_type(validate(factory, validate_return=False)(1), int)


async def check_async_signature() -> None:
    assert_type(await asynchronous(1), int)
