"""Base abstractions for catalog file formats."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Generic, TypeVar

TLocation = TypeVar("TLocation")
TValue = TypeVar("TValue")


@dataclass(frozen=True, slots=True)
class FileFormat(Generic[TLocation, TValue]):
    """Reader/writer pair for a concrete file format at a resolved location."""

    name: str
    reader: Callable[[TLocation], TValue] | None = None
    writer: Callable[[TValue, TLocation], None] | None = None

    def __post_init__(self) -> None:
        if self.reader is None and self.writer is None:  # pragma: no cover
            raise ValueError("At least one of 'reader' or 'writer' must be provided.")
