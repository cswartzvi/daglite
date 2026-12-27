from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

from daglite.catalog import Catalog
from daglite.catalog import PartitionMap
from daglite.catalog import catalog_field
from daglite.catalog import file_field
from daglite.catalog import folder_field
from daglite.catalog import subcatalog_field


def test_overridden_fields_replace_their_context_requirements() -> None:
    class Parent(Catalog):
        value: str = file_field("{old_root}/value.txt", reader=str)
        label: str = file_field("{shared_root}/label.txt", reader=str)

    class Child(Parent):
        value: str = catalog_field(reader=lambda _: "replacement")

    child = Child.load({"shared_root": "common"})
    assert child.value == "replacement"
    assert child.label == "common/label.txt"
    with pytest.raises(ValueError, match="shared_root"):
        Child.load()


@pytest.mark.parametrize("validate", [False, True])
def test_export_resolves_all_file_paths_before_any_writes(validate: bool) -> None:
    writes: list[str] = []

    def write(value: str, path: str) -> None:
        writes.append(path)

    class Output(Catalog):
        first: str = catalog_field(writer=lambda value, _: writes.append(value))
        second: str = file_field("{root}/second.txt", writer=write, mode="write")

    catalog = Output.load({"root": "source"})
    catalog.first, catalog.second = "first", "second"

    with pytest.raises(KeyError, match="root"):
        catalog.save_to({}, validate=validate)
    assert writes == []


@pytest.mark.parametrize("folder", [False, True], ids=["subcatalog", "folder"])
def test_assigned_child_inherits_field_save_policy(folder: bool) -> None:
    writes: list[tuple[int, str]] = []

    def write(value: int, path: str) -> None:
        writes.append((value, path))

    class Leaf(Catalog):
        value: int = file_field("{name}.txt", writer=write, mode="write")

    class Child(Catalog):
        leaf: Leaf = subcatalog_field()

    class Parent(Catalog):
        child: Child = (
            folder_field("{root}", allow_save=False)
            if folder
            else subcatalog_field(allow_save=False)
        )

    parent = Parent.load({"root": "source", "name": "input"})
    child = Child.load({"name": "original"})
    leaf = child.leaf
    leaf.value = 7
    parent.child = child

    for target in (child, leaf):
        with pytest.raises(TypeError, match="allow_save=False"):
            target.save()
    parent.save()
    assert writes == []

    parent.save_to({"root": "export", "name": "result"})
    assert writes == [(7, "export/result.txt" if folder else "result.txt")]


class PartitionResults(Catalog):
    integers: PartitionMap[int] = catalog_field(writer=lambda *args: None)
    floats: PartitionMap[float] = catalog_field(writer=lambda *args: None)
    other_integers: PartitionMap[int] = catalog_field(writer=lambda *args: None)


def test_binding_validates_cached_values_atomically_and_keeps_reads_lazy() -> None:
    reads: list[str] = []
    values = {"one": "1", "two": "bad", "three": "3"}

    def read(path: str) -> Any:
        reads.append(path)
        return values[path]

    parts = PartitionMap({key: key for key in values}, read)
    assert parts["one"] == "1"
    assert parts["two"] == "bad"
    catalog = PartitionResults.load()
    with pytest.raises(ValidationError):
        catalog.integers = parts
    assert parts["one"] == "1"
    assert reads == ["one", "two"]

    values["two"] = "2"
    parts.invalidate("two")
    catalog.integers = parts
    assert reads == ["one", "two"]
    assert list(parts.loaded_items()) == [("one", 1)]
    assert catalog.integers["three"] == 3
    assert reads == ["one", "two", "three"]


def test_partition_binding_cannot_change_an_existing_type_contract() -> None:
    parts: PartitionMap[Any] = PartitionMap({"value": "value"}, lambda _: "2")
    catalog = PartitionResults.load()
    catalog.integers = parts
    catalog.other_integers = parts
    with pytest.raises(ValidationError, match="already bound"):
        catalog.floats = parts

    result = catalog.integers["value"]
    assert type(result) is int and result == 2
    assert catalog.other_integers is catalog.integers


def test_required_reader_and_writer_keywords_are_accepted(tmp_path: Path) -> None:
    (tmp_path / "value.txt").write_text("old", encoding="utf-8")

    def read(path: str, encoding: str) -> str:
        return Path(path).read_text(encoding=encoding)

    def write(value: str, path: str, encoding: str) -> None:
        Path(path).write_text(value, encoding=encoding)

    class Data(Catalog):
        value: str = file_field(
            "{root}/value.txt",
            reader=read,
            writer=write,
            reader_args={"encoding": "utf-8"},
            writer_args={"encoding": "utf-8"},
        )

    catalog = Data.load({"root": str(tmp_path)})
    assert catalog.value == "old"
    catalog.value = "new"
    catalog.save()
    assert (tmp_path / "value.txt").read_text(encoding="utf-8") == "new"
