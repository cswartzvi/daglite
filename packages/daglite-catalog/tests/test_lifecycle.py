from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path
from typing import TYPE_CHECKING, Annotated

import pytest
from pydantic import StringConstraints
from pydantic import ValidationError

from daglite.catalog import Catalog
from daglite.catalog import CatalogSaveError
from daglite.catalog import PartitionMap
from daglite.catalog import catalog_field
from daglite.catalog import catalog_validator
from daglite.catalog import file_field
from daglite.catalog import partition_field
from daglite.catalog import subcatalog_field


class TestValidation:
    def test_cached_strings_must_not_need_normalization(self):
        writes = []

        class Data(Catalog):
            Label = Annotated[str, StringConstraints(strip_whitespace=True)]
            labels: dict[str, list[Label]] = catalog_field(writer=lambda v, ctx: writes.append(v))

        data = Data.load()
        data.labels = {"a": [" one "]}
        cached = data.labels
        assert cached == {"a": ["one"]}

        cached["a"].append(" two ")
        with pytest.raises(ValueError, match="cached value"):
            data.save()
        assert writes == []
        assert data.labels is cached
        assert cached["a"] == ["one", " two "]

        data.labels = cached
        data.save()
        assert writes == [{"a": ["one", "two"]}]

    def test_equal_numeric_values_still_require_coercion(self):
        class Data(Catalog):
            values: list[float] = catalog_field(reader=lambda ctx: [1])

        data = Data.load()
        assert type(data.values[0]) is float
        data.values.append(2)
        with pytest.raises(ValueError, match="cached value"):
            data.validate()
        assert type(data.values[1]) is int

    @pytest.mark.parametrize(
        ("annotation", "entry"),
        [
            (dict[float, str], {2: "two"}),
            (set[float], {2}),
            (frozenset[float], frozenset({2})),
            (dict[tuple[float, str], str], {(2, "x"): "two"}),
            (set[frozenset[float]], {frozenset({2})}),
            (set[Annotated[str, StringConstraints(strip_whitespace=True)]], {"a", " a "}),
        ],
        ids=["dict", "set", "frozenset", "tuple-key", "nested-frozenset", "collapsed-set"],
    )
    def test_cached_keys_and_members_must_not_need_normalization(self, annotation, entry):
        writes = []

        class Data(Catalog):
            Entry = annotation
            values: list[Entry] = catalog_field(writer=lambda value, ctx: writes.append(value))

        data = Data.load()
        data.values = [entry]
        cached = data.values
        cached.append(entry)
        with pytest.raises(ValueError, match="cached value"):
            data.save()
        assert not writes
        assert data.values is cached
        assert cached[1] is entry

        cached.pop()
        data.save()
        assert len(writes) == 1
        assert writes[0] is cached

    def test_cached_iterable_is_not_consumed_by_validation(self):
        class Data(Catalog):
            values: Iterable[int] = catalog_field(reader=lambda ctx: iter([1, 2]))

        data = Data.load()
        cached = data.values
        data.validate()
        assert data.values is cached
        assert list(cached) == [1, 2]

    def test_cached_mutation_is_rejected_without_replacing_value(self):
        class Data(Catalog):
            values: list[int] = catalog_field(reader=lambda ctx: [1])

        data = Data.load()
        original = data.values
        original.append("bad")  # ty: ignore[invalid-argument-type]  # pyright: ignore[reportArgumentType]
        with pytest.raises(ValidationError):
            data.validate()
        assert data.values is original
        original[-1] = "2"  # ty: ignore[invalid-assignment]  # pyright: ignore[reportArgumentType, reportCallIssue]
        with pytest.raises(ValidationError):
            data.validate(mode="loaded")
        original[-1] = 2
        data.validate()
        assert data.values is original

    def test_loaded_validation_skips_unrelated_reads_and_checks_dependency(self):
        calls = []

        class Data(Catalog):
            primary: int = catalog_field(reader=lambda ctx: 1)
            dependency: list[int] = catalog_field(reader=lambda ctx: [1])
            unrelated: int = catalog_field(reader=lambda ctx: calls.append("unrelated") or 0)

            @catalog_validator("primary", requires=["dependency"])
            def check(self, primary, dependency):
                assert primary in dependency

        data = Data.load()
        assert data.primary == 1
        data.dependency.append("bad")  # ty: ignore[invalid-argument-type]  # pyright: ignore[reportArgumentType]
        with pytest.raises(ValidationError):
            data.validate(mode="accessed")
        assert calls == []

    def test_validation_does_not_mark_fields_accessed(self):
        writes = []

        class Data(Catalog):
            x: int = catalog_field(reader=lambda ctx: 1, writer=lambda v, ctx: writes.append(v))

        data = Data.load()
        data.validate()
        data.save(mode="accessed")
        assert writes == []

    def test_assigned_write_only_value_is_checked(self):
        class Data(Catalog):
            out: list[int] = catalog_field(writer=lambda v, ctx: None)

        data = Data.load()
        data.validate()
        data.out = [1]
        data.out.append("bad")  # ty: ignore[invalid-argument-type]  # pyright: ignore[reportArgumentType]
        with pytest.raises(ValidationError):
            data.validate()

    @pytest.mark.parametrize("operation", ["validate", "save", "save_to"])
    def test_invalid_options_fail_before_loading(self, operation):
        class Data(Catalog):
            x: int = catalog_field(reader=lambda ctx: pytest.fail("unexpected read"))

        data = Data.load()
        method = getattr(data, operation)
        args = ({},) if operation == "save_to" else ()
        with pytest.raises(ValueError):
            method(*args, mode="invalid")
        with pytest.raises(ValueError):
            method(*args, partitions="invalid")


class TestSaving:
    def test_default_saves_only_loaded_fields(self):
        writes = []

        class Data(Catalog):
            x: int = catalog_field(reader=lambda ctx: 1, writer=lambda v, ctx: writes.append(v))
            y: int = catalog_field(reader=lambda ctx: pytest.fail("unrelated read"))

        data = Data.load()
        data.save()
        assert writes == []
        assert data.x == 1
        data.save()
        assert writes == [1]

    def test_validation_failure_in_later_nested_catalog_prevents_all_writes(self):
        writes = []

        class Child(Catalog):
            rows: list[int] = catalog_field(
                reader=lambda ctx: [1], writer=lambda v, ctx: writes.append(v)
            )

        class Data(Catalog):
            first: int = catalog_field(reader=lambda ctx: 1, writer=lambda v, ctx: writes.append(v))
            ChildType = Child
            child: ChildType = subcatalog_field()

        data = Data.load()
        assert data.first == 1
        data.child.rows.append("bad")  # ty: ignore[invalid-argument-type]  # pyright: ignore[reportArgumentType]
        with pytest.raises(ValidationError):
            data.save()
        assert writes == []
        data.save(validate=False)
        assert writes == [1, [1, "bad"]]

    def test_dependency_loaded_during_save_is_not_written(self):
        writes = []

        class Data(Catalog):
            primary: int = catalog_field(
                reader=lambda ctx: 1, writer=lambda v, ctx: writes.append("primary")
            )
            dep: int = catalog_field(
                reader=lambda ctx: 2, writer=lambda v, ctx: writes.append("dep")
            )

            @catalog_validator("primary", requires=["dep"])
            def check(self, primary, dep):
                assert primary < dep

        data = Data.load()
        assert data.primary == 1
        data.invalidate("dep")
        data.save()
        assert writes == ["primary"]
        assert data.dep == 2

    def test_writer_failure_reports_completed_nested_fields(self):
        writes = []
        failure = OSError("disk full")

        def fail(value, ctx):
            raise failure

        class Child(Catalog):
            good: int = catalog_field(reader=lambda ctx: 1, writer=lambda v, ctx: writes.append(v))
            bad: int = catalog_field(reader=lambda ctx: 2, writer=fail)
            later: int = catalog_field(reader=lambda ctx: 3, writer=lambda v, ctx: writes.append(v))

        class Data(Catalog):
            ChildType = Child
            child: ChildType = subcatalog_field()

        with pytest.raises(CatalogSaveError) as caught:
            Data.load().save(mode="all")
        assert caught.value.completed_fields == ("child.good",)
        assert caught.value.failed_field == "child.bad"
        assert caught.value.__cause__ is failure
        assert writes == [1]

    def test_saving_disabled_rejects_before_reads(self):
        class Data(Catalog):
            x: int = catalog_field(reader=lambda ctx: pytest.fail("unexpected read"))

        with pytest.raises(TypeError):
            Data.load(allow_save=False).save(mode="all")

    def test_nested_custom_context_is_preserved(self):
        writes = []

        class Child(Catalog):
            x: int = catalog_field(
                reader=lambda ctx: 1, writer=lambda v, ctx: writes.append(ctx["base"])
            )

        class Data(Catalog):
            ChildType = Child
            child: ChildType = catalog_field(reader=lambda ctx: Child.load({"base": "child"}))

        data = Data.load({"base": "parent"})
        data.save(mode="all")
        data.save_to({"base": "destination"})
        assert writes == ["child", "destination"]

    def test_save_to_validates_loaded_values_before_writing(self, tmp_path):
        writes = []

        class Data(Catalog):
            x: list[int] = file_field(
                "{base}/x", reader=lambda p: [1], writer=lambda v, p: writes.append(p)
            )

        data = Data.load({"base": str(tmp_path)})
        data.x.append("bad")  # ty: ignore[invalid-argument-type]  # pyright: ignore[reportArgumentType]
        with pytest.raises(ValidationError):
            data.save_to({"base": "destination"})
        assert writes == []
        with pytest.raises(TypeError):
            data.save_to(None)  # ty: ignore[invalid-argument-type]  # pyright: ignore[reportArgumentType]


class TestInvalidation:
    def test_selected_fields_reload_and_other_objects_stay_cached(self):
        calls = []

        class Data(Catalog):
            x: list[int] = catalog_field(reader=lambda ctx: calls.append("x") or [1])
            y: list[int] = catalog_field(reader=lambda ctx: calls.append("y") or [2])

        data = Data.load()
        old_x, old_y = data.x, data.y
        with pytest.raises(KeyError):
            data.invalidate("x", "unknown")
        assert data.x is old_x
        data.invalidate("x")
        assert data.x is not old_x
        assert data.y is old_y
        assert calls == ["x", "y", "x"]
        data.invalidate()
        assert repr(data) == "Data(loaded=[])"

    def test_nested_invalidation_and_accessed_save(self):
        writes = []

        class Child(Catalog):
            x: int = catalog_field(reader=lambda ctx: 1, writer=lambda v, ctx: writes.append(v))

        class Data(Catalog):
            ChildType = Child
            child: ChildType = subcatalog_field()

        data = Data.load()
        old = data.child
        assert old.x == 1
        old.invalidate("x")
        data.save(mode="accessed")
        assert writes == []
        data.invalidate("child")
        assert data.child is not old


class TestPartitions:
    def test_revalidation_preserves_map_cache_and_rejects_mutation(self, tmp_path):
        (tmp_path / "a.txt").write_text("1")
        (tmp_path / "b.txt").write_text("invalid")
        reads = []

        def read(path):
            reads.append(Path(path).name)
            return [int(Path(path).read_text())]

        class Data(Catalog):
            parts: PartitionMap[list[int]] = partition_field("{base}/*.txt", reader=read)

        data = Data.load({"base": str(tmp_path)})
        parts = data.parts
        row = parts["a.txt"]
        data.validate()
        data.validate()
        assert data.parts is parts
        assert parts["a.txt"] is row
        assert reads == ["a.txt"]
        row.append("bad")  # ty: ignore[invalid-argument-type]  # pyright: ignore[reportArgumentType]
        with pytest.raises(ValidationError):
            data.validate()
        row.pop()
        with pytest.raises(ValueError):
            data.validate(partitions="all")
        assert reads == ["a.txt", "b.txt"]

    def test_partition_invalidation_and_discovery(self, tmp_path):
        source = tmp_path / "a.txt"
        source.write_text("1")

        class Data(Catalog):
            parts: PartitionMap[int] = partition_field(
                "{base}/*.txt", reader=lambda p: int(Path(p).read_text())
            )

        data = Data.load({"base": str(tmp_path)})
        parts = data.parts
        assert parts["a.txt"] == 1
        source.write_text("2")
        with pytest.raises(KeyError):
            parts.invalidate("a.txt", "missing")
        assert parts["a.txt"] == 1
        parts.invalidate("a.txt")
        assert parts["a.txt"] == 2
        parts.invalidate()
        assert list(parts.loaded_items()) == []
        (tmp_path / "b.txt").write_text("3")
        assert len(parts) == 1
        data.invalidate("parts")
        assert len(data.parts) == 2

    def test_save_checks_partition_values_without_dropping_loaded_entries(self, tmp_path):
        (tmp_path / "a.txt").write_text("1")
        writes = []

        class Data(Catalog):
            parts: PartitionMap[list[int]] = partition_field(
                "{base}/*.txt", reader=lambda p: [1], writer=lambda v, p: writes.append(v.copy())
            )

        data = Data.load({"base": str(tmp_path)})
        data.parts["a.txt"].append(2)
        data.save()
        assert writes == [[1, 2]]
        data.parts["a.txt"].append("bad")  # ty: ignore[invalid-argument-type]  # pyright: ignore[reportArgumentType]
        with pytest.raises(ValidationError):
            data.save()
        assert writes == [[1, 2]]


class TestSelectionBoundaries:
    def test_dependency_subcatalog_is_revalidated_when_loaded_during_save(self):
        class Rules(Catalog):
            values: list[int] = catalog_field(reader=lambda ctx: [1])

        rules = Rules.load()

        class Data(Catalog):
            RulesType = Rules
            primary: int = catalog_field(reader=lambda ctx: 1)
            rules: RulesType = catalog_field(reader=lambda ctx: rules)

            @catalog_validator("primary", requires=["rules"])
            def check(self, primary, rules):
                pass

        data = Data.load()
        assert data.primary == 1
        data.invalidate("rules")
        rules.values.append("bad")  # ty: ignore[invalid-argument-type]  # pyright: ignore[reportArgumentType]
        with pytest.raises(ValidationError):
            data.save()

    def test_invalid_model_contents_follow_revalidate_instances_config(self):
        from pydantic import BaseModel
        from pydantic import ConfigDict

        class Row(BaseModel):
            model_config = ConfigDict(revalidate_instances="always")
            count: int

        class Data(Catalog):
            RowType = Row
            rows: list[RowType] = catalog_field(reader=lambda ctx: [{"count": 1}])  # ty: ignore[invalid-assignment]  # pyright: ignore[reportAssignmentType]

        data = Data.load()
        row = data.rows[0]
        row.count = "bad"  # ty: ignore[invalid-assignment]  # pyright: ignore[reportAttributeAccessIssue]
        with pytest.raises(ValidationError):
            data.validate()
        assert data.rows[0] is row

    @pytest.mark.parametrize("name", ["label", "alias"])
    def test_cached_model_fields_and_extras_must_not_need_normalization(self, name):
        from pydantic import BaseModel
        from pydantic import ConfigDict
        from pydantic import Field

        class Row(BaseModel):
            model_config = ConfigDict(
                revalidate_instances="always", extra="allow", str_strip_whitespace=True
            )
            label: str = Field(exclude=True)
            if not TYPE_CHECKING:
                # Pydantic requires a dict here, while BaseModel also permits None.
                __pydantic_extra__: dict[str, str]

        writes = []

        class Data(Catalog):
            RowType = Row
            rows: list[RowType] = catalog_field(writer=lambda rows, ctx: writes.append(rows))

        data = Data.load()
        data.rows = [Row.model_validate({"label": "one", "alias": "one"})]
        row = data.rows[0]
        setattr(row, name, " two ")
        with pytest.raises(ValueError, match="cached value"):
            data.save()
        assert not writes
        assert data.rows[0] is row
        assert getattr(row, name) == " two "

        setattr(row, name, "two")
        data.save()
        assert len(writes) == 1
        assert writes[0][0] is row

    def test_partition_invalidation_rejects_ambiguous_keys_without_eviction(self):
        parts = PartitionMap({"one/a": "one/a", "two/a": "two/a"}, reader=lambda p: [p])
        original = parts["one/a"]
        with pytest.raises(KeyError, match="ambiguous"):
            parts.invalidate("one/a", "a")
        assert parts["one/a"] is original
        with pytest.raises(ValueError):
            parts.validate(partitions="invalid")  # ty: ignore[invalid-argument-type]  # pyright: ignore[reportArgumentType]


class TestAllowSaveTree:
    @pytest.mark.parametrize("child_allowed", [False, True])
    @pytest.mark.parametrize("mode", ["all", "loaded", "accessed"])
    def test_disabled_parent_restricts_lazy_descendants(self, child_allowed, mode):
        writes = []

        class Leaf(Catalog):
            value: int = catalog_field(
                reader=lambda ctx: 1, writer=lambda value, ctx: writes.append(ctx["base"])
            )

        class Child(Catalog):
            LeafType = Leaf
            leaf: LeafType = subcatalog_field(allow_save=True)

        class Root(Catalog):
            ChildType = Child
            child: ChildType = subcatalog_field(allow_save=child_allowed)

        root = Root.load({"base": "source"}, allow_save=False)
        assert root.child.leaf.value == 1
        for catalog in (root, root.child, root.child.leaf):
            with pytest.raises(TypeError, match="allow_save=False"):
                catalog.save(mode=mode)
        root.save_to({"base": "export"}, mode=mode)
        assert writes == ["export"]
        with pytest.raises(TypeError, match="allow_save=False"):
            root.child.leaf.save()
        root.invalidate("child")
        with pytest.raises(TypeError, match="allow_save=False"):
            root.child.leaf.save()

    @pytest.mark.parametrize("mode", ["all", "loaded", "accessed"])
    def test_enabled_parent_respects_disabled_child_but_exports_it(self, mode):
        writes = []

        class Child(Catalog):
            value: int = catalog_field(
                reader=lambda ctx: 1,
                writer=lambda value, ctx: writes.append(("child", ctx["base"])),
            )

        class Root(Catalog):
            ChildType = Child
            child: ChildType = subcatalog_field(allow_save=False)
            output: int = catalog_field(
                reader=lambda ctx: 2,
                writer=lambda value, ctx: writes.append(("output", ctx["base"])),
            )

        root = Root.load({"base": "source"})
        assert root.child.value == 1
        assert root.output == 2
        root.save(mode=mode)
        assert writes == [("output", "source")]
        root.save_to({"base": "export"}, mode=mode)
        assert writes[1:] == [("child", "export"), ("output", "export")]

    @pytest.mark.parametrize("attach", ["reader", "assignment"])
    def test_attached_child_restricts_cached_and_future_descendants(self, attach):
        class Leaf(Catalog):
            value: int = catalog_field(reader=lambda ctx: 1)

        class Child(Catalog):
            LeafType = Leaf
            cached: LeafType = subcatalog_field()
            lazy: LeafType = subcatalog_field()

        child = Child.load()
        cached_leaf = child.cached

        class Root(Catalog):
            ChildType = Child
            nested: ChildType = catalog_field(reader=lambda ctx: child)

        root = Root.load(allow_save=False)
        if attach == "assignment":
            root.nested = child
        else:
            assert root.nested is child
        for catalog in (child, cached_leaf, child.lazy):
            with pytest.raises(TypeError, match="allow_save=False"):
                catalog.save()
        root.invalidate()
        with pytest.raises(TypeError, match="allow_save=False"):
            child.save()

    def test_export_retains_writer_capabilities_and_static_path_skip(self, tmp_path):
        writes = []

        class Child(Catalog):
            writable: int = file_field(
                "{base}/value",
                reader=lambda path: 1,
                writer=lambda value, path: writes.append(Path(path)),
            )
            no_writer: int = file_field("{base}/input", reader=lambda path: 2)
            read_mode: int = file_field(
                "{base}/read",
                reader=lambda path: 3,
                writer=lambda value, path: pytest.fail("mode='read' writer ran"),
                mode="read",
            )
            static: int = file_field(
                str(tmp_path / "static"),
                reader=lambda path: 4,
                writer=lambda value, path: pytest.fail("static writer ran"),
            )

        class Root(Catalog):
            ChildType = Child
            child: ChildType = subcatalog_field()

        root = Root.load({"base": "source"}, allow_save=False)
        root.save_to({"base": str(tmp_path / "export")}, mode="all")
        assert writes == [tmp_path / "export" / "value"]

    def test_export_can_resolve_to_source_and_does_not_enable_save(self):
        writes = []

        class Data(Catalog):
            value: int = catalog_field(
                reader=lambda ctx: 1, writer=lambda value, ctx: writes.append(ctx["base"])
            )

        data = Data.load({"base": "source"}, allow_save=False)
        data.value = 2
        data.save_to({"base": "source"})
        assert writes == ["source"]
        with pytest.raises(TypeError, match="allow_save=False"):
            data.save()

    def test_disabled_child_still_validated_before_parent_writes(self):
        writes = []

        class Child(Catalog):
            values: list[int] = catalog_field(reader=lambda ctx: [1])

        class Root(Catalog):
            ChildType = Child
            child: ChildType = subcatalog_field(allow_save=False)
            output: int = catalog_field(writer=lambda value, ctx: writes.append(value))

        root = Root.load()
        root.output = 2
        root.child.values.append("invalid")  # ty: ignore[invalid-argument-type]  # pyright: ignore[reportArgumentType]
        with pytest.raises(ValidationError):
            root.save()
        assert writes == []
