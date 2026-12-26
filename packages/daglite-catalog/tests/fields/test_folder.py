from __future__ import annotations

from pathlib import Path

import pytest
from pydantic import ValidationError

from daglite.catalog import Catalog
from daglite.catalog import CatalogSaveError
from daglite.catalog import PartitionMap
from daglite.catalog import catalog_field
from daglite.catalog import file_field
from daglite.catalog import folder_field
from daglite.catalog import merge_field
from daglite.catalog import partition_field
from daglite.catalog import subcatalog_field


class TestFolderField:
    def test_load_is_lazy_and_context_is_copied(self):
        reads = []

        class Child(Catalog):
            path: str = file_field("{name}.csv", reader=lambda path: reads.append(path) or path)

        class Root(Catalog):
            ChildType = Child
            child: ChildType = folder_field("{base}/inputs")

        context = {"base": "data", "name": "orders"}
        root = Root.load(context)
        assert reads == []
        child = root.child
        assert reads == []
        assert child.path == "data/inputs/orders.csv"
        assert context == {"base": "data", "name": "orders"}
        assert root.__catalog_context__["base"] == "data"
        with pytest.raises(TypeError):
            child.__catalog_context__["base"] = "changed"  # ty: ignore[invalid-assignment]  # pyright: ignore[reportIndexIssue]
        assert Child.load({"name": "orders"}).path == "orders.csv"

    @pytest.mark.parametrize("mode", ["all", "loaded", "accessed"])
    def test_nested_load_save_and_export_use_each_root(self, tmp_path, mode):
        source = tmp_path / "source"
        destination = tmp_path / "export"
        original = source / "inputs" / "daily" / "value.txt"
        original.parent.mkdir(parents=True)
        original.write_text("original")
        writes = []

        def write(value, path):
            target = Path(path)
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(value)
            writes.append(target)

        class Leaf(Catalog):
            value: str = file_field(
                "value.txt", reader=lambda path: Path(path).read_text(), writer=write
            )

        class Group(Catalog):
            LeafType = Leaf
            daily: LeafType = folder_field("{day}")

        class Child(Catalog):
            GroupType = Group
            group: GroupType = subcatalog_field()

        class Root(Catalog):
            ChildType = Child
            inputs: ChildType = folder_field("{base}/inputs")

        root = Root.load({"base": str(source), "day": "daily"})
        assert root.inputs.group.daily.value == "original"
        root.inputs.group.daily.value = "edited"
        root.save_to({"base": str(destination), "day": "daily"}, mode=mode)
        exported = destination / "inputs" / "daily" / "value.txt"
        assert exported.read_text() == "edited"
        assert original.read_text() == "original"
        root.save(mode=mode)
        assert original.read_text() == "edited"
        assert writes == [exported, original]
        root.save_to({"base": str(tmp_path / "direct"), "day": "daily"}, mode=mode)
        assert writes[-1] == tmp_path / "direct" / "inputs" / "daily" / "value.txt"

    @pytest.mark.parametrize("parent_allowed, child_allowed", [(False, True), (True, False)])
    def test_save_policy_is_inherited_but_export_is_allowed(self, parent_allowed, child_allowed):
        writes = []

        class Child(Catalog):
            value: int = file_field(
                "value",
                reader=lambda path: 1,
                writer=lambda value, path: writes.append(path),
            )

        class Root(Catalog):
            ChildType = Child
            child: ChildType = folder_field("{base}/child", allow_save=child_allowed)

        root = Root.load({"base": "source"}, allow_save=parent_allowed)
        assert root.child.value == 1
        with pytest.raises(TypeError, match="allow_save=False"):
            root.child.save()
        if parent_allowed:
            root.save()
        else:
            with pytest.raises(TypeError, match="allow_save=False"):
                root.save()
        assert writes == []
        root.save_to({"base": "destination"})
        assert writes == ["destination/child/value"]

    def test_template_and_child_requirements_are_checked_at_load(self):
        class Child(Catalog):
            path: str = file_field("{name}.txt", reader=lambda path: path)

        class Root(Catalog):
            ChildType = Child
            child: ChildType = folder_field("{root}/inputs")

        assert Root.__catalog_params__ == frozenset({"root", "name"})
        with pytest.raises(ValueError, match="name"):
            Root.load({"root": "data"})
        with pytest.raises(ValueError, match="root"):
            Root.load({"name": "orders"})
        assert Root.load({"root": "data", "name": "orders"}).child.path == "data/inputs/orders.txt"

    @pytest.mark.parametrize("template", ["{}", "{0}/inputs", "{1}"])
    def test_positional_placeholders_are_rejected(self, template):
        with pytest.raises(ValueError, match="Positional"):
            folder_field(template)

    def test_annotation_must_be_catalog(self):
        with pytest.raises(TypeError, match="Catalog subclass"):

            class Bad(Catalog):
                child: int = folder_field("{base}/child")

    def test_missing_export_folder_key_fails_before_any_writes(self):
        writes = []

        class Child(Catalog):
            value: int = file_field(
                "value", writer=lambda value, path: writes.append(path), mode="write"
            )

        class Root(Catalog):
            ChildType = Child
            first: int = catalog_field(writer=lambda value, ctx: writes.append("first"))
            child: ChildType = folder_field("{base}/{name}")

        root = Root.load({"base": "source", "name": "child"})
        root.first = 1
        root.child.value = 2
        with pytest.raises(KeyError, match="child.*name"):
            root.save_to({"base": "destination"})
        assert writes == []

    def test_export_retains_selection_and_writer_capabilities(self):
        writes = []

        class Child(Catalog):
            selected: int = file_field(
                "selected",
                reader=lambda path: 1,
                writer=lambda value, path: writes.append(path),
            )
            unread: int = file_field("unread", reader=lambda path: pytest.fail("unrelated read"))
            input: int = file_field("input", reader=lambda path: 2)
            read_mode: int = file_field(
                "read",
                reader=lambda path: 3,
                writer=lambda value, path: pytest.fail("read-only field written"),
                mode="read",
            )
            unassigned: int = file_field(
                "unassigned",
                writer=lambda value, path: pytest.fail("unassigned field written"),
                mode="write",
            )

        class Root(Catalog):
            ChildType = Child
            child: ChildType = folder_field("{base}/child")

        root = Root.load({"base": "source"})
        root.save_to({"base": "destination"})
        assert writes == []
        assert (root.child.selected, root.child.input, root.child.read_mode) == (1, 2, 3)
        root.save_to({"base": "destination"}, mode="accessed")
        assert writes == ["destination/child/selected"]

    def test_static_folder_subtree_is_skipped_on_export_but_validated(self):
        writes = []

        class Child(Catalog):
            value: list[int] = file_field(
                "value",
                reader=lambda path: [1],
                writer=lambda value, path: writes.append(path),
            )

        class Root(Catalog):
            ChildType = Child
            child: ChildType = folder_field("fixed")

        root = Root.load()
        assert root.child.value == [1]
        root.save_to({"base": "export"})
        assert writes == []
        root.save()
        assert writes == ["fixed/value"]
        root.child.value.append("bad")  # ty: ignore[invalid-argument-type]  # pyright: ignore[reportArgumentType]
        with pytest.raises(ValidationError):
            root.save_to({"base": "export"})
        with pytest.warns(UserWarning, match="static paths"):
            Root.load(allow_save=False)

    def test_remote_paths_are_preserved_and_no_directories_are_created(self, tmp_path):
        class Child(Catalog):
            value: str = file_field("value", reader=lambda path: path)

        class Root(Catalog):
            ChildType = Child
            child: ChildType = folder_field("{base}/child")

        assert (
            Root.load({"base": "s3://bucket/prefix"}).child.value
            == "s3://bucket/prefix/child/value"
        )
        assert Root.load({"base": str(tmp_path / "missing")}).child
        assert not (tmp_path / "missing").exists()

    def test_partition_exports_use_rebased_folder(self, tmp_path):
        source = tmp_path / "source" / "parts"
        source.mkdir(parents=True)
        (source / "a.txt").write_text("one")
        writes = []

        class Child(Catalog):
            parts: PartitionMap[str] = partition_field(
                "*.txt",
                reader=lambda path: Path(path).read_text(),
                writer=lambda value, path: writes.append((value, Path(path))),
            )

        class Root(Catalog):
            ChildType = Child
            child: ChildType = folder_field("{base}/parts")

        root = Root.load({"base": str(source.parent)})
        assert root.child.parts["a.txt"] == "one"
        root.save_to({"base": str(tmp_path / "export")})
        assert writes == [("one", tmp_path / "export" / "parts" / "a.txt")]

    def test_writer_failure_reports_nested_name_and_completed_fields(self):
        writes = []

        def fail(value, path):
            raise OSError("disk full")

        class Child(Catalog):
            good: int = file_field(
                "good", writer=lambda value, path: writes.append(path), mode="write"
            )
            bad: int = file_field("bad", writer=fail, mode="write")

        class Root(Catalog):
            ChildType = Child
            child: ChildType = folder_field("{base}/child")

        root = Root.load({"base": "source"})
        root.child.good = 1
        root.child.bad = 2
        with pytest.raises(CatalogSaveError) as caught:
            root.save_to({"base": "destination"})
        assert caught.value.completed_fields == ("child.good",)
        assert caught.value.failed_field == "child.bad"
        assert isinstance(caught.value.__cause__, OSError)
        assert writes == ["destination/child/good"]

    def test_assigned_child_uses_source_context_for_save_and_declared_folder_for_export(self):
        writes = []

        class Child(Catalog):
            value: int = file_field(
                "value",
                reader=lambda path: 1,
                writer=lambda value, path: writes.append(path),
            )

        class Root(Catalog):
            ChildType = Child
            child: ChildType = folder_field("{base}/child")

        root = Root.load({"base": "source"})
        root.child = Root.load({"base": "assigned"}).child
        assert root.child.value == 1
        root.save()
        root.save_to({"base": "destination"})
        assert writes == ["assigned/child/value", "destination/child/value"]
        assert root.child.__catalog_context__["base"] == "assigned"

    def test_sibling_export_contexts_are_independent_and_immutable(self):
        contexts = []

        class Child(Catalog):
            value: int = catalog_field(
                reader=lambda ctx: 1, writer=lambda value, ctx: contexts.append(ctx)
            )

        class Root(Catalog):
            ChildType = Child
            left: ChildType = folder_field("{base}/left")
            right: ChildType = folder_field("{base}/right")
            own: int = catalog_field(
                reader=lambda ctx: 2, writer=lambda value, ctx: contexts.append(ctx)
            )

        root = Root.load({"base": "source", "tag": "original"})
        destination = {"base": "export", "tag": "copied"}
        root.save_to(destination, mode="all")
        assert [ctx["base"] for ctx in contexts] == ["export", "export", "export"]
        assert all(ctx["tag"] == "copied" for ctx in contexts)
        for context in contexts:
            with pytest.raises(TypeError):
                context["base"] = "changed"
        assert destination == {"base": "export", "tag": "copied"}
        assert root.left.__catalog_context__["base"] == "source"
        assert root.right.__catalog_context__["base"] == "source"

    @pytest.mark.parametrize(
        "path",
        [
            "/shared/orders.csv",
            r"C:\shared\orders.csv",
            r"\\server\share\orders.csv",
            "s3://bucket/orders.csv",
            "file:///shared/orders.csv",
            r"C:orders.csv",
        ],
    )
    @pytest.mark.parametrize("kind", ["file", "partition", "merge"])
    def test_absolute_file_and_glob_paths_are_rejected_before_io(self, path, kind):
        def read(path):
            pytest.fail("reader ran before rooted path check")

        constructors = {
            "file": lambda: file_field(path, reader=read),
            "partition": lambda: partition_field(path, reader=read),
            "merge": lambda: merge_field(path, reader=read, merge=list),
        }

        class Child(Catalog):
            value: object = constructors[kind]()

        class Root(Catalog):
            ChildType = Child
            child: ChildType = folder_field("inputs")

        with pytest.raises(ValueError, match="value.*absolute path"):
            Root.load().child

    def test_absolute_paths_are_allowed_in_unrooted_subcatalogs(self, tmp_path):
        source = tmp_path / "orders.txt"
        source.write_text("orders")

        class Child(Catalog):
            value: str = file_field(str(source), reader=lambda path: Path(path).read_text())
            parts: PartitionMap[str] = partition_field(
                str(tmp_path / "*.txt"),
                reader=lambda path: Path(path).read_text(),
            )
            combined: list[str] = merge_field(
                str(tmp_path / "*.txt"),
                reader=lambda path: Path(path).read_text(),
                merge=list,
            )

        class Root(Catalog):
            ChildType = Child
            child: ChildType = subcatalog_field()

        child = Root.load().child
        assert child.value == "orders"
        assert child.parts["orders.txt"] == "orders"
        assert child.combined == ["orders"]

    def test_subcatalog_inside_folder_inherits_relative_path_rule(self):
        class Leaf(Catalog):
            value: str = file_field("/shared/value", reader=lambda path: path)

        class Child(Catalog):
            LeafType = Leaf
            leaf: LeafType = subcatalog_field()

        class Root(Catalog):
            ChildType = Child
            child: ChildType = folder_field("inputs")

        with pytest.raises(ValueError, match="absolute path"):
            Root.load().child.leaf

    @pytest.mark.parametrize("folder", ["/data/inputs", r"C:\data\inputs", "s3://bucket/inputs"])
    def test_absolute_folder_declaration_sets_the_root(self, folder):
        class Child(Catalog):
            value: str = file_field("orders.csv", reader=lambda path: path)

        class Root(Catalog):
            ChildType = Child
            child: ChildType = folder_field(folder)

        assert Root.load().child.value == folder + "/orders.csv"

    def test_templated_absolute_file_path_is_rejected_on_export_before_any_writes(self):
        writes = []

        class Child(Catalog):
            value: int = file_field(
                "{filename}", reader=lambda path: 1, writer=lambda value, path: writes.append(path)
            )

        class Root(Catalog):
            ChildType = Child
            first: int = catalog_field(writer=lambda value, ctx: writes.append("first"))
            child: ChildType = folder_field("{place}/inputs")

        root = Root.load({"filename": "value", "place": "source"})
        root.first = 1
        assert root.child.value == 1
        with pytest.raises(ValueError, match="absolute path"):
            root.save_to({"filename": "/shared/value", "place": "destination"})
        assert writes == []

    def test_absolute_context_parameter_is_not_interpreted_as_a_folder_root(self):
        class Child(Catalog):
            value: str = file_field("{base}/orders.csv", reader=lambda path: path)

        class Root(Catalog):
            ChildType = Child
            child: ChildType = folder_field("inputs")

        with pytest.raises(ValueError, match="absolute path"):
            Root.load({"base": "/shared"}).child

    @pytest.mark.parametrize("mode", ["all", "loaded", "accessed"])
    def test_three_nested_folders_compose_templates_on_load_save_and_export(self, tmp_path, mode):
        source = tmp_path / "data"
        original = source / "inputs" / "2026" / "11" / "orders.csv"
        original.parent.mkdir(parents=True)
        original.write_text("original")
        writes = []

        def write(value, path):
            target = Path(path)
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(value)
            writes.append(target)

        class Inputs(Catalog):
            orders: str = file_field(
                "orders.csv", reader=lambda path: Path(path).read_text(), writer=write
            )

        class Daily(Catalog):
            InputsType = Inputs
            inputs: InputsType = folder_field("{day}")

        class Yearly(Catalog):
            DailyType = Daily
            group: DailyType = subcatalog_field()

        class History(Catalog):
            YearlyType = Yearly
            yearly: YearlyType = folder_field("{year}")

        class Project(Catalog):
            HistoryType = History
            history: HistoryType = folder_field("{root}/inputs")

        params = {"root": str(source), "year": "2026", "day": "11"}
        project = Project.load(params)
        inputs = project.history.yearly.group.inputs
        assert inputs.orders == "original"
        assert dict(inputs.__catalog_context__) == params
        inputs.orders = "edited"
        destination = tmp_path / "archive"
        project.save_to({"root": str(destination), "year": "2027", "day": "12"}, mode=mode)
        exported = destination / "inputs" / "2027" / "12" / "orders.csv"
        assert exported.read_text() == "edited"
        assert original.read_text() == "original"
        project.save(mode=mode)
        assert original.read_text() == "edited"
        assert writes == [exported, original]
        assert dict(inputs.__catalog_context__) == params

    def test_relative_merge_and_partition_patterns_in_nested_folders(self, tmp_path):
        source = tmp_path / "data" / "inputs" / "parts"
        source.mkdir(parents=True)
        (source / "a.txt").write_text("one")
        (source / "b.txt").write_text("two")
        writes = []

        class Parts(Catalog):
            merged: list[str] = merge_field(
                "*.txt", reader=lambda path: Path(path).read_text(), merge=list
            )
            items: PartitionMap[str] = partition_field(
                "*.txt",
                reader=lambda path: Path(path).read_text(),
                writer=lambda value, path: writes.append((value, Path(path))),
            )

        class Inputs(Catalog):
            PartsType = Parts
            parts: PartsType = folder_field("parts")

        class Project(Catalog):
            InputsType = Inputs
            inputs: InputsType = folder_field("{data}/inputs")

        project = Project.load({"data": str(source.parent.parent)})
        assert project.inputs.parts.merged == ["one", "two"]
        assert project.inputs.parts.items["a.txt"] == "one"
        project.save_to({"data": str(tmp_path / "archive")})
        assert writes == [("one", tmp_path / "archive" / "inputs" / "parts" / "a.txt")]

    @pytest.mark.parametrize("prefix", ["s3://bucket/prefix/", "memory://", "/", ""])
    def test_folder_prefix_join_preserves_uri_and_root_delimiters(self, prefix):
        class Data(Catalog):
            path: str = file_field("orders.csv", reader=lambda path: path)

        class Project(Catalog):
            DataType = Data
            data: DataType = folder_field("{prefix}")

        assert Project.load({"prefix": prefix}).data.path == prefix + "orders.csv"

    def test_subcatalog_and_folder_siblings_keep_independent_path_rules(self, tmp_path):
        explicit = str(tmp_path / "external.csv")

        class External(Catalog):
            path: str = file_field(explicit, reader=lambda path: path)

        class Inputs(Catalog):
            path: str = file_field("orders.csv", reader=lambda path: path)

        class Project(Catalog):
            ExternalType = External
            InputsType = Inputs
            external: ExternalType = subcatalog_field()
            inputs: InputsType = folder_field("{root}/inputs")

        project = Project.load({"root": "data"})
        assert project.external.path == explicit
        assert project.inputs.path == "data/inputs/orders.csv"

    @pytest.mark.parametrize("operation", ["save", "save_to"])
    @pytest.mark.parametrize("log", [False, True])
    def test_relative_recursive_partitions_preserve_duplicate_basenames(
        self, tmp_path, monkeypatch, operation, log
    ):
        monkeypatch.chdir(tmp_path)
        source = Path("data/parts")
        originals = {"a/value.txt": "one", "b/value.txt": "two", "c/unloaded.txt": "three"}
        for relative, text in originals.items():
            path = source / relative
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text)
        writes = []

        def write(values, path):
            target = Path(path)
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(values[0])
            writes.append(target)

        class Parts(Catalog):
            items: PartitionMap[list[str]] = partition_field(
                "**/*.txt", reader=lambda path: [Path(path).read_text()], writer=write, log=log
            )

        class Project(Catalog):
            PartsType = Parts
            parts: PartsType = folder_field("{root}/parts")

        project = Project.load({"root": "data"})
        project.parts.items["a/value.txt"][0] = "updated one"
        project.parts.items["b/value.txt"][0] = "updated two"
        if operation == "save_to":
            project.save_to({"root": "archive"})
            destination = Path("archive/parts")
            assert {key: (source / key).read_text() for key in originals} == originals
            assert not (destination / "c/unloaded.txt").exists()
        else:
            project.save()
            destination = source
        assert (destination / "a/value.txt").read_text() == "updated one"
        assert (destination / "b/value.txt").read_text() == "updated two"
        assert not (destination / "value.txt").exists()
        assert writes == [
            (destination / "a/value.txt").resolve(),
            (destination / "b/value.txt").resolve(),
        ]
        assert (source / "c/unloaded.txt").read_text() == "three"

    def test_recursive_remote_partitions_preserve_directories_on_export(self, tmp_path):
        import fsspec

        prefix = f"memory://{tmp_path.as_posix().lstrip('/')}"
        fs = fsspec.filesystem("memory")
        for relative, text in (("a/value.txt", "one"), ("b/value.txt", "two")):
            with fsspec.open(f"{prefix}/data/parts/{relative}", "w") as stream:
                stream.write(text)  # pyright: ignore[reportAttributeAccessIssue]

        def write(values, path):
            with fsspec.open(path, "w") as stream:
                stream.write(values[0])  # pyright: ignore[reportAttributeAccessIssue]

        class Parts(Catalog):
            items: PartitionMap[list[str]] = partition_field(
                "**/*.txt", reader=lambda path: [fs.cat(path).decode()], writer=write
            )

        class Project(Catalog):
            PartsType = Parts
            parts: PartsType = folder_field("{root}/parts")

        try:
            project = Project.load({"root": f"{prefix}/data"})
            project.parts.items["a/value.txt"][0] = "updated one"
            project.parts.items["b/value.txt"][0] = "updated two"
            project.save_to({"root": f"{prefix}/archive"})
            assert fs.cat(f"{prefix}/archive/parts/a/value.txt") == b"updated one"
            assert fs.cat(f"{prefix}/archive/parts/b/value.txt") == b"updated two"
            assert not fs.exists(f"{prefix}/archive/parts/value.txt")
            assert fs.cat(f"{prefix}/data/parts/a/value.txt") == b"one"
            assert fs.cat(f"{prefix}/data/parts/b/value.txt") == b"two"
        finally:
            fs.rm(prefix, recursive=True)
