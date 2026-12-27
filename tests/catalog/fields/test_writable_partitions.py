from __future__ import annotations

from pathlib import Path

import pytest
from pydantic import ValidationError

from daglite.catalog import Catalog
from daglite.catalog import CatalogSaveError
from daglite.catalog import PartitionMap
from daglite.catalog import catalog_field
from daglite.catalog import folder_field
from daglite.catalog import partition_field
from daglite.catalog.formats import FileFormat


def write_text(value, path):
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(value)


class Output(Catalog):
    parts: PartitionMap[str] = partition_field("**/*.txt", writer=write_text, mode="write")


class Project(Catalog):
    output: Output = folder_field("{base}/output")


class TestWritablePartitions:
    @pytest.mark.parametrize("selection", ["all", "loaded", "accessed"])
    def test_write_only_starts_empty_without_discovery_and_exports_nested_keys(
        self, tmp_path, monkeypatch, selection
    ):
        from daglite.catalog.fields import fs

        monkeypatch.setattr(fs, "fsspec_glob", lambda path: pytest.fail("discovery ran"))
        source = tmp_path / "source"
        destination = tmp_path / "export"
        project = Project.load({"base": str(source)})
        parts = project.output.parts
        assert len(parts) == 0
        parts["2026/A.txt"] = "one"
        parts.update({"2026/B.txt": "two"})
        assert parts["A.txt"] == "one"
        assert set(parts) == {
            (source / "output/2026/A.txt").as_posix(),
            (source / "output/2026/B.txt").as_posix(),
        }
        assert not source.exists()
        project.save_to({"base": str(destination)}, mode=selection)
        assert (destination / "output/2026/A.txt").read_text() == "one"
        assert (destination / "output/2026/B.txt").read_text() == "two"
        assert not source.exists()
        project.save(mode=selection)
        assert (source / "output/2026/A.txt").read_text() == "one"
        assert (source / "output/2026/B.txt").read_text() == "two"

    def test_existing_partitions_can_be_assigned_without_a_folder(self, tmp_path):
        source = tmp_path / "a.txt"
        source.write_text("before")
        reads = []

        class Data(Catalog):
            parts: PartitionMap[str] = partition_field(
                "{base}/*.txt", reader=lambda path: reads.append(path) or "read", writer=write_text
            )

        data = Data.load({"base": str(tmp_path)})
        data.parts["a.txt"] = "after"
        assert reads == []
        data.save()
        assert source.read_text() == "after"
        with pytest.raises(TypeError, match="enclosing folder_field"):
            data.parts["new.txt"] = "new"
        assert len(data.parts) == 1

    def test_read_only_maps_allow_in_memory_replacement_but_not_new_entries(self, tmp_path):
        (tmp_path / "a.txt").write_text("before")

        class Inputs(Catalog):
            parts: PartitionMap[str] = partition_field("*.txt", reader=lambda path: "original")

        class Root(Catalog):
            InputsType = Inputs
            inputs: InputsType = folder_field("{base}")

        data = Root.load({"base": str(tmp_path)})
        data.inputs.parts["a.txt"] = "memory only"
        assert data.inputs.parts["a.txt"] == "memory only"
        with pytest.raises(TypeError, match="requires a writer"):
            data.inputs.parts["new.txt"] = "new"
        data.save()
        assert (tmp_path / "a.txt").read_text() == "before"

    @pytest.mark.parametrize("mode", ["read", "both"])
    def test_unrooted_read_modes_still_load(self, tmp_path, mode):
        (tmp_path / "a.txt").write_text("one")

        class Data(Catalog):
            parts: PartitionMap[str] = partition_field(
                "{base}/*.txt", reader=lambda path: Path(path).read_text(), mode=mode
            )

        assert Data.load({"base": str(tmp_path)}).parts["a.txt"] == "one"

    def test_assignment_validates_atomically_and_save_rechecks_mutation(self, tmp_path):
        writes = []

        class Output(Catalog):
            parts: PartitionMap[list[int]] = partition_field(
                "*.txt", mode="write", writer=lambda value, path: writes.append(value)
            )

        class Root(Catalog):
            OutputType = Output
            output: OutputType = folder_field("{base}")

        root = Root.load({"base": str(tmp_path)})
        parts = root.output.parts
        with pytest.raises(ValidationError):
            parts["bad.txt"] = ["bad"]  # ty: ignore[invalid-assignment]  # pyright: ignore[reportArgumentType]
        assert list(parts) == []
        parts["a.txt"] = ["1"]  # ty: ignore[invalid-assignment]  # pyright: ignore[reportArgumentType]
        assert parts["a.txt"] == [1]
        original = parts["a.txt"]
        with pytest.raises(ValidationError):
            parts["a.txt"] = ["bad"]  # ty: ignore[invalid-assignment]  # pyright: ignore[reportArgumentType]
        assert parts["a.txt"] is original
        original.append("bad")  # ty: ignore[invalid-argument-type]  # pyright: ignore[reportArgumentType]
        with pytest.raises(ValidationError):
            root.save()
        assert writes == []
        root.save(validate=False)
        assert writes == [[1, "bad"]]

    @pytest.mark.parametrize(
        "key",
        [
            "/outside.txt",
            r"C:\outside.txt",
            r"C:outside.txt",
            "s3://bucket/a.txt",
            "../a.txt",
            "a/../b.txt",
            "",
            ".",
            "folder/",
            "not.csv",
        ],
    )
    def test_new_keys_must_be_relative_files_matching_the_glob(self, tmp_path, key):
        parts = Project.load({"base": str(tmp_path)}).output.parts
        with pytest.raises(ValueError):
            parts[key] = "invalid"
        assert list(parts) == []

    def test_aliases_deletion_and_assignment_survive_invalidation(self, tmp_path):
        parts = Project.load({"base": str(tmp_path)}).output.parts
        parts[r"year\a.txt"] = "one"
        parts["./year/a.txt"] = "updated"
        parts["other/a.txt"] = "two"
        assert len(parts) == 2
        with pytest.raises(KeyError, match="ambiguous"):
            parts["a.txt"] = "ambiguous"
        parts.invalidate()
        parts.invalidate("year/a.txt")
        assert parts["year/a.txt"] == "updated"
        del parts["other/a.txt"]
        assert parts["a.txt"] == "updated"
        assert len(parts) == 1
        parts.clear()
        assert len(parts) == 0
        assert list(parts.loaded_items()) == []

    def test_invalidation_discards_reads_but_keeps_assignments_and_deletion_keeps_files(
        self, tmp_path
    ):
        source = tmp_path / "a.txt"
        source.write_text("original")
        (tmp_path / "b.txt").write_text("other")
        reads = []

        class Data(Catalog):
            parts: PartitionMap[str] = partition_field(
                "{base}/*.txt", reader=lambda path: reads.append(path) or Path(path).read_text()
            )

        parts = Data.load({"base": str(tmp_path)}).parts
        assert parts["a.txt"] == "original"
        assert parts["b.txt"] == "other"
        parts["a.txt"] = "assigned"
        parts.invalidate()
        assert parts["a.txt"] == "assigned"
        assert parts["b.txt"] == "other"
        assert len(reads) == 3
        del parts["a.txt"]
        assert source.read_text() == "original"
        parts.clear()
        assert (tmp_path / "b.txt").exists()

    def test_write_only_format_ignores_reader_and_existing_files(self, tmp_path):
        (tmp_path / "existing.txt").write_text("existing")
        fmt = FileFormat(
            name="text", reader=lambda path: pytest.fail("reader ran"), writer=write_text
        )

        class Data(Catalog):
            parts: PartitionMap[str] = partition_field("*.txt", format=fmt, mode="write")

        class Root(Catalog):
            DataType = Data
            data: DataType = folder_field("{base}")

        data = Root.load({"base": str(tmp_path)})
        assert len(data.data.parts) == 0
        data.data.parts["new.txt"] = "new"
        data.save(partitions="all")
        assert (tmp_path / "existing.txt").read_text() == "existing"
        assert (tmp_path / "new.txt").read_text() == "new"

    def test_collision_preflight_prevents_all_writers(self, tmp_path):
        writes = []

        class Data(Catalog):
            first: int = catalog_field(writer=lambda value, ctx: writes.append("first"))
            parts: PartitionMap[str] = partition_field(
                "{base}/*.txt",
                reader=lambda path: path,
                writer=lambda value, path: writes.append(path),
            )

        data = Data.load({"base": str(tmp_path)})
        data.first = 1
        parts = PartitionMap(
            {"a/value.txt": "a/value.txt", "b/value.txt": "b/value.txt"}, reader=lambda path: path
        )
        data.parts = parts
        assert parts["a/value.txt"]
        assert parts["b/value.txt"]
        with pytest.raises(ValueError, match="Multiple partitions"):
            data.save_to({"base": str(tmp_path)})
        assert writes == []

    def test_all_partition_validation_loads_entries_before_write_preparation(self, tmp_path):
        (tmp_path / "a.txt").write_text("one")
        (tmp_path / "b.txt").write_text("two")
        writes = []

        class Data(Catalog):
            parts: PartitionMap[str] = partition_field(
                "{base}/*.txt",
                reader=lambda path: Path(path).read_text(),
                writer=lambda value, path: writes.append(Path(path).name),
            )

        data = Data.load({"base": str(tmp_path)})
        _ = data.parts
        data.save(partitions="all")
        assert writes == ["a.txt", "b.txt"]

    def test_partition_writer_failure_retains_field_failure_reporting(self, tmp_path):
        failure = OSError("disk full")
        writes = []

        def write(value, path):
            writes.append(Path(path).name)
            if path.endswith("b.txt"):
                raise failure

        class Data(Catalog):
            parts: PartitionMap[str] = partition_field("*.txt", writer=write, mode="write")

        class Root(Catalog):
            DataType = Data
            data: DataType = folder_field("{base}")

        root = Root.load({"base": str(tmp_path)})
        root.data.parts.update({"a.txt": "one", "b.txt": "two", "c.txt": "three"})
        with pytest.raises(CatalogSaveError) as caught:
            root.save()
        assert caught.value.failed_field == "data.parts"
        assert caught.value.completed_fields == ()
        assert caught.value.__cause__ is failure
        assert writes == ["a.txt", "b.txt"]

    @pytest.mark.parametrize("mode", ["invalid", "write"])
    def test_invalid_mode_or_missing_writer_rejected_at_declaration(self, mode):
        with pytest.raises((ValueError, TypeError)):
            partition_field("*.txt", reader=lambda path: path, mode=mode)

    def test_read_edit_add_and_export_keep_glob_subdirectories(self, tmp_path):
        source = tmp_path / "source/data/parts"
        source.mkdir(parents=True)
        (source / "a.txt").write_text("original")
        (source / "unloaded.txt").write_text("unloaded")

        class Data(Catalog):
            parts: PartitionMap[str] = partition_field(
                "parts/**/*.txt", reader=lambda path: Path(path).read_text(), writer=write_text
            )

        class Root(Catalog):
            DataType = Data
            data: DataType = folder_field("{base}/data")

        root = Root.load({"base": str(tmp_path / "source")})
        parts = root.data.parts
        parts["a.txt"] = "edited"
        parts["parts/new/b.txt"] = "new"
        root.save_to({"base": str(tmp_path / "export")})
        exported = tmp_path / "export/data/parts"
        assert (exported / "a.txt").read_text() == "edited"
        assert (exported / "new/b.txt").read_text() == "new"
        assert not (exported / "unloaded.txt").exists()
        assert (source / "a.txt").read_text() == "original"
        root.save()
        assert (source / "a.txt").read_text() == "edited"
        assert (source / "new/b.txt").read_text() == "new"
        assert (source / "unloaded.txt").read_text() == "unloaded"

    def test_new_remote_partitions_validate_export_and_save_without_discovery(self, tmp_path):
        import fsspec

        prefix = f"memory://{tmp_path.as_posix().lstrip('/')}"
        fs = fsspec.filesystem("memory")

        def write(value, path):
            with fsspec.open(path, "w") as stream:
                stream.write(value)  # pyright: ignore[reportAttributeAccessIssue]

        class Data(Catalog):
            parts: PartitionMap[str] = partition_field("**/*.txt", writer=write, mode="write")

        class Root(Catalog):
            DataType = Data
            data: DataType = folder_field("{base}/data")

        try:
            root = Root.load({"base": f"{prefix}/source"})
            root.data.parts["2026/a.txt"] = "one"
            root.data.parts["2026/b.txt"] = "two"
            root.save_to({"base": f"{prefix}/export"})
            assert fs.cat(f"{prefix}/export/data/2026/a.txt") == b"one"
            assert fs.cat(f"{prefix}/export/data/2026/b.txt") == b"two"
            assert not fs.exists(f"{prefix}/source")
            root.save()
            assert fs.cat(f"{prefix}/source/data/2026/a.txt") == b"one"
        finally:
            if fs.exists(prefix):
                fs.rm(prefix, recursive=True)

    def test_deletion_removes_pending_writes_and_clear_does_not_read(self, tmp_path):
        root = Project.load({"base": str(tmp_path)})
        root.output.parts.update({"a.txt": "one", "b.txt": "two"})
        del root.output.parts["a.txt"]
        root.save()
        assert not (tmp_path / "output/a.txt").exists()
        assert (tmp_path / "output/b.txt").read_text() == "two"
        parts = PartitionMap(
            {"unread.txt": "unread.txt"}, lambda path: pytest.fail("read during clear")
        )
        parts.clear()
        assert len(parts) == 0

    def test_read_only_catalog_policy_allows_creation_but_only_exports(self, tmp_path):
        root = Project.load({"base": str(tmp_path / "source")}, allow_save=False)
        root.output.parts["a.txt"] = "one"
        with pytest.raises(TypeError, match="allow_save=False"):
            root.save()
        root.save_to({"base": str(tmp_path / "export")})
        assert (tmp_path / "export/output/a.txt").read_text() == "one"
        assert not (tmp_path / "source").exists()

    def test_canonical_alias_creation_does_not_add_a_second_destination(self, tmp_path):
        parts = Project.load({"base": str(tmp_path)}).output.parts
        parts["nested/a.txt"] = "one"
        with pytest.raises(ValueError, match="aliases existing"):
            parts["nested/./a.txt"] = "alias"
        assert len(parts) == 1
        assert parts["nested/a.txt"] == "one"

    def test_new_paths_share_the_source_prefix_when_working_directory_changes(
        self, tmp_path, monkeypatch
    ):
        monkeypatch.chdir(tmp_path)
        root = Project.load({"base": "data"})
        parts = root.output.parts
        elsewhere = tmp_path / "elsewhere"
        elsewhere.mkdir()
        monkeypatch.chdir(elsewhere)
        parts["year/a.txt"] = "one"
        assert list(parts) == [(tmp_path / "data/output/year/a.txt").as_posix()]
        root.save_to({"base": str(tmp_path / "export")})
        assert (tmp_path / "export/output/year/a.txt").read_text() == "one"
        root.save()
        assert (tmp_path / "data/output/year/a.txt").read_text() == "one"
        assert not (elsewhere / "data").exists()
        # Identical template parameters are still an explicit export to the current directory.
        root.save_to({"base": "data"})
        assert (elsewhere / "data/output/year/a.txt").read_text() == "one"
        parts["year/a.txt"] = "two"
        root.save()
        assert (tmp_path / "data/output/year/a.txt").read_text() == "two"
        assert (elsewhere / "data/output/year/a.txt").read_text() == "one"

    @pytest.mark.parametrize("key", [1, None, (2026, "A")])
    def test_new_keys_are_path_strings(self, tmp_path, key):
        parts = Project.load({"base": str(tmp_path)}).output.parts
        with pytest.raises(TypeError, match="keys must be strings"):
            parts[key] = "invalid"
        assert len(parts) == 0

    def test_new_keys_obey_fixed_glob_directories_and_nonrecursive_depth(self, tmp_path):
        class Data(Catalog):
            parts: PartitionMap[str] = partition_field(
                "customers/*.txt", writer=write_text, mode="write"
            )

        class Root(Catalog):
            DataType = Data
            data: DataType = folder_field("{base}")

        root = Root.load({"base": str(tmp_path)})
        root.data.parts["customers/A.txt"] = "one"
        for key in ("B.txt", "customers/nested/B.txt", "customers/B.csv"):
            with pytest.raises(ValueError, match="does not match"):
                root.data.parts[key] = "wrong pattern"
        root.save()
        assert (tmp_path / "customers/A.txt").read_text() == "one"
        assert len(root.data.parts) == 1

    def test_existing_relative_glob_can_be_edited_without_a_folder(self, tmp_path, monkeypatch):
        monkeypatch.chdir(tmp_path)
        Path("a.txt").write_text("before")

        class Data(Catalog):
            parts: PartitionMap[str] = partition_field(
                "*.txt", reader=lambda path: Path(path).read_text(), writer=write_text
            )

        data = Data.load()
        data.parts["a.txt"] = "after"
        data.save()
        assert Path("a.txt").read_text() == "after"
        with pytest.raises(TypeError, match="enclosing folder_field"):
            data.parts["new.txt"] = "new"

    def test_typed_dataframe_output_uses_the_existing_csv_format(self, tmp_path):
        pd = pytest.importorskip("pandas")
        from daglite.catalog.formats.pandas import pandas_csv

        class Tables(Catalog):
            Frame = pd.DataFrame
            parts: PartitionMap[Frame] = partition_field("*.csv", format=pandas_csv, mode="write")

        class Root(Catalog):
            TablesType = Tables
            tables: TablesType = folder_field("{base}")

        root = Root.load({"base": str(tmp_path)})
        frame = pd.DataFrame({"customer": ["A"], "total": [42]})
        root.tables.parts["A.csv"] = frame
        assert root.tables.parts["A.csv"] is frame
        with pytest.raises(ValidationError):
            root.tables.parts["bad.csv"] = "not a dataframe"  # ty: ignore[invalid-assignment]
        root.save()
        pd.testing.assert_frame_equal(pd.read_csv(tmp_path / "A.csv"), frame)

    def test_discovered_partitions_keep_original_destinations_after_chdir(
        self, tmp_path, monkeypatch
    ):
        monkeypatch.chdir(tmp_path)
        source = tmp_path / "data/a.txt"
        source.parent.mkdir()
        source.write_text("original")

        class Data(Catalog):
            parts: PartitionMap[str] = partition_field(
                "*.txt", reader=lambda path: Path(path).read_text(), writer=write_text
            )

        class Root(Catalog):
            DataType = Data
            data: DataType = folder_field("{base}")

        root = Root.load({"base": "data"})
        parts = root.data.parts
        assert parts["a.txt"] == "original"
        elsewhere = tmp_path / "elsewhere"
        elsewhere.mkdir()
        monkeypatch.chdir(elsewhere)
        parts["a.txt"] = "updated"
        root.save()
        assert source.read_text() == "updated"
        assert not (elsewhere / "data").exists()
        root.save_to({"base": "archive"})
        assert (elsewhere / "archive/a.txt").read_text() == "updated"

    def test_source_destination_collision_is_detected_before_any_writes(self, tmp_path):
        writes = []
        shared = (tmp_path / "same.txt").as_posix()

        class Data(Catalog):
            first: int = catalog_field(writer=lambda value, ctx: writes.append("first"))
            parts: PartitionMap[str] = partition_field(
                "{base}/*.txt",
                reader=lambda path: path,
                writer=lambda value, path: writes.append(path),
            )

        data = Data.load({"base": str(tmp_path)})
        data.first = 1
        data.parts = PartitionMap({"one": shared, "two": shared}, reader=lambda path: path)
        assert data.parts["one"]
        assert data.parts["two"]
        with pytest.raises(ValueError, match="Multiple partitions"):
            data.save()
        assert writes == []
