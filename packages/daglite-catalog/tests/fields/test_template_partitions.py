from __future__ import annotations

from pathlib import Path

import pytest
from pydantic import ValidationError

from daglite.catalog import Catalog
from daglite.catalog import CatalogSaveError
from daglite.catalog import PartitionMap
from daglite.catalog import catalog_field
from daglite.catalog import folder_field
from daglite.catalog import partition_template_field


def write_text(value, path):
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(value)


class TestTemplatePartitions:
    def test_composite_keys_discover_lazily_without_key_context_parameters(self, tmp_path):
        source = tmp_path / "2026/A.txt"
        source.parent.mkdir()
        source.write_text("one")
        (tmp_path / "notes").mkdir()
        (tmp_path / "notes/ignored.txt").write_text("ignore")
        reads = []

        class Data(Catalog):
            parts: PartitionMap[str, tuple[int, str]] = partition_template_field(
                "{base}/{year:04d}/{customer}.txt",
                partition_keys=("year", "customer"),
                reader=lambda path: reads.append(path) or Path(path).read_text(),
                writer=write_text,
            )

        assert Data.__catalog_params__ == frozenset({"base"})
        data = Data.load({"base": str(tmp_path)})
        assert list(data.parts) == [(2026, "A")]
        assert reads == []
        assert data.parts[2026, "A"] == "one"
        assert reads == [source.as_posix()]
        data.parts[2026, "B"] = "two"
        data.save()
        assert (tmp_path / "2026/B.txt").read_text() == "two"

    @pytest.mark.parametrize("selection", ["all", "loaded", "accessed"])
    def test_write_only_without_folder_exports_and_retains_source_after_chdir(
        self, tmp_path, monkeypatch, selection
    ):
        from daglite.catalog.fields import template

        monkeypatch.chdir(tmp_path)
        monkeypatch.setattr(template, "fsspec_glob", lambda pattern: pytest.fail("discovery ran"))

        class Data(Catalog):
            parts: PartitionMap[str, tuple[int, str]] = partition_template_field(
                "{base}/{year:04d}/{customer}.txt",
                partition_keys=("year", "customer"),
                mode="write",
                writer=write_text,
            )

        data = Data.load({"base": "source"})
        assert len(data.parts) == 0
        data.parts[26, "A"] = "one"
        elsewhere = tmp_path / "elsewhere"
        elsewhere.mkdir()
        monkeypatch.chdir(elsewhere)
        data.parts[26, "B"] = "two"
        data.save_to({"base": "export"}, mode=selection)
        assert (elsewhere / "export/0026/A.txt").read_text() == "one"
        assert not (tmp_path / "source").exists()
        data.save(mode=selection)
        assert (tmp_path / "source/0026/A.txt").read_text() == "one"
        assert (tmp_path / "source/0026/B.txt").read_text() == "two"
        assert not (elsewhere / "source").exists()

    def test_folder_prefixes_and_declared_key_order(self, tmp_path):
        class Reports(Catalog):
            parts: PartitionMap[str, tuple[str, int]] = partition_template_field(
                "{year:04d}/{customer}.txt",
                partition_keys=("customer", "year"),
                writer=write_text,
                mode="write",
            )

        class Group(Catalog):
            ReportsType = Reports
            reports: ReportsType = folder_field("reports")

        class Project(Catalog):
            GroupType = Group
            group: GroupType = folder_field("{base}/group")

        project = Project.load({"base": str(tmp_path / "source")})
        project.group.reports.parts["A", 2026] = "one"
        project.save_to({"base": str(tmp_path / "archive")})
        assert (tmp_path / "archive/group/reports/2026/A.txt").read_text() == "one"
        project.save()
        assert (tmp_path / "source/group/reports/2026/A.txt").read_text() == "one"

    @pytest.mark.parametrize(
        "field, key, filename",
        [
            ("{key}.txt", "A", "A.txt"),
            ("{key:s}.txt", "A", "A.txt"),
            ("{key}", "A-B.C", "A-B.C"),
            ("{key}.tar.gz", "A.tar.gz", "A.tar.gz.tar.gz"),
            ("{key:d}.txt", -26, "-26.txt"),
            ("{key:04d}.txt", -26, "-026.txt"),
        ],
    )
    def test_single_scalar_keys_round_trip(self, tmp_path, field, key, filename):
        class Data(Catalog):
            parts: PartitionMap[str, object] = partition_template_field(
                "{base}/" + field,
                partition_keys=("key",),
                writer=write_text,
                mode="write",
            )

        data = Data.load({"base": str(tmp_path)})
        data.parts[key] = "one"
        assert list(data.parts) == [key]
        assert data.parts[key] == "one"
        data.save()
        assert (tmp_path / filename).read_text() == "one"

    @pytest.mark.parametrize(
        "pattern, keys",
        [
            ("{key:.2f}.csv", ("key",)),
            ("{key:.3}.csv", ("key",)),
            ("{key!r}.csv", ("key",)),
            ("{key:>10}.csv", ("key",)),
            ("{key:04x}.csv", ("key",)),
            ("{key:4d}.csv", ("key",)),
            ("{key:0{width}d}.csv", ("key",)),
            ("{key.x}.csv", ("key",)),
            ("{0}.csv", ("key",)),
            ("{a}{b}.csv", ("a", "b")),
            ("{key}/{key}.csv", ("key",)),
            ("{other}.csv", ("key",)),
            ("{key}.csv", ("key", "key")),
            ("{key}.csv", ()),
            ("{key}://bucket/file.csv", ("key",)),
            ("{a}{separator}{b}.txt", ("a", "b")),
            ("report_{key}.txt", ("key",)),
            ("{key}_report.txt", ("key",)),
            ("{key}.{extension}", ("key",)),
            ("{prefix}{key}.txt", ("key",)),
            ("{key}.archive/summary.txt", ("key",)),
        ],
    )
    def test_unsupported_templates_fail_before_any_io(self, pattern, keys):
        with pytest.raises(ValueError):
            partition_template_field(pattern, partition_keys=keys, writer=write_text, mode="write")

    @pytest.mark.parametrize(
        "key",
        [
            (2026,),
            (2026, "A", "B"),
            [2026, "A"],
            (True, "A"),
            ("2026", "A"),
            (2026, 1),
            (2026, "../A"),
            (2026, ""),
            (2026, r"a\b"),
            (2026, ".."),
        ],
    )
    def test_invalid_keys_leave_map_unchanged(self, tmp_path, key):
        class Data(Catalog):
            parts: PartitionMap[str, tuple[int, str]] = partition_template_field(
                "{base}/{year:04d}/{customer}.txt",
                partition_keys=("year", "customer"),
                writer=write_text,
                mode="write",
            )

        parts = Data.load({"base": str(tmp_path)}).parts
        with pytest.raises((TypeError, ValueError)):
            parts[key] = "bad"
        assert len(parts) == 0

    def test_noncanonical_numeric_name_is_rejected(self, tmp_path):
        (tmp_path / "26.txt").write_text("one")

        class Data(Catalog):
            parts: PartitionMap[str, int] = partition_template_field(
                "{base}/{year:04d}.txt",
                partition_keys=("year",),
                reader=lambda path: path,
            )

        with pytest.raises(ValueError, match="noncanonical"):
            _ = Data.load({"base": str(tmp_path)}).parts

    def test_assignment_validation_invalidation_and_deletion(self, tmp_path):
        class Data(Catalog):
            parts: PartitionMap[list[int], int] = partition_template_field(
                "{base}/{year:d}.txt",
                partition_keys=("year",),
                writer=lambda value, path: None,
                mode="write",
            )

        data = Data.load({"base": str(tmp_path)})
        parts = data.parts
        parts[2026] = ["1"]  # ty: ignore[invalid-assignment]  # pyright: ignore[reportArgumentType]
        assert parts[2026] == [1]
        with pytest.raises(ValidationError):
            parts[2027] = ["bad"]  # ty: ignore[invalid-assignment]  # pyright: ignore[reportArgumentType]
        parts.invalidate()
        assert parts[2026] == [1]
        parts[2026].append("bad")  # ty: ignore[invalid-argument-type]  # pyright: ignore[reportArgumentType]
        with pytest.raises(ValidationError):
            data.save()
        del parts[2026]
        assert len(parts) == 0
        parts[2028] = [2]
        parts.clear()
        assert list(parts) == []

    def test_missing_export_parameter_prevents_unrelated_writes(self, tmp_path):
        writes = []

        class Data(Catalog):
            first: int = catalog_field(writer=lambda value, ctx: writes.append("first"))
            parts: PartitionMap[str] = partition_template_field(
                "{base}/{customer}.txt",
                partition_keys=("customer",),
                writer=lambda value, path: writes.append(path),
                mode="write",
            )

        data = Data.load({"base": str(tmp_path)})
        data.first = 1
        data.parts["A"] = "one"
        with pytest.raises(KeyError, match="base"):
            data.save_to({})
        assert writes == []

    @pytest.mark.parametrize("mode", ["read", "both"])
    def test_read_only_without_folder_and_in_memory_replacement(self, tmp_path, mode):
        source = tmp_path / "A.txt"
        source.write_text("original")

        class Data(Catalog):
            parts: PartitionMap[str] = partition_template_field(
                "{base}/{customer}.txt",
                partition_keys=("customer",),
                reader=lambda path: Path(path).read_text(),
                mode=mode,
            )

        data = Data.load({"base": str(tmp_path)})
        assert data.parts["A"] == "original"
        data.parts["A"] = "memory only"
        with pytest.raises(TypeError, match="requires a writer"):
            data.parts["B"] = "new"
        data.save()
        assert source.read_text() == "original"

    def test_remote_discovery_creation_and_export(self, tmp_path):
        import fsspec

        prefix = f"memory://{tmp_path.as_posix().lstrip('/')}"
        fs = fsspec.filesystem("memory")
        with fsspec.open(f"{prefix}/source/2026/A.txt", "w") as stream:
            stream.write("original")  # pyright: ignore[reportAttributeAccessIssue]

        def write(value, path):
            with fsspec.open(path, "w") as stream:
                stream.write(value)  # pyright: ignore[reportAttributeAccessIssue]

        class Data(Catalog):
            parts: PartitionMap[str, tuple[int, str]] = partition_template_field(
                "{base}/{year:04d}/{customer}.txt",
                partition_keys=("year", "customer"),
                reader=lambda path: fs.cat(path).decode(),
                writer=write,
            )

        try:
            data = Data.load({"base": f"{prefix}/source"})
            assert list(data.parts) == [(2026, "A")]
            data.parts[2026, "A"] = "edited"
            data.parts[2026, "B"] = "new"
            data.save_to({"base": f"{prefix}/export"})
            assert fs.cat(f"{prefix}/export/2026/A.txt") == b"edited"
            assert fs.cat(f"{prefix}/export/2026/B.txt") == b"new"
            assert fs.cat(f"{prefix}/source/2026/A.txt") == b"original"
            data.save()
            assert fs.cat(f"{prefix}/source/2026/B.txt") == b"new"
        finally:
            fs.rm(prefix, recursive=True)

    def test_fixed_literals_and_context_parameters_escape_glob_and_format_characters(
        self, tmp_path
    ):
        source = tmp_path / "[source] {literal}"
        source.mkdir()
        (source / "report_{fixed}").mkdir()
        (source / "report_{fixed}/A.txt").write_text("one")

        class Data(Catalog):
            parts: PartitionMap[str] = partition_template_field(
                "{base}/report_{{fixed}}/{customer}.txt",
                partition_keys=("customer",),
                reader=lambda path: Path(path).read_text(),
                writer=write_text,
            )

        data = Data.load({"base": str(source)})
        assert data.parts["A"] == "one"
        data.parts["Å 客户"] = "two"
        data.save_to({"base": str(tmp_path / "[archive] {literal}")})
        assert (tmp_path / "[archive] {literal}/report_{fixed}/Å 客户.txt").read_text() == "two"

    def test_template_format_reader_writer_and_failure_reporting(self, tmp_path):
        pd = pytest.importorskip("pandas")
        from daglite.catalog.formats.pandas import pandas_csv

        class Tables(Catalog):
            Frame = pd.DataFrame
            parts: PartitionMap[Frame] = partition_template_field(
                "{base}/{customer}.csv",
                partition_keys=("customer",),
                format=pandas_csv,
            )

        pd.DataFrame({"value": [1]}).to_csv(tmp_path / "A.csv", index=False)
        data = Tables.load({"base": str(tmp_path)})
        pd.testing.assert_frame_equal(data.parts["A"], pd.DataFrame({"value": [1]}))
        data.parts["B"] = pd.DataFrame({"value": [2]})
        with pytest.raises(ValidationError):
            data.parts["C"] = "bad"  # ty: ignore[invalid-assignment]
        data.save()
        pd.testing.assert_frame_equal(pd.read_csv(tmp_path / "B.csv"), pd.DataFrame({"value": [2]}))

        failure = OSError("disk full")

        def fail(value, path):
            raise failure

        class Failed(Catalog):
            parts: PartitionMap[str, int] = partition_template_field(
                "{base}/{year:d}.txt",
                partition_keys=("year",),
                writer=fail,
                mode="write",
            )

        failed = Failed.load({"base": str(tmp_path)})
        failed.parts[2026] = "one"
        with pytest.raises(CatalogSaveError) as caught:
            failed.save()
        assert caught.value.failed_field == "parts"
        assert caught.value.__cause__ is failure

    def test_absolute_template_rejected_only_beneath_a_folder(self, tmp_path):
        class Data(Catalog):
            parts: PartitionMap[str] = partition_template_field(
                "{base}/{customer}.txt",
                partition_keys=("customer",),
                writer=write_text,
                mode="write",
            )

        class Root(Catalog):
            DataType = Data
            data: DataType = folder_field("{base}/data")

        with pytest.raises(ValueError, match="absolute path"):
            Root.load({"base": str(tmp_path)}).data
        data = Data.load({"base": str(tmp_path)})
        data.parts["A"] = "one"
        data.save()
        assert (tmp_path / "A.txt").read_text() == "one"

    def test_read_only_catalog_exports_and_key_fields_do_not_become_fixed_parameters(
        self, tmp_path
    ):
        class Data(Catalog):
            parts: PartitionMap[str, tuple[int, str]] = partition_template_field(
                "{base}/{year:04d}/{customer}.txt",
                partition_keys=("year", "customer"),
                writer=write_text,
                mode="write",
            )

        data = Data.load({"base": str(tmp_path / "source"), "year": 1999}, allow_save=False)
        data.parts[2026, "A"] = "one"
        with pytest.raises(TypeError, match="allow_save=False"):
            data.save()
        data.save_to({"base": str(tmp_path / "export"), "year": 2000})
        assert (tmp_path / "export/2026/A.txt").read_text() == "one"
        assert not (tmp_path / "source").exists()

    def test_export_filename_collision_prevents_every_writer(self, tmp_path, monkeypatch):
        monkeypatch.setattr(
            "daglite.catalog.fields._partition.partition_destination_identity",
            lambda path: path if "://" in path else path.casefold(),
        )
        writes = []

        class Data(Catalog):
            first: int = catalog_field(writer=lambda value, ctx: writes.append("first"))
            parts: PartitionMap[str] = partition_template_field(
                "{base}/{customer}.txt",
                partition_keys=("customer",),
                writer=lambda value, path: writes.append(path),
                mode="write",
            )

        data = Data.load({"base": f"memory://{tmp_path.name}/source"})
        data.first = 1
        data.parts["A"] = "one"
        data.parts["a"] = "two"
        with pytest.raises(ValueError, match="Multiple partitions"):
            data.save_to({"base": str(tmp_path)})
        assert writes == []

    @pytest.mark.parametrize(
        "kwargs",
        [
            {"mode": "invalid", "reader": str},
            {"mode": "write", "reader": str},
            {"reader": None},
        ],
    )
    def test_io_configuration_uses_shared_partition_validation(self, kwargs):
        with pytest.raises((ValueError, TypeError)):
            partition_template_field("{key}.csv", partition_keys=("key",), **kwargs)

    def test_discovered_key_types_must_match_the_map_annotation(self, tmp_path):
        (tmp_path / "A.txt").write_text("one")
        reads = []

        class Data(Catalog):
            parts: PartitionMap[str, int] = partition_template_field(
                "{base}/{customer}.txt",
                partition_keys=("customer",),
                reader=lambda path: reads.append(path) or "one",
            )

        with pytest.raises(ValidationError):
            _ = Data.load({"base": str(tmp_path)}).parts
        assert reads == []

    def test_key_annotation_constraints_are_checked_atomically(self, tmp_path):
        from typing import Annotated

        from pydantic import Field

        class Data(Catalog):
            Year = Annotated[int, Field(ge=2000)]
            parts: PartitionMap[str, Year] = partition_template_field(
                "{base}/{year:d}.txt",
                partition_keys=("year",),
                writer=write_text,
                mode="write",
            )

        parts = Data.load({"base": str(tmp_path)}).parts
        with pytest.raises(ValidationError):
            parts[1999] = "bad year"
        assert len(parts) == 0
        parts[2026] = "one"
        assert list(parts) == [2026]

    def test_multiple_components_with_separator_characters_in_keys_round_trip(self, tmp_path):
        class Data(Catalog):
            parts: PartitionMap[str, tuple[str, int, str]] = partition_template_field(
                "{base}/{customer}/{year:04d}/{report}.tar.gz",
                partition_keys=("customer", "year", "report"),
                reader=lambda path: Path(path).read_text(),
                writer=write_text,
            )

        data = Data.load({"base": str(tmp_path)})
        key = ("A-B.C", 26, "D-E.tar.gz")
        data.parts[key] = "one"
        data.save()
        assert (tmp_path / "A-B.C/0026/D-E.tar.gz.tar.gz").read_text() == "one"
        reloaded = Data.load({"base": str(tmp_path)})
        assert list(reloaded.parts) == [key]
        assert reloaded.parts[key] == "one"

    @pytest.mark.parametrize("separator", ["-", "__", ".", "~+"])
    def test_literal_separators_round_trip_and_reject_reserved_characters(
        self, tmp_path, separator
    ):
        class Data(Catalog):
            parts: PartitionMap[str, tuple[str, str]] = partition_template_field(
                "{base}/{first}" + separator + "{last}.txt",
                partition_keys=("first", "last"),
                reader=lambda path: Path(path).read_text(),
                writer=write_text,
            )

        data = Data.load({"base": str(tmp_path)})
        data.parts["A", "B"] = "one"
        for key in [("A" + separator[0], "B"), ("A", separator[-1] + "B")]:
            with pytest.raises(ValueError, match="separator"):
                data.parts[key] = "bad"
        assert list(data.parts) == [("A", "B")]
        data.save()
        assert (tmp_path / f"A{separator}B.txt").read_text() == "one"
        assert Data.load({"base": str(tmp_path)}).parts["A", "B"] == "one"
        data.save_to({"base": str(tmp_path / "archive")})
        assert (tmp_path / f"archive/A{separator}B.txt").read_text() == "one"
        (tmp_path / f"A{separator}B{separator}C.txt").write_text("invalid")
        with pytest.raises(ValueError, match="separator"):
            _ = Data.load({"base": str(tmp_path)}).parts

    def test_all_separators_are_reserved_for_fields_sharing_a_component(self, tmp_path):
        class Data(Catalog):
            parts: PartitionMap[str, tuple[str, int, str]] = partition_template_field(
                "{base}/{customer}-{year:04d}_{report}.txt",
                partition_keys=("customer", "year", "report"),
                reader=lambda path: Path(path).read_text(),
                writer=write_text,
            )

        data = Data.load({"base": str(tmp_path)})
        data.parts["A", 26, "B"] = "one"
        for key in [("A_B", 26, "C"), ("A", 26, "B-C"), ("A", -26, "B")]:
            with pytest.raises(ValueError, match="separator"):
                data.parts[key] = "bad"
        assert list(data.parts) == [("A", 26, "B")]
        data.save()
        assert (tmp_path / "A-0026_B.txt").read_text() == "one"
        assert Data.load({"base": str(tmp_path)}).parts["A", 26, "B"] == "one"

    def test_reserved_separators_are_local_to_their_path_component(self, tmp_path):
        class Data(Catalog):
            parts: PartitionMap[str, tuple[str, str, str]] = partition_template_field(
                "{base}/{folder}/{first}-{last}.txt",
                partition_keys=("folder", "first", "last"),
                reader=lambda path: Path(path).read_text(),
                writer=write_text,
            )

        data = Data.load({"base": str(tmp_path)})
        data.parts["with-hyphens", "A.B", "C.txt"] = "one"
        data.save()
        assert (tmp_path / "with-hyphens/A.B-C.txt.txt").read_text() == "one"
        assert Data.load({"base": str(tmp_path)}).parts["with-hyphens", "A.B", "C.txt"] == "one"

    @pytest.mark.parametrize("mode", ["both", "write"])
    def test_relative_paths_capture_literal_braces_in_working_directory(
        self, tmp_path, monkeypatch, mode
    ):
        source = tmp_path / "{project}"
        (source / "data {fixed}").mkdir(parents=True)
        (source / "data {fixed}/A.txt").write_text("original")
        monkeypatch.chdir(source)

        class Data(Catalog):
            parts: PartitionMap[str] = partition_template_field(
                "{base}/{customer}.txt",
                partition_keys=("customer",),
                reader=lambda path: Path(path).read_text(),
                writer=write_text,
                mode=mode,
            )

        data = Data.load({"base": "data {fixed}"})
        if mode == "both":
            assert data.parts["A"] == "original"
        else:
            assert list(data.parts) == []
        data.parts["B"] = "new"
        destination = tmp_path / "{destination}"
        destination.mkdir()
        monkeypatch.chdir(destination)
        data.save_to({"base": "archive"})
        assert (destination / "archive/B.txt").read_text() == "new"
        data.save()
        assert (source / "data {fixed}/B.txt").read_text() == "new"
        assert not (destination / "data {fixed}").exists()

    def test_nonmatching_integer_after_many_string_fields_does_not_stall_discovery(self, tmp_path):
        import subprocess
        import sys
        import textwrap

        (tmp_path / ("-".join(["A"] * 80) + ".txt")).write_text("unrelated")
        script = textwrap.dedent("""
            import sys
            from daglite.catalog import Catalog, PartitionMap, partition_template_field

            names = tuple(f"part{i}" for i in range(9)) + ("number",)
            template = "{base}/" + "-".join("{" + name + "}" for name in names[:-1])
            template += "-{number:d}.txt"

            class Data(Catalog):
                parts: PartitionMap = partition_template_field(
                    template, partition_keys=names, reader=str, log=False
                )

            assert list(Data.load({"base": sys.argv[1]}).parts) == []
        """)
        # Keep a parser regression bounded: the old regex explores combinations of splits
        # when the final integer fails. A forward scan rejects this filename immediately.
        subprocess.run(
            [sys.executable, "-c", script, str(tmp_path)],
            check=True,
            timeout=8,
            capture_output=True,
            text=True,
        )
