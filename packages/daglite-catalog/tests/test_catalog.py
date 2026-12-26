"""Tests for daglite.catalog."""

import importlib.util
import logging
import sys
from pathlib import Path
from typing import Annotated

import pytest
from pydantic import ValidationError

from daglite.catalog import Catalog
from daglite.catalog import PartitionMap
from daglite.catalog import catalog_field
from daglite.catalog import catalog_validator
from daglite.catalog import file_field
from daglite.catalog import merge_field
from daglite.catalog import partition_field
from daglite.catalog import subcatalog_field
from daglite.catalog.formats import FileFormat

# region Helpers


def _reader(value):
    return lambda ctx: value


def _tracking_reader(value, calls: list):
    def reader(ctx):
        calls.append(ctx)
        return value

    return reader


# endregion

# region Core Fields


class TestCatalogField:
    def test_basic_read(self):
        class Data(Catalog):
            x: int = catalog_field(reader=_reader(42))

        assert Data.load(None).x == 42

    def test_context_forwarded_to_reader(self):
        class Data(Catalog):
            value: int = catalog_field(reader=lambda ctx: ctx["value"] * 2)

        assert Data.load({"value": 21}).value == 42

    def test_multiple_fields(self):
        class Data(Catalog):
            a: int = catalog_field(reader=_reader(1))
            b: str = catalog_field(reader=_reader("hello"))

        data = Data.load(None)
        assert data.a == 1
        assert data.b == "hello"

    def test_missing_annotation_raises(self):
        with pytest.raises(TypeError, match="must have a type annotation"):

            class Bad(Catalog):
                x = catalog_field(reader=_reader(1))  # type: ignore[assignment]

    def test_set_overwrites_cache(self):
        class Data(Catalog):
            x: int = catalog_field(reader=_reader(1))

        data = Data.load(None)
        data.x = 99
        assert data.x == 99

    def test_set_validates_type(self):
        class Data(Catalog):
            x: int = catalog_field(reader=_reader(1))

        with pytest.raises(ValidationError):
            Data.load(None).x = "not-an-int"  # ty: ignore[invalid-assignment]  # pyright: ignore[reportAttributeAccessIssue]

    def test_set_bypasses_reader(self):
        calls: list = []

        class Data(Catalog):
            x: int = catalog_field(reader=_tracking_reader(1, calls))

        data = Data.load(None)
        data.x = 7
        assert data.x == 7
        assert calls == []

    def test_catalog_field_log_toggle(self, caplog):
        class Data(Catalog):
            x: int = catalog_field(reader=lambda ctx: 1, log=False)

        with caplog.at_level(logging.DEBUG):
            _ = Data.load(None).x

        assert not any(
            "Loading" in record.message and "'x'" in record.message for record in caplog.records
        )

    def test_writer_only_field_raises_on_access(self):
        class Data(Catalog):
            x: int = catalog_field(writer=lambda val, ctx: None)

        with pytest.raises(TypeError, match="does not have a reader"):
            _ = Data.load(None).x

    def test_class_level_descriptor_access_returns_descriptor(self):
        class Data(Catalog):
            x: int = catalog_field(reader=_reader(1))

        # Class-level access returns the descriptor object (not a value).
        desc = Data.x  # type: ignore[misc]
        assert repr(desc).startswith("_LazyDescriptor")

    def test_set_cross_field_validator_failure_rolls_back(self):
        class Data(Catalog):
            x: int = catalog_field(reader=_reader(1))
            y: int = catalog_field(reader=_reader(10))

            @catalog_validator("x", requires=["y"])
            def check(self, x, y):
                if x > y:
                    raise ValueError("x must not exceed y")

        data = Data.load(None)
        _ = data.x  # cache x=1
        _ = data.y  # cache y=10
        data.x = 0  # valid (0 <= 10)
        assert data.x == 0

        with pytest.raises(ValueError, match="must not exceed"):
            data.x = 99  # validator fails — cache should roll back to 0
        assert data.x == 0

    def test_set_reruns_dependent_sibling_validators(self):
        """Setting x reruns validators of other cached fields that require x."""
        results: list = []

        class Data(Catalog):
            x: int = catalog_field(reader=_reader(1))
            y: int = catalog_field(reader=_reader(2))
            z: int = catalog_field(reader=_reader(3))
            w: int = catalog_field(reader=_reader(4))

            @catalog_validator("x", requires=["z"])
            def check_x(self, x, z):
                pass  # x requires z (no cycle); field_name==self.name → line 438

            @catalog_validator("z", requires=["w"])
            def check_z_unrelated(self, z, w):
                pass  # z’s validator does NOT require x → not any(...) → line 440 (continue)

            @catalog_validator("y", requires=["x"])
            def check_y(self, y, x):
                results.append((y, x))  # y requires x → lines 441-442 (descriptor + run)

        data = Data.load(None)
        _ = data.x
        _ = data.y
        _ = data.z
        _ = data.w
        results.clear()

        data.x = 5  # check_x(5, z=3) passes; loop reruns check_y(y=2, x=5)
        assert results == [(2, 5)]

    def test_set_uncached_field_validator_failure_discards_cache(self):
        """Assigning to an uncached field whose validator fails must not leave the field cached."""

        class Data(Catalog):
            x: int = catalog_field(reader=_reader(5))
            y: int = catalog_field(reader=_reader(10))

            @catalog_validator("y", requires=["x"])
            def check_y(self, y, x):
                if y < x:
                    raise ValueError("y must be >= x")

        data = Data.load(None)
        _ = data.x  # cache x=5; y is NOT in cache

        with pytest.raises(ValueError, match="y must be >= x"):
            data.y = 3  # 3 < 5 — validator fails; y was not in cache before assignment

        # y was not cached before; rollback removes it — reader returns 10 on next access
        assert data.y == 10


class TestFileField:
    def test_basic_read(self, tmp_path):
        (tmp_path / "data.txt").write_text("hello")

        class Data(Catalog):
            content: str = file_field("{base}/data.txt", reader=lambda path: Path(path).read_text())

        assert Data.load({"base": str(tmp_path)}).content == "hello"

    def test_template_no_placeholder_static_path(self, tmp_path):
        (tmp_path / "data.txt").write_text("hello")
        static_path = str(tmp_path / "data.txt")

        class Data(Catalog):
            content: str = file_field(static_path, reader=lambda path: Path(path).read_text())

        assert Data.load(None).content == "hello"

    def test_writer_via_save_catalog(self, tmp_path):
        class Data(Catalog):
            content: str = file_field(
                "{base}/out.txt",
                reader=lambda path: Path(path).read_text(),
                writer=lambda value, path: Path(path).write_text(value),  # ty: ignore[invalid-argument-type]  # pyright: ignore[reportArgumentType]
            )

        data = Data.load({"base": str(tmp_path)})
        data.content = "persisted"
        data.save()
        assert (tmp_path / "out.txt").read_text() == "persisted"

    def test_format_argument(self, tmp_path):
        (tmp_path / "data.txt").write_text("hello")

        text_format: FileFormat[str, str] = FileFormat(
            name="text",
            reader=lambda path: Path(path).read_text(),  # type: ignore[arg-type]
            writer=lambda value, path: Path(path).write_text(value),  # ty: ignore[invalid-argument-type]  # pyright: ignore[reportArgumentType]
        )

        class Data(Catalog):
            content: str = file_field("{base}/data.txt", format=text_format)

        data = Data.load({"base": str(tmp_path)})
        assert data.content == "hello"

        data.content = "updated"
        data.save()
        assert (tmp_path / "data.txt").read_text() == "updated"

    def test_mode_read_suppresses_format_writer(self, tmp_path):
        (tmp_path / "data.txt").write_text("hello")
        written: list = []
        text_format: FileFormat[str, str] = FileFormat(
            name="text",
            reader=lambda path: Path(path).read_text(),
            writer=lambda value, path: written.append(value),
        )

        class Data(Catalog):
            content: str = file_field("{base}/data.txt", format=text_format, mode="read")

        data = Data.load({"base": str(tmp_path)})
        _ = data.content
        data.save()  # mode="read" — writer suppressed; must not raise or write
        assert written == []

    def test_format_and_reader_conflict_raises(self):
        fmt: FileFormat[str, str] = FileFormat(
            name="text",
            reader=lambda p: Path(p).read_text(),
        )
        with pytest.raises(TypeError, match="format"):
            file_field("{base}/data.txt", format=fmt, reader=lambda p: Path(p).read_text())

    def test_log_false_suppresses_load_log(self, tmp_path, caplog):
        (tmp_path / "data.txt").write_text("x")

        class Data(Catalog):
            content: str = file_field(
                "{base}/data.txt", reader=lambda p: Path(p).read_text(), log=False
            )

        with caplog.at_level(logging.DEBUG):
            _ = Data.load({"base": str(tmp_path)}).content

        assert not any("Loading" in r.message and "'content'" in r.message for r in caplog.records)

    def test_log_false_with_writer_saves_correctly(self, tmp_path, caplog):
        (tmp_path / "data.txt").write_text("x")
        written: list = []

        class Data(Catalog):
            content: str = file_field(
                "{base}/data.txt",
                reader=lambda p: Path(p).read_text(),
                writer=lambda val, p: written.append(Path(p).name),
                log=False,
            )

        data = Data.load({"base": str(tmp_path)})
        _ = data.content
        with caplog.at_level(logging.DEBUG):
            data.save()

        assert written == ["data.txt"]
        assert not any("Saving" in r.message and "'content'" in r.message for r in caplog.records)

    def test_missing_context_key_raises(self, tmp_path):
        class Data(Catalog):
            content: str = file_field("{base}/data.txt", reader=lambda p: Path(p).read_text())

        with pytest.raises(ValueError, match="missing required context keys"):
            Data.load({"wrong_key": str(tmp_path)})

    def test_reader_args_forwarded(self, tmp_path):
        (tmp_path / "data.txt").write_text("hello")
        received_kwargs: list = []

        def reader(path: str, *, encoding: str = "utf-8") -> str:
            received_kwargs.append(encoding)
            with open(path, encoding=encoding) as f:
                return f.read()

        class Data(Catalog):
            content: str = file_field(
                "{base}/data.txt", reader=reader, reader_args={"encoding": "utf-8"}
            )

        _ = Data.load({"base": str(tmp_path)}).content
        assert received_kwargs == ["utf-8"]

    def test_reader_args_invalid_key_raises(self):
        def reader(path: str) -> str:
            return Path(path).read_text()

        with pytest.raises(TypeError, match="does not accept keyword argument"):
            file_field("{base}/data.txt", reader=reader, reader_args={"bogus_arg": True})

    def test_mode_write_only(self, tmp_path):
        written: list = []

        class Data(Catalog):
            out: str = file_field(
                "{base}/out.txt",
                writer=lambda val, p: written.append(val),
                mode="write",
            )

        data = Data.load({"base": str(tmp_path)})
        data.out = "value"
        data.save(mode="accessed")
        assert written == ["value"]


class TestLazyLoading:
    def test_reader_not_called_before_access(self):
        calls: list = []

        class Data(Catalog):
            x: int = catalog_field(reader=_tracking_reader(1, calls))

        Data.load(None)
        assert calls == []

    def test_reader_called_on_first_access(self):
        calls: list = []

        class Data(Catalog):
            x: int = catalog_field(reader=_tracking_reader(1, calls))

        _ = Data.load({"ctx": "ctx"}).x
        assert len(calls) == 1

    def test_reader_called_only_once(self):
        calls: list = []

        class Data(Catalog):
            x: int = catalog_field(reader=_tracking_reader(1, calls))

        data = Data.load(None)
        _ = data.x
        _ = data.x
        _ = data.x
        assert len(calls) == 1

    def test_independent_fields_load_independently(self):
        calls_a: list = []
        calls_b: list = []

        class Data(Catalog):
            a: int = catalog_field(reader=_tracking_reader(1, calls_a))
            b: int = catalog_field(reader=_tracking_reader(2, calls_b))

        data = Data.load(None)
        _ = data.a
        assert len(calls_a) == 1
        assert calls_b == []

    def test_pydantic_rejects_wrong_type(self):
        class Data(Catalog):
            x: int = catalog_field(reader=_reader("not-an-int"))  # type: ignore[assignment]

        with pytest.raises(ValidationError):
            _ = Data.load(None).x

    def test_annotated_type_accepted(self):
        class Data(Catalog):
            x: Annotated[int, ...] = catalog_field(reader=_reader(7))

        assert Data.load(None).x == 7


# endregion

# region Save Behavior


class TestSaveCatalog:
    def test_saves_fields_not_yet_accessed(self):
        """Explicit all mode loads readable fields before saving."""
        written: list = []

        class Data(Catalog):
            x: int = catalog_field(
                reader=lambda ctx: 1,
                writer=lambda val, ctx: written.append(val),
            )

        Data.load(None).save(mode="all")
        assert written == [1]

    def test_saves_already_loaded_fields(self):
        written: list = []

        class Data(Catalog):
            x: int = catalog_field(
                reader=lambda ctx: 42,
                writer=lambda val, ctx: written.append(val),
            )

        data = Data.load(None)
        _ = data.x
        data.save()
        assert written == [42]

    def test_save_mode_loaded_skips_unloaded_fields(self):
        calls: list = []
        written: list = []

        class Data(Catalog):
            x: int = catalog_field(
                reader=_tracking_reader(1, calls),
                writer=lambda val, ctx: written.append(val),
            )

        Data.load().save(mode="loaded")
        assert calls == []
        assert written == []

    def test_save_mode_loaded_saves_without_materializing_siblings(self):
        calls_b: list = []
        written: list = []

        class Data(Catalog):
            a: int = catalog_field(
                reader=lambda ctx: 1,
                writer=lambda val, ctx: written.append(("a", val)),
            )
            b: int = catalog_field(
                reader=_tracking_reader(2, calls_b),
                writer=lambda val, ctx: written.append(("b", val)),
            )

        data = Data.load(None)
        _ = data.a
        data.save(mode="loaded")

        assert written == [("a", 1)]
        assert calls_b == []

    def test_save_mode_accessed_excludes_validator_loaded_dependencies(self):
        written: list = []

        class Data(Catalog):
            primary: int = catalog_field(
                reader=lambda ctx: 1,
                writer=lambda val, ctx: written.append(("primary", val)),
            )
            dep: int = catalog_field(
                reader=lambda ctx: 2,
                writer=lambda val, ctx: written.append(("dep", val)),
            )

            @catalog_validator("primary", requires=["dep"])
            def check(self, primary, dep):
                pass

        data = Data.load(None)
        _ = data.primary
        data.save(mode="accessed")

        assert written == [("primary", 1)]

    def test_save_mode_accessed_includes_explicit_assignment(self):
        written: list = []

        class Data(Catalog):
            x: int = catalog_field(
                reader=lambda ctx: 1,
                writer=lambda val, ctx: written.append(val),
            )

        data = Data.load(None)
        data.x = 7
        data.save(mode="accessed")

        assert written == [7]

    def test_skips_fields_without_writer(self):
        class Data(Catalog):
            x: int = catalog_field(reader=lambda ctx: 1)

        Data.load(None).save(mode="all")  # must not raise

    def test_recurses_into_nested_catalog(self):
        written: list = []

        class Inner(Catalog):
            x: int = catalog_field(
                reader=lambda ctx: 1,
                writer=lambda val, ctx: written.append(val),
            )

        class Outer(Catalog):
            inner: Inner = catalog_field(reader=lambda ctx: Inner.load(ctx))

        Outer.load(None).save(mode="all")
        assert written == [1]

    def test_save_mode_loaded_recurses_only_into_loaded_nested_catalogs(self):
        written: list = []

        class Inner(Catalog):
            x: int = catalog_field(
                reader=lambda ctx: 1,
                writer=lambda val, ctx: written.append(val),
            )

        class Outer(Catalog):
            inner: Inner = catalog_field(reader=lambda ctx: Inner.load(ctx))

        data = Outer.load(None)
        data.save(mode="loaded")
        assert written == []

        inner = data.inner
        inner.x = 5
        data.save(mode="loaded")
        assert written == [5]

    def test_explicit_outer_writer_takes_precedence_over_recursion(self):
        inner_written: list = []
        outer_written: list = []

        class Inner(Catalog):
            x: int = catalog_field(
                reader=lambda ctx: 1,
                writer=lambda val, ctx: inner_written.append(val),
            )

        class Outer(Catalog):
            inner: Inner = catalog_field(
                reader=lambda ctx: Inner.load(ctx),
                writer=lambda val, ctx: outer_written.append("outer"),
            )

        Outer.load(None).save(mode="all")
        assert outer_written == ["outer"]
        assert inner_written == []  # outer writer took precedence; inner not recursed


class TestAllowSave:
    def test_save_raises_on_saving_disabled(self):
        class Data(Catalog):
            x: int = catalog_field(reader=lambda ctx: 1, writer=lambda val, ctx: None)

        with pytest.raises(TypeError, match="allow_save=False"):
            Data.load(None, allow_save=False).save()

    def test_save_mode_loaded_raises_on_saving_disabled(self):
        class Data(Catalog):
            x: int = catalog_field(reader=lambda ctx: 1, writer=lambda val, ctx: None)

        with pytest.raises(TypeError, match="allow_save=False"):
            Data.load(None, allow_save=False).save(mode="loaded")

    def test_save_mode_accessed_raises_on_saving_disabled(self):
        class Data(Catalog):
            x: int = catalog_field(reader=lambda ctx: 1, writer=lambda val, ctx: None)

        data = Data.load(None, allow_save=False)
        _ = data.x
        with pytest.raises(TypeError, match="allow_save=False"):
            data.save(mode="accessed")

    def test_saving_disabled_does_not_prevent_reading(self):
        class Data(Catalog):
            x: int = catalog_field(reader=lambda ctx: 42)

        assert Data.load(None, allow_save=False).x == 42

    def test_saving_allowed_by_default(self):
        written: list = []

        class Data(Catalog):
            x: int = catalog_field(
                reader=lambda ctx: 1, writer=lambda val, ctx: written.append(val)
            )

        Data.load(None).save(mode="all")
        assert written == [1]


# endregion

# region save_to


class TestSaveTo:
    def test_save_to_writes_to_alternate_context(self, tmp_path):
        src = tmp_path / "src"
        dst = tmp_path / "dst"
        src.mkdir()
        dst.mkdir()
        (src / "data.txt").write_text("hello")

        class Data(Catalog):
            content: str = file_field(
                "{base}/data.txt",
                reader=lambda p: Path(p).read_text(),
                writer=lambda val, p: Path(p).write_text(val),  # ty: ignore[invalid-argument-type]  # pyright: ignore[reportArgumentType]
            )

        data = Data.load({"base": str(src)})
        data.save_to({"base": str(dst)}, mode="all")
        assert (dst / "data.txt").read_text() == "hello"
        assert (src / "data.txt").read_text() == "hello"  # src untouched

    def test_save_to_does_not_write_to_load_context(self, tmp_path):
        src = tmp_path / "src"
        dst = tmp_path / "dst"
        src.mkdir()
        dst.mkdir()
        (src / "data.txt").write_text("original")
        written_paths: list = []

        class Data(Catalog):
            content: str = file_field(
                "{base}/data.txt",
                reader=lambda p: Path(p).read_text(),
                writer=lambda val, p: written_paths.append(p),
            )

        Data.load({"base": str(src)}).save_to({"base": str(dst)}, mode="all")
        assert len(written_paths) == 1
        assert Path(written_paths[0]) == dst / "data.txt"

    def test_save_to_bypasses_saving_disabled(self, tmp_path):
        src = tmp_path / "src"
        dst = tmp_path / "dst"
        src.mkdir()
        dst.mkdir()
        (src / "data.txt").write_text("hello")
        written: list = []

        class Data(Catalog):
            content: str = file_field(
                "{base}/data.txt",
                reader=lambda p: Path(p).read_text(),
                writer=lambda val, p: written.append(val),
            )

        data = Data.load({"base": str(src)}, allow_save=False)
        data.save_to({"base": str(dst)}, mode="all")  # must not raise
        assert written == ["hello"]

    def test_save_to_skips_static_path_fields(self, tmp_path):
        static_file = tmp_path / "static.txt"
        static_file.write_text("source")
        written: list = []

        class Data(Catalog):
            content: str = file_field(
                str(static_file),
                reader=lambda p: Path(p).read_text(),
                writer=lambda val, p: written.append(p),
            )

        data = Data.load(None)
        _ = data.content
        data.save_to({"base": str(tmp_path)})
        assert written == []  # static path — skipped, source not clobbered

    def test_save_to_mode_loaded_skips_unloaded_fields(self, tmp_path):
        src = tmp_path / "src"
        dst = tmp_path / "dst"
        src.mkdir()
        dst.mkdir()
        (src / "data.txt").write_text("hello")
        written: list = []

        class Data(Catalog):
            content: str = file_field(
                "{base}/data.txt",
                reader=lambda p: Path(p).read_text(),
                writer=lambda val, p: written.append(val),
            )

        Data.load({"base": str(src)}).save_to({"base": str(dst)}, mode="loaded")
        assert written == []  # field was never accessed

    def test_save_to_mode_accessed(self, tmp_path):
        src = tmp_path / "src"
        dst = tmp_path / "dst"
        src.mkdir()
        dst.mkdir()
        (src / "a.txt").write_text("A")
        (src / "b.txt").write_text("B")
        written: list = []

        class Data(Catalog):
            a: str = file_field(
                "{base}/a.txt",
                reader=lambda p: Path(p).read_text(),
                writer=lambda val, p: written.append(("a", val)),
            )
            b: str = file_field(
                "{base}/b.txt",
                reader=lambda p: Path(p).read_text(),
                writer=lambda val, p: written.append(("b", val)),
            )

        data = Data.load({"base": str(src)})
        _ = data.a  # only access a
        data.save_to({"base": str(dst)}, mode="accessed")
        assert written == [("a", "A")]

    def test_save_to_warns_on_static_path_field_when_saving_disabled(self, tmp_path):
        static_file = tmp_path / "static.txt"
        static_file.write_text("source")

        class Data(Catalog):
            content: str = file_field(
                str(static_file),
                reader=lambda p: Path(p).read_text(),
                writer=lambda val, p: None,
            )

        with pytest.warns(UserWarning, match="static path"):
            Data.load(None, allow_save=False)

    def test_save_to_no_warn_when_mode_read(self, tmp_path):
        static_file = tmp_path / "static.txt"
        static_file.write_text("source")

        class Data(Catalog):
            content: str = file_field(
                str(static_file),
                reader=lambda p: Path(p).read_text(),
                mode="read",
            )

        import warnings as _warnings

        with _warnings.catch_warnings():
            _warnings.simplefilter("error", UserWarning)
            Data.load(None, allow_save=False)  # must not warn — no writer

    def test_save_to_no_warn_when_not_saving_disabled(self, tmp_path):
        static_file = tmp_path / "static.txt"
        static_file.write_text("source")

        class Data(Catalog):
            content: str = file_field(
                str(static_file),
                reader=lambda p: Path(p).read_text(),
                writer=lambda val, p: None,
            )

        import warnings as _warnings

        with _warnings.catch_warnings():
            _warnings.simplefilter("error", UserWarning)
            Data.load(None)  # saving allowed — no warning


# endregion

# region Nested Catalogs


class TestNestedCatalog:
    def test_general_nesting_works(self):
        class Inner(Catalog):
            x: int = catalog_field(reader=lambda ctx: 42)

        class Outer(Catalog):
            inner: Inner = catalog_field(reader=lambda ctx: Inner.load(ctx))  # type: ignore[assignment]

        assert Outer.load(None).inner.x == 42

    def test_subcatalog_field_inherits_full_context(self, tmp_path):
        (tmp_path / "sub").mkdir()
        (tmp_path / "sub" / "data.txt").write_text("hello")

        class Inner(Catalog):
            content: str = file_field("{base}/sub/data.txt", reader=lambda p: Path(p).read_text())

        class Outer(Catalog):
            sub: Inner = subcatalog_field()

        assert Outer.load({"base": str(tmp_path)}).sub.content == "hello"

    def test_subcatalog_field_dict_context_keys_available(self, tmp_path):
        (tmp_path / "v.txt").write_text("hello")

        class Inner(Catalog):
            v: str = file_field("{base}/v.txt", reader=lambda p: Path(p).read_text())

        class Outer(Catalog):
            sub: Inner = subcatalog_field()

        assert Outer.load({"base": str(tmp_path)}).sub.v == "hello"

    def test_subcatalog_field_propagates_params_to_parent(self):
        class Inner(Catalog):
            v: str = file_field("{base}/v.txt", reader=lambda p: Path(p).read_text())

        class Outer(Catalog):
            sub: Inner = subcatalog_field()

        assert "base" in Outer.__catalog_params__

    def test_subcatalog_field_missing_child_key_raises_at_load(self):
        class Inner(Catalog):
            v: str = file_field("{base}/v.txt", reader=lambda p: Path(p).read_text())

        class Outer(Catalog):
            sub: Inner = subcatalog_field()

        with pytest.raises(ValueError, match="missing required context keys.*base"):
            Outer.load({})

    def test_validate_catalog_recurses(self):
        inner_calls: list = []

        class Inner(Catalog):
            x: int = catalog_field(reader=_tracking_reader(1, inner_calls))

        class Outer(Catalog):
            inner: Inner = catalog_field(reader=lambda ctx: Inner.load(ctx))  # type: ignore[assignment]

        Outer.load(None).validate()
        assert len(inner_calls) == 1

    def test_validate_catalog_does_not_reload_cached_inner_fields(self):
        inner_calls: list = []

        class Inner(Catalog):
            x: int = catalog_field(reader=_tracking_reader(1, inner_calls))

        class Outer(Catalog):
            inner: Inner = catalog_field(reader=lambda ctx: Inner.load(ctx))  # type: ignore[assignment]

        data = Outer.load(None)
        _ = data.inner.x  # pre-load
        data.validate()  # must not re-read x
        assert len(inner_calls) == 1

    def test_subcatalog_field_wrong_annotation_raises(self):
        with pytest.raises(TypeError, match="Catalog subclass"):

            class Bad(Catalog):
                x: int = subcatalog_field()  # int is not a Catalog subclass

    def test_subcatalog_no_key_passes_parent_context(self, tmp_path):
        (tmp_path / "v.txt").write_text("hello")

        class Inner(Catalog):
            v: str = file_field("{base}/v.txt", reader=lambda p: Path(p).read_text())

        class Outer(Catalog):
            inner: Inner = subcatalog_field()

        assert Outer.load({"base": str(tmp_path)}).inner.v == "hello"

    def test_subcatalog_field_saving_disabled_prevents_save(self):
        class Inner(Catalog):
            x: int = catalog_field(reader=lambda ctx: 1, writer=lambda val, ctx: None)

        class Outer(Catalog):
            inputs: Inner = subcatalog_field(allow_save=False)

        outer = Outer.load(None)
        with pytest.raises(TypeError, match="allow_save=False"):
            outer.inputs.save()

    def test_subcatalog_field_saving_disabled_does_not_prevent_parent_save(self):
        written: list = []

        class Inner(Catalog):
            x: int = catalog_field(
                reader=lambda ctx: 1, writer=lambda val, ctx: written.append(val)
            )

        class Outer(Catalog):
            inputs: Inner = subcatalog_field(allow_save=False)
            y: int = catalog_field(
                reader=lambda ctx: 2, writer=lambda val, ctx: written.append(val)
            )

        outer = Outer.load(None)
        _ = outer.y  # load only y, not inputs
        outer.save(mode="loaded")  # saves y; inputs not loaded so not touched
        assert written == [2]


# endregion

# region Partition & Merge


class TestPartitionField:
    def test_lazy_map_returns_partition_map(self, tmp_path):
        (tmp_path / "a.txt").write_text("A")
        (tmp_path / "b.txt").write_text("B")

        class Data(Catalog):
            parts: PartitionMap = partition_field(
                "{base}/*.txt", reader=lambda p: Path(p).read_text()
            )

        pm = Data.load({"base": str(tmp_path)}).parts
        assert isinstance(pm, PartitionMap)
        assert set(pm) == {(tmp_path / "a.txt").as_posix(), (tmp_path / "b.txt").as_posix()}

    def test_lazy_map_loads_on_key_access(self, tmp_path):
        calls: list = []
        (tmp_path / "x.txt").write_text("X")

        def reader(p):
            calls.append(Path(p).stem)
            return Path(p).read_text()

        class Data(Catalog):
            parts: PartitionMap = partition_field("{base}/*.txt", reader=reader)

        data = Data.load({"base": str(tmp_path)})
        _ = data.parts  # resolves glob but does not read files
        assert calls == []
        assert data.parts[str(tmp_path / "x.txt")] == "X"
        assert calls == ["x"]

    def test_lazy_map_caches_entries(self, tmp_path):
        calls: list = []
        (tmp_path / "x.txt").write_text("X")

        def reader(p):
            calls.append(Path(p).stem)
            return Path(p).read_text()

        class Data(Catalog):
            parts: PartitionMap = partition_field("{base}/*.txt", reader=reader)

        pm = Data.load({"base": str(tmp_path)}).parts
        key = str(tmp_path / "x.txt")
        _ = pm[key]
        _ = pm[key]
        assert len(calls) == 1

    def test_lazy_map_key_error_on_missing(self, tmp_path):
        (tmp_path / "a.txt").write_text("A")

        class Data(Catalog):
            parts: PartitionMap = partition_field(
                "{base}/*.txt", reader=lambda p: Path(p).read_text()
            )

        with pytest.raises(KeyError):
            _ = Data.load({"base": str(tmp_path)}).parts["missing"]

    def test_lazy_map_write_roundtrip(self, tmp_path):
        (tmp_path / "a.txt").write_text("original")

        class Data(Catalog):
            parts: PartitionMap = partition_field(
                "{base}/*.txt",
                reader=lambda p: Path(p).read_text(),
                writer=lambda val, p: Path(p).write_text(val),  # ty: ignore[invalid-argument-type]  # pyright: ignore[reportArgumentType]
            )

        data = Data.load({"base": str(tmp_path)})
        key = str(tmp_path / "a.txt")
        _ = data.parts[key]  # load into cache
        data.parts._cache[(tmp_path / "a.txt").as_posix()] = "updated"
        data.save()
        assert (tmp_path / "a.txt").read_text() == "updated"

    def test_mode_read_suppresses_format_writer(self, tmp_path):
        (tmp_path / "a.txt").write_text("A")
        written: list = []
        txt_format: FileFormat[str, str] = FileFormat(
            name="text",
            reader=lambda p: Path(p).read_text(),
            writer=lambda val, p: written.append(val),
        )

        class Data(Catalog):
            parts: PartitionMap = partition_field("{base}/*.txt", format=txt_format, mode="read")

        data = Data.load({"base": str(tmp_path)})
        _ = data.parts[str(tmp_path / "a.txt")]  # load into cache
        data.save()  # mode="read" — writer suppressed; must not raise or write
        assert written == []

    def test_partition_map_len_and_repr(self, tmp_path):
        (tmp_path / "a.txt").write_text("A")
        (tmp_path / "b.txt").write_text("B")

        class Data(Catalog):
            parts: PartitionMap = partition_field(
                "{base}/*.txt", reader=lambda p: Path(p).read_text()
            )

        pm = Data.load({"base": str(tmp_path)}).parts
        assert len(pm) == 2
        assert "PartitionMap" in repr(pm)
        assert "loaded=[]" in repr(pm)
        key_a = str(tmp_path / "a.txt")
        _ = pm[key_a]
        assert (tmp_path / "a.txt").as_posix() in repr(pm)

    def test_partition_map_key_suffix_lookup(self, tmp_path):
        (tmp_path / "chicago.csv").write_text("data")

        class Data(Catalog):
            parts: PartitionMap = partition_field(
                "{base}/*.csv", reader=lambda p: Path(p).read_text()
            )

        pm = Data.load({"base": str(tmp_path)}).parts
        # All of these should resolve to the same entry
        assert pm["chicago.csv"] == "data"
        assert pm[str(tmp_path / "chicago.csv")] == "data"

    def test_partition_map_key_suffix_ambiguous_raises(self, tmp_path):
        (tmp_path / "sub1").mkdir()
        (tmp_path / "sub2").mkdir()
        (tmp_path / "sub1" / "a.txt").write_text("1")
        (tmp_path / "sub2" / "a.txt").write_text("2")
        pm = PartitionMap(
            paths={
                str(tmp_path / "sub1" / "a.txt"): str(tmp_path / "sub1" / "a.txt"),
                str(tmp_path / "sub2" / "a.txt"): str(tmp_path / "sub2" / "a.txt"),
            },
            reader=lambda p: Path(p).read_text(),
        )
        with pytest.raises(KeyError, match="ambiguous"):
            _ = pm["a.txt"]

    @pytest.mark.parametrize(
        "key",
        [
            r"C:\data\cities\chicago.csv",
            r"cities\chicago.csv",
            r".\cities\chicago.csv",
            "./cities/chicago.csv",
            "C:/data/cities/chicago.csv",
        ],
    )
    def test_partition_map_windows_lookup_shares_cached_value(self, key):
        path = "C:/data/cities/chicago.csv"
        calls: list[str] = []

        def reader(p):
            calls.append(p)
            return "data"

        pm = PartitionMap(paths={path: path}, reader=reader)
        assert key in pm
        assert pm[key] == "data"
        assert pm[path] == "data"
        assert calls == [path]
        assert dict(pm.loaded_items()) == {path: "data"}

    def test_partition_map_windows_suffix_ambiguity(self):
        paths = ["C:/data/one/cities/a.csv", "C:/data/two/cities/a.csv"]
        pm = PartitionMap(paths={p: p for p in paths}, reader=lambda p: p)

        assert r"cities\a.csv" not in pm
        with pytest.raises(KeyError, match="ambiguous"):
            _ = pm[r"cities\a.csv"]
        assert r"cities\missing.csv" not in pm
        with pytest.raises(KeyError):
            _ = pm[r"cities\missing.csv"]

    def test_partition_map_contains_suffix(self, tmp_path):
        (tmp_path / "foo.txt").write_text("x")

        class Data(Catalog):
            parts: PartitionMap = partition_field(
                "{base}/*.txt", reader=lambda p: Path(p).read_text()
            )

        pm = Data.load({"base": str(tmp_path)}).parts
        assert "foo.txt" in pm
        assert "missing.txt" not in pm

    def test_partition_map_loaded_items(self, tmp_path):
        (tmp_path / "x.txt").write_text("X")
        (tmp_path / "y.txt").write_text("Y")

        class Data(Catalog):
            parts: PartitionMap = partition_field(
                "{base}/*.txt", reader=lambda p: Path(p).read_text()
            )

        pm = Data.load({"base": str(tmp_path)}).parts
        key_x = str(tmp_path / "x.txt")
        _ = pm[key_x]
        items = dict(pm.loaded_items())
        assert items == {(tmp_path / "x.txt").as_posix(): "X"}

    def test_partition_field_typed_annotation(self, tmp_path):
        (tmp_path / "a.txt").write_text("hello")

        class Data(Catalog):
            parts: PartitionMap[str] = partition_field(
                "{base}/*.txt", reader=lambda p: Path(p).read_text()
            )

        pm = Data.load({"base": str(tmp_path)}).parts
        assert pm[str(tmp_path / "a.txt")] == "hello"

    def test_partition_map_typed_schema_rejects_wrong_type(self):
        """PartitionMap[str] typed schema raises when a non-PartitionMap value is validated."""
        from pydantic import TypeAdapter

        adapter = TypeAdapter(PartitionMap[str])

        with pytest.raises(ValidationError, match="PartitionMap"):
            adapter.validate_python("not a PartitionMap")  # type: ignore[arg-type]

    def test_partition_field_log_false(self, tmp_path, caplog):
        (tmp_path / "a.txt").write_text("A")

        class Data(Catalog):
            parts: PartitionMap = partition_field(
                "{base}/*.txt", reader=lambda p: Path(p).read_text(), log=False
            )

        with caplog.at_level(logging.DEBUG):
            _ = Data.load({"base": str(tmp_path)}).parts

        assert not any("partition map" in r.message for r in caplog.records)

    def test_partition_field_format_and_reader_conflict_raises(self):
        fmt: FileFormat[str, str] = FileFormat(
            name="text",
            reader=lambda p: Path(p).read_text(),
        )
        with pytest.raises(TypeError, match="format"):
            partition_field("{base}/*.txt", format=fmt, reader=lambda p: Path(p).read_text())

    def test_partition_field_no_reader_or_format_raises(self):
        with pytest.raises(TypeError, match="reader"):
            partition_field("{base}/*.txt", writer=lambda val, p: None)  # type: ignore[arg-type]


class TestMergeField:
    def test_merge_returns_combined_value(self, tmp_path):
        (tmp_path / "a.txt").write_text("A")
        (tmp_path / "b.txt").write_text("B")

        class Data(Catalog):
            content: str = merge_field(
                "{base}/*.txt",
                merge=lambda parts: "".join(sorted(parts)),
                reader=lambda p: Path(p).read_text(),
            )

        assert Data.load({"base": str(tmp_path)}).content == "AB"

    def test_merge_format_reader(self, tmp_path):
        (tmp_path / "a.txt").write_text("A")
        (tmp_path / "b.txt").write_text("B")
        txt_format: FileFormat[str, str] = FileFormat(
            name="text",
            reader=lambda p: Path(p).read_text(),
        )

        class Data(Catalog):
            content: str = merge_field(
                "{base}/*.txt",
                merge=lambda parts: "".join(sorted(parts)),
                format=txt_format,
            )

        assert Data.load({"base": str(tmp_path)}).content == "AB"

    def test_merge_format_and_reader_raises(self):
        with pytest.raises(TypeError, match="format"):
            merge_field(
                "{base}/*.txt",
                merge=lambda parts: parts,
                reader=lambda p: Path(p).read_text(),
                format=FileFormat(name="text", reader=lambda p: Path(p).read_text()),
            )

    def test_merge_reader_required(self):
        with pytest.raises(TypeError, match="reader"):
            merge_field("{base}/*.txt", merge=lambda parts: parts)

    def test_merge_key_string(self, tmp_path):
        (tmp_path / "x.txt").write_text("X")

        class Data(Catalog):
            content: str = merge_field(
                "{base}/*.txt",
                merge=lambda parts: "".join(parts),
                reader=lambda p: Path(p).read_text(),
            )

        assert Data.load({"base": str(tmp_path)}).content == "X"

    def test_merge_field_log_false(self, tmp_path, caplog):
        (tmp_path / "a.txt").write_text("A")
        (tmp_path / "b.txt").write_text("B")

        class Data(Catalog):
            content: str = merge_field(
                "{base}/*.txt",
                merge=lambda parts: "".join(sorted(parts)),
                reader=lambda p: Path(p).read_text(),
                log=False,
            )

        with caplog.at_level(logging.DEBUG):
            data = Data.load({"base": str(tmp_path)})
            assert data.content == "AB"
        assert not caplog.records


# endregion

# region Validation


class TestCrossFieldValidation:
    def test_dependency_loaded_when_primary_accessed(self):
        dep_calls: list = []

        class Data(Catalog):
            primary: int = catalog_field(reader=_reader(1))
            dep: int = catalog_field(reader=_tracking_reader(2, dep_calls))

            @catalog_validator("primary", requires=["dep"])
            def check(self, primary, dep):
                pass

        data = Data.load()
        assert dep_calls == []
        _ = data.primary
        assert len(dep_calls) == 1

    def test_dependency_cached_after_primary_access(self):
        dep_calls: list = []

        class Data(Catalog):
            primary: int = catalog_field(reader=_reader(1))
            dep: int = catalog_field(reader=_tracking_reader(2, dep_calls))

            @catalog_validator("primary", requires=["dep"])
            def check(self, primary, dep):
                pass

        data = Data.load(None)
        _ = data.primary
        _ = data.dep  # already cached — reader must not be called again
        assert len(dep_calls) == 1

    def test_dependency_already_cached_not_reread(self):
        dep_calls: list = []

        class Data(Catalog):
            primary: int = catalog_field(reader=_reader(1))
            dep: int = catalog_field(reader=_tracking_reader(2, dep_calls))

            @catalog_validator("primary", requires=["dep"])
            def check(self, primary, dep):
                pass

        data = Data.load(None)
        _ = data.dep  # pre-load dep
        _ = data.primary  # dep already cached; reader must not be called again
        assert len(dep_calls) == 1

    def test_validator_receives_correct_values(self):
        received: dict = {}

        class Data(Catalog):
            a: int = catalog_field(reader=_reader(10))
            b: int = catalog_field(reader=_reader(20))

            @catalog_validator("a", requires=["b"])
            def check(self, a, b):
                received["a"] = a
                received["b"] = b

        _ = Data.load(None).a
        assert received == {"a": 10, "b": 20}

    def test_validator_failure_propagates(self):
        class Data(Catalog):
            items: list = catalog_field(reader=_reader(["x"]))
            allowed: list = catalog_field(reader=_reader(["a", "b"]))

            @catalog_validator("items", requires=["allowed"])
            def check_items(self, items, allowed):
                bad = set(items) - set(allowed)
                if bad:
                    raise ValueError(f"Unknown items: {bad}")

        with pytest.raises(ValueError, match="Unknown items"):
            _ = Data.load(None).items

    def test_failed_validator_does_not_cache_field(self):
        call_count = 0

        class Data(Catalog):
            items: list = catalog_field(reader=_reader(["x"]))
            allowed: list = catalog_field(reader=_reader(["a"]))

            @catalog_validator("items", requires=["allowed"])
            def check_items(self, items, allowed):
                nonlocal call_count
                call_count += 1
                raise ValueError("always fails")

        data = Data.load(None)
        with pytest.raises(ValueError):
            _ = data.items
        with pytest.raises(ValueError):
            _ = data.items  # must retry — field was not cached on first failure
        assert call_count == 2

    def test_validator_not_rerun_on_second_access(self):
        call_count = 0

        class Data(Catalog):
            x: int = catalog_field(reader=_reader(1))
            y: int = catalog_field(reader=_reader(2))

            @catalog_validator("x", requires=["y"])
            def check(self, x, y):
                nonlocal call_count
                call_count += 1

        data = Data.load(None)
        _ = data.x
        _ = data.x
        assert call_count == 1

    def test_multiple_validators_same_field_all_run(self):
        results: list = []

        class Data(Catalog):
            x: int = catalog_field(reader=_reader(5))
            y: int = catalog_field(reader=_reader(10))

            @catalog_validator("x", requires=["y"])
            def check_one(self, x, y):
                results.append("check_one")

            @catalog_validator("x", requires=["y"])
            def check_two(self, x, y):
                results.append("check_two")

        _ = Data.load(None).x
        assert results == ["check_one", "check_two"]


# ---------------------------------------------------------------------------
# TestCycleDetection
# ---------------------------------------------------------------------------


class TestCycleDetection:
    def test_direct_cycle_raises(self):
        class Data(Catalog):
            a: int = catalog_field(reader=_reader(1))
            b: int = catalog_field(reader=_reader(2))

            @catalog_validator("a", requires=["b"])
            def check_a(self, a, b):
                pass

            @catalog_validator("b", requires=["a"])
            def check_b(self, b, a):
                pass

        with pytest.raises(RuntimeError, match="Circular dependency"):
            _ = Data.load(None).a

    def test_no_false_positive_on_shared_dependency(self):
        class Data(Catalog):
            shared: int = catalog_field(reader=_reader(0))
            a: int = catalog_field(reader=_reader(1))
            b: int = catalog_field(reader=_reader(2))

            @catalog_validator("a", requires=["shared"])
            def check_a(self, a, shared):
                pass

            @catalog_validator("b", requires=["shared"])
            def check_b(self, b, shared):
                pass

        data = Data.load(None)
        _ = data.a
        _ = data.b  # shared already cached; no cycle


class TestValidateCatalog:
    def test_loads_all_fields(self):
        calls: list = []

        class Data(Catalog):
            a: int = catalog_field(reader=_tracking_reader(1, calls))
            b: int = catalog_field(reader=_tracking_reader(2, calls))
            c: int = catalog_field(reader=_tracking_reader(3, calls))

        Data.load(None).validate()
        assert len(calls) == 3

    def test_does_not_reload_cached_fields(self):
        calls: list = []

        class Data(Catalog):
            x: int = catalog_field(reader=_tracking_reader(1, calls))

        data = Data.load(None)
        data.validate()
        data.validate()
        assert len(calls) == 1


class TestCatalogRepr:
    def test_repr_empty_when_nothing_loaded(self):
        class Data(Catalog):
            x: int = catalog_field(reader=_reader(1))

        assert repr(Data.load(None)) == "Data(loaded=[])"

    def test_repr_shows_loaded_fields(self):
        class Data(Catalog):
            x: int = catalog_field(reader=_reader(1))
            y: int = catalog_field(reader=_reader(2))

        data = Data.load(None)
        _ = data.x
        assert repr(data) == "Data(loaded=['x'])"


class TestValidatorDefinitionErrors:
    def test_validator_targeting_nonexistent_field_raises(self):
        with pytest.raises(TypeError, match="not a catalog field"):

            class Bad(Catalog):
                x: int = catalog_field(reader=_reader(1))

                @catalog_validator("nonexistent", requires=[])
                def check(self, nonexistent):
                    pass

    def test_validator_requiring_nonexistent_field_raises(self):
        with pytest.raises(TypeError, match="not a catalog field"):

            class Bad(Catalog):
                x: int = catalog_field(reader=_reader(1))

                @catalog_validator("x", requires=["ghost"])
                def check(self, x, ghost):
                    pass


class TestInheritance:
    def test_child_accesses_parent_fields(self):
        class Base(Catalog):
            x: int = catalog_field(reader=_reader(1))

        class Child(Base):
            y: int = catalog_field(reader=_reader(2))

        data = Child.load(None)
        assert data.x == 1
        assert data.y == 2

    def test_child_catalog_fields_includes_inherited(self):
        class Base(Catalog):
            x: int = catalog_field(reader=_reader(1))

        class Child(Base):
            y: int = catalog_field(reader=_reader(2))

        assert Child.__catalog_fields__ == ("x", "y")

    def test_child_can_add_validator_for_parent_field(self):
        results: list = []

        class Base(Catalog):
            x: int = catalog_field(reader=_reader(10))
            y: int = catalog_field(reader=_reader(20))

        class Child(Base):
            @catalog_validator("x", requires=["y"])
            def check(self, x, y):
                results.append((x, y))

        _ = Child.load(None).x
        assert results == [(10, 20)]

    def test_validate_catalog_covers_inherited_fields(self):
        calls: list = []

        class Base(Catalog):
            a: int = catalog_field(reader=_tracking_reader(1, calls))

        class Child(Base):
            b: int = catalog_field(reader=_tracking_reader(2, calls))

        Child.load(None).validate()
        assert len(calls) == 2

    def test_parent_instance_unaffected_by_child_validator(self):
        results: list = []

        class Base(Catalog):
            x: int = catalog_field(reader=_reader(10))
            y: int = catalog_field(reader=_reader(20))

        class Child(Base):
            @catalog_validator("x", requires=["y"])
            def check(self, x, y):
                results.append((x, y))

        _ = Base.load(None).x  # Base instance — no Child validators
        assert results == []

    def test_child_override_replaces_parent_field_once(self):
        writes: list[tuple[str, int]] = []

        class Base(Catalog):
            x: int = catalog_field(
                reader=_reader(1),
                writer=lambda value, ctx: writes.append(("base", value)),
            )

        class Child(Base):
            x: int = catalog_field(
                reader=_reader(2),
                writer=lambda value, ctx: writes.append(("child", value)),
            )

        child = Child.load(None)
        child.save(mode="all")

        assert Child.__catalog_fields__ == ("x",)
        assert writes == [("child", 2)]

    def test_validator_inherited_from_parent(self):
        results: list = []

        class Base(Catalog):
            x: int = catalog_field(reader=_reader(10))
            y: int = catalog_field(reader=_reader(20))

            @catalog_validator("x", requires=["y"])
            def check(self, x, y):
                results.append((x, y))

        class Child(Base):  # triggers MRO validator collection (lines 64-67 in _base.py)
            pass

        _ = Child.load(None).x
        assert results == [(10, 20)]

    def test_deep_inheritance_field_dedup(self):
        class GrandParent(Catalog):
            x: int = catalog_field(reader=_reader(1))

        class Parent(GrandParent):
            y: int = catalog_field(reader=_reader(2))

        class Child(Parent):
            z: int = catalog_field(reader=_reader(3))

        data = Child.load(None)
        assert (data.x, data.y, data.z) == (1, 2, 3)
        assert Child.__catalog_fields__ == ("x", "y", "z")

    def test_diamond_inheritance_deduplicates_validators(self):
        results: list = []

        class Base(Catalog):
            x: int = catalog_field(reader=_reader(10))
            y: int = catalog_field(reader=_reader(20))

            @catalog_validator("x", requires=["y"])
            def check(self, x, y):
                results.append((x, y))

        class Mid(Base):
            pass  # inherits check — Mid.__catalog_validators__ = {'x': [check]}

        # MRO: [Multi, Mid, Base, Catalog] — check appears in both Mid's and Base's validators
        class Multi(Mid, Base):
            pass  # dedup: check already collected from Mid; must not be added again from Base

        _ = Multi.load(None).x
        assert results == [(10, 20)]  # validator runs ONCE, not twice

    def test_mixin_with_no_fields_hits_empty_inner_loop(self):
        class Mixin(Catalog):  # no fields — __catalog_fields__ == ()
            pass

        class Base(Catalog):
            x: int = catalog_field(reader=_reader(1))

        class Combined(Mixin, Base):  # Mixin has empty __catalog_fields__ → 92->98 branch
            pass

        assert Combined.load(None).x == 1
        assert Combined.__catalog_fields__ == ("x",)


class TestAnnotationResolution:
    def test_type_checking_only_imports_raise_clear_error(self, tmp_path):
        module_path = tmp_path / "sample_catalog_module.py"
        module_path.write_text(
            "\n".join(
                [
                    "from __future__ import annotations",
                    "from typing import TYPE_CHECKING",
                    "",
                    "from daglite.catalog import Catalog",
                    "from daglite.catalog.fields.fs import file_field",
                    "from daglite.catalog.formats.pandas import pandas_csv",
                    "",
                    "if TYPE_CHECKING:",
                    "    import pandas as pd",
                    "",
                    "class SampleCatalog(Catalog):",
                    "    data: pd.DataFrame = file_field('data.csv', format=pandas_csv)",
                ]
            ),
            encoding="utf-8",
        )

        spec = importlib.util.spec_from_file_location("sample_catalog_module", module_path)
        assert spec is not None
        assert spec.loader is not None

        module = importlib.util.module_from_spec(spec)
        sys.modules[module.__name__] = module
        try:
            with pytest.raises(TypeError, match="must resolve at runtime"):
                spec.loader.exec_module(module)
        finally:
            sys.modules.pop(module.__name__, None)


# endregion
