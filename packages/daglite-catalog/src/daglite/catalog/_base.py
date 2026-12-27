"""Core Catalog machinery: lazy descriptor, base class, and factory function."""

from __future__ import annotations

import logging
import types
import typing
import warnings
from collections.abc import Callable
from collections.abc import Collection
from collections.abc import Mapping
from dataclasses import dataclass
from inspect import getattr_static
from typing import Any, ClassVar, Literal

from typing_extensions import Self, override

from daglite.catalog._context import CatalogContext
from daglite.catalog._field import BaseFieldSentinel
from daglite.catalog._field import CatalogFieldInfo
from daglite.catalog._validation import make_type_adapter
from daglite.catalog._validation import validate_cached
from daglite.catalog._validator import VALIDATOR_META_ATTR
from daglite.catalog._validator import CatalogValidatorInfo

if typing.TYPE_CHECKING:
    from pydantic import TypeAdapter

logger = logging.getLogger(__name__)


class CatalogSaveError(RuntimeError):
    """
    A writer failed after zero or more fields were saved.

    Attributes:
        completed_fields: Successfully written field names, including nested catalog prefixes.
        failed_field: Field whose writer failed; its output may be partially written.
            The original exception is available as ``__cause__``.
    """

    def __init__(self, completed_fields: tuple[str, ...], failed_field: str) -> None:
        self.completed_fields = completed_fields
        self.failed_field = failed_field
        super().__init__(f"Failed saving {failed_field!r}; completed fields: {completed_fields!r}")


class Catalog:
    """
    Base class for lazily-loaded, pydantic-validated data catalogs.

    Subclass `Catalog` to define a catalog. Fields are declared with `catalog_field()`,
    `file_field()`, `folder_field()`, `subcatalog_field()`, `partition_field()`, or `merge_field()`
    and are loaded on first access, then cached.

    Use `MyCatalog.load(context)` to create instances, where the context must be a `dict` or
    `Mapping` containing all keys referenced in field templates.  `dict` contexts are normalized
    to an immutable `MappingProxyType` for stability.

    Examples:
    >>> from daglite.catalog import Catalog, catalog_field
    >>> class MyData(Catalog):
    ...     value: int = catalog_field(reader=lambda ctx: ctx["my-value"] * 2)
    >>> MyData.load({"my-value": 21}).value
    42
    """

    # Class variables populated by __init_subclass__
    __catalog_fields__: ClassVar[tuple[str, ...]] = ()
    __catalog_validators__: ClassVar[dict[str, list[CatalogValidatorInfo]]] = {}
    __catalog_params__: ClassVar[frozenset[str]] = frozenset()

    # Instance variables populated at runtime for use by field descriptors and validators.
    __catalog_state__: CatalogContext
    __catalog_cache__: dict[str, Any]
    __catalog_loading__: set[str]
    __catalog_accessed__: set[str]
    __catalog_allow_save__: bool

    @property
    def __catalog_context__(self) -> Mapping[str, Any]:
        return self.__catalog_state__.parameters

    def __init_subclass__(cls, **kwargs: Any) -> None:
        super().__init_subclass__(**kwargs)

        hints = _get_catalog_type_hints(cls)

        # Build validator map: collect from all base classes then add own.
        validator_map: dict[str, list[CatalogValidatorInfo]] = {}
        for base in cls.__mro__[1:]:
            for fname, validators in getattr(base, "__catalog_validators__", {}).items():
                existing = validator_map.setdefault(fname, [])
                for v in validators:
                    if v not in existing:
                        existing.append(v)
        for attr_val in vars(cls).values():
            for v_info in getattr(attr_val, VALIDATOR_META_ATTR, []):
                lst = validator_map.setdefault(v_info.field, [])
                if v_info not in lst:
                    lst.append(v_info)
        cls.__catalog_validators__ = validator_map

        # Store each declaration's context requirements on its resolved descriptor.
        new_names: list[str] = []
        for attr_name, attr_val in list(vars(cls).items()):
            if not isinstance(attr_val, BaseFieldSentinel):
                continue
            annotation = hints.get(attr_name)
            if annotation is None:
                name = f"{cls.__qualname__}.{attr_name}"
                raise TypeError(f"{name}: catalog fields must have a type annotation.")

            params = attr_val.get_format_params(annotation)
            info = attr_val.resolve(attr_name, annotation)
            adapter = make_type_adapter(annotation)
            setattr(cls, attr_name, _LazyDescriptor(attr_name, info, adapter, params))
            new_names.append(attr_name)

        # Accumulate catalog field names across the MRO (inherited first, then own).
        inherited: list[str] = []
        for base in cls.__mro__[1:]:
            if base is Catalog:
                break
            for fname in getattr(base, "__catalog_fields__", ()):
                if fname not in inherited and fname not in new_names:
                    inherited.append(fname)
        effective = {
            name: descriptor
            for name in (*inherited, *new_names)
            if isinstance(descriptor := getattr_static(cls, name), _LazyDescriptor)
        }
        cls.__catalog_fields__ = tuple(effective)
        cls.__catalog_params__ = frozenset(
            param for descriptor in effective.values() for param in descriptor.params
        )

        # Validate that all validator field references name real catalog fields.
        all_fields = set(cls.__catalog_fields__)
        for fname, validators in validator_map.items():
            if fname not in all_fields:
                raise TypeError(
                    f"{cls.__qualname__}: @catalog_validator targets {fname!r} which is not a "
                    f"catalog field. Available fields: {sorted(all_fields)}."
                )
            for v in validators:
                for dep in v.requires:
                    if dep not in all_fields:
                        raise TypeError(
                            f"{cls.__qualname__}: @catalog_validator for {fname!r} requires "
                            f"{dep!r} which is not a catalog field. "
                            f"Available fields: {sorted(all_fields)}."
                        )

    @classmethod
    def load(cls, context: Mapping[str, Any] | None = None, *, allow_save: bool = True) -> Self:
        """
        Create an instance of this catalog bound to *context*.

        Args:
            context: The catalog context.  Must be a `Mapping`, `dict`, or `None` (treated as
                `{}`).  `dict` contexts are normalized to an immutable `MappingProxyType` (a
                shallow copy is taken so later mutations to the original dict do not affect the
                catalog).  Other `Mapping` instances (e.g. a `MappingProxyType` from a parent
                catalog) are accepted as-is.
            allow_save: Whether `save()` may persist this catalog. False also disables saving
                on child catalogs, including children loaded or assigned later. Does not restrict
                `save_to()` or in-memory edits.

        Returns:
            A new instance with all fields in their unloaded state.

        Raises:
            TypeError: If the catalog has format-string fields but *context* is not a mapping.
            ValueError: If *context* is missing keys required by field templates.

        Examples:
        >>> from daglite.catalog import Catalog, catalog_field
        >>> class MyData(Catalog):
        ...     value: int = catalog_field(reader=lambda ctx: ctx["value"] * 2)
        >>> MyData.load({"value": 21}).value
        42
        """
        context = context if context is not None else {}

        # Normalize dict context to an immutable mapping.
        if isinstance(context, dict):
            normalized: Any = types.MappingProxyType(dict(context))  # shallow copy for stability
        elif isinstance(context, Mapping):
            normalized = context
        else:
            keys = sorted(cls.__catalog_params__)
            _hint = (
                f" Fields use format-string templates requiring keys: {keys}."
                if cls.__catalog_params__
                else ""
            )
            raise TypeError(
                f"{cls.__name__}.load() expected a dict, Mapping, or None; "
                f"got {type(context).__name__!r}.{_hint}"
            )

        # Public callbacks receive only parameters. Child loaders carry the folder prefix
        # explicitly in CatalogContext instead of hiding it inside a Mapping subclass.
        return cls._load(CatalogContext(normalized), allow_save=allow_save)

    @classmethod
    def _load(cls, context: CatalogContext, *, allow_save: bool) -> Self:
        """Load from explicit internal state; subcatalogs preserve it without wrapping mappings."""
        normalized = context.parameters

        # Validate that all template params are present (only when context is mapping-shaped).
        if cls.__catalog_params__:
            missing = cls.__catalog_params__ - set(normalized)
            if missing:
                raise ValueError(
                    f"{cls.__name__}.load(): missing required context keys: {sorted(missing)}. "
                    f"Provided keys: {sorted(normalized)}."
                )

        # Filesystem fields own their path rules; checking them never reads field values.
        for name in cls.__catalog_fields__:
            attr = getattr(cls, name)
            if isinstance(attr, _LazyDescriptor):
                attr.info.check_context(context)

        # Warn about literal destinations without a redirectable enclosing folder prefix.
        if not allow_save:
            _static_destination_fields = [
                fname
                for fname in cls.__catalog_fields__
                if isinstance(attr := getattr(cls, fname), _LazyDescriptor)
                and attr.info.has_static_destination(context)
            ]
            if _static_destination_fields:
                warnings.warn(
                    f"{cls.__name__} has allow_save=False but the following file or folder "
                    f"fields have fully static paths (no {{...}} placeholders): "
                    f"{_static_destination_fields}. "
                    f"save_to() skips them unless a relative path has an enclosing folder prefix. "
                    f"Use enclosing folder fields or context placeholders for explicit "
                    f"destinations. Add mode='read' on file fields to suppress this warning.",
                    UserWarning,
                    stacklevel=2,
                )

        obj: Self = cls.__new__(cls)
        obj.__catalog_state__ = context
        obj.__catalog_cache__ = {}
        obj.__catalog_loading__ = set()
        obj.__catalog_accessed__ = set()
        obj.__catalog_allow_save__ = allow_save
        return obj

    def _disable_save(self) -> None:
        """Disable ordinary saving on this catalog and already cached descendants."""
        pending: list[Catalog] = [self]
        seen: set[int] = set()
        while pending:
            catalog = pending.pop()
            if id(catalog) in seen:
                continue
            seen.add(id(catalog))
            catalog.__catalog_allow_save__ = False
            pending.extend(
                value for value in catalog.__catalog_cache__.values() if isinstance(value, Catalog)
            )

    def invalidate(self, *fields: str) -> None:
        """
        Discard cached fields; subsequent access reloads them.

        Args:
            *fields: Field names to discard. Omit to clear this catalog, including cached
                subcatalog references. Other references to discarded objects remain valid.

        Raises:
            KeyError: If any name is not a catalog field. Nothing is discarded in that case.
        """
        unknown = set(fields) - set(self.__catalog_fields__)
        if unknown:
            raise KeyError(f"Unknown catalog fields: {sorted(unknown)}")
        for name in fields or self.__catalog_fields__:
            self.__catalog_cache__.pop(name, None)
            self.__catalog_accessed__.discard(name)

    def validate(
        self,
        mode: Literal["all", "loaded", "accessed"] = "all",
        *,
        partitions: Literal["loaded", "all"] = "loaded",
    ) -> None:
        """
        Check field types, cross-field rules, and nested catalogs without replacing values.

        Args:
            mode: ``"all"`` loads every readable field. ``"loaded"`` checks cached fields;
                ``"accessed"`` checks explicitly accessed or assigned fields. Validation
                dependencies are checked too, loading them if necessary.
            partitions: Check loaded partition values, or load and check every partition.

        Cached values are checked strictly, without coercion. DataFrame annotations check the
        object type; column/content rules require a schema annotation or custom validator.
        Unassigned write-only fields are skipped. Validation does not mark fields as accessed.
        """
        self._check_modes(mode, partitions)
        self._validate_fields(self._select_fields(mode), mode=mode, partitions=partitions)

    @staticmethod
    def _check_modes(mode: str, partitions: str) -> None:
        if mode not in ("all", "loaded", "accessed"):
            raise ValueError(f"Unknown catalog mode: {mode!r}")
        if partitions not in ("loaded", "all"):
            raise ValueError(f"Unknown partition validation mode: {partitions!r}")

    def _select_fields(self, mode: str) -> tuple[str, ...]:
        if mode == "all":
            for name in self.__catalog_fields__:
                attr = getattr(type(self), name)
                if isinstance(attr, _LazyDescriptor) and attr.info.reader is not None:
                    attr._get_value(self, mark_accessed=False)
        selected = self.__catalog_accessed__ if mode == "accessed" else self.__catalog_cache__
        return tuple(name for name in self.__catalog_fields__ if name in selected)

    def _validate_fields(
        self,
        names: Collection[str],
        *,
        mode: Literal["all", "loaded", "accessed"],
        partitions: Literal["loaded", "all"],
        recurse: bool = True,
    ) -> None:
        from daglite.catalog.fields.fs import PartitionMap

        checked: set[str] = set()

        def check(name: str) -> None:
            if name in checked:
                return
            checked.add(name)
            attr = getattr(type(self), name)
            value = attr._get_value(self, mark_accessed=False)
            validate_cached(attr.adapter, value)
            for validator in self.__catalog_validators__.get(name, []):
                for dependency in validator.requires:
                    check(dependency)
            if isinstance(value, Catalog) and (recurse or name not in names):
                value.validate(mode=mode, partitions=partitions)
            elif isinstance(value, PartitionMap):
                value.validate(partitions=partitions)
            attr._run_field_validators(self, value)

        for name in names:
            check(name)

    def save(
        self,
        mode: Literal["all", "loaded", "accessed"] = "loaded",
        *,
        validate: bool = True,
        partitions: Literal["loaded", "all"] = "loaded",
    ) -> None:
        """
        Save selected fields, validating the entire selection before any writer runs.

        Args:
            mode: Save cached fields (default), explicitly accessed/assigned fields, or all
                readable fields. Dependencies loaded during validation are not added to the
                save selection. Nested catalogs follow the same selection mode.
            validate: Check selected values and dependencies before writing. Set to False
                to deliberately skip validation.
            partitions: Validate loaded partitions (default), or load and check all of them.
                Partition writers write loaded partitions only.

        Writes are sequential, not transactional. A writer failure raises CatalogSaveError
        with completed field names and the failed field; the failed writer may have partially
        written its own output. Catalogs with allow_save=False reject saving before any reads
        occur; disabled children are skipped for writes but still validated.
        """
        self._save(
            mode,
            validate=validate,
            partitions=partitions,
            context=self.__catalog_state__,
            alternate=False,
        )

    def save_to(
        self,
        context: Mapping[str, Any],
        *,
        mode: Literal["all", "loaded", "accessed"] = "loaded",
        validate: bool = True,
        partitions: Literal["loaded", "all"] = "loaded",
    ) -> None:
        """
        Save selected values to an alternate context using the same checks as save().

        Args:
            context: Destination template parameters. This explicit override permits saving
                catalogs with allow_save=False, including nested children.
            mode: Field selection, as in save(). Defaults to loaded fields.
            validate: Validate selected values and dependencies before the first write.
            partitions: Validate loaded partitions or all partitions.

        Folder fields compose destination prefixes at each level without changing source paths.
        File and glob paths under a folder must remain relative after formatting. Literal absolute
        paths and folder subtrees are skipped because they cannot be redirected. Export through
        the enclosing catalog to apply its folder declarations to the destination context.
        Custom catalog_field writers must honor the supplied context themselves. Fields without
        writers (including mode='read') remain skipped. The caller must supply a context that
        resolves to the intended destination; it can still resolve to the source.
        """
        if not isinstance(context, Mapping):
            raise TypeError("save_to() expected a Mapping context")
        out_ctx = CatalogContext(types.MappingProxyType(dict(context)))
        self._save(mode, validate=validate, partitions=partitions, context=out_ctx, alternate=True)

    def _save(
        self,
        mode: Literal["all", "loaded", "accessed"],
        *,
        validate: bool,
        partitions: Literal["loaded", "all"],
        context: CatalogContext,
        alternate: bool,
    ) -> None:
        """Save catalog with given mode and context."""

        self._check_modes(mode, partitions)
        if not self.__catalog_allow_save__ and not alternate:
            raise TypeError(
                f"{type(self).__name__} has allow_save=False and cannot be saved with save()."
            )

        # Freeze selection before validation can load dependencies. Planning resolves every
        # write destination without running writers, including paths when validate=False.
        selection = self._freeze_selection(mode)
        writes = selection.plan_writes(context, alternate=alternate)
        if validate:
            selection.validate(partitions)

        # Collection validation can load more entries. Prepare their complete destination lists
        # now, before executing even an unrelated field's writer.
        prepared = [write.prepare() for write in writes]
        completed: list[str] = []
        for write in prepared:
            try:
                write.run()
            except Exception as exc:
                raise CatalogSaveError(tuple(completed), write.field_name) from exc
            completed.append(write.field_name)

    def _freeze_selection(self, mode: str) -> _CatalogSelection:
        """Snapshot selected values and children without letting later validation expand them."""
        fields: list[_SelectedField] = []
        for name in self._select_fields(mode):
            info = getattr(type(self), name).info
            value = self.__catalog_cache__[name]
            child = value._freeze_selection(mode) if isinstance(value, Catalog) else None
            fields.append(_SelectedField(name, info, value, child))
        return _CatalogSelection(self, tuple(fields))

    def __repr__(self) -> str:
        loaded = sorted(self.__catalog_cache__.keys())
        return f"{type(self).__name__}(loaded={loaded!r})"


# region Internal


@dataclass(frozen=True)
class _SelectedField:
    """One frozen field value and, for catalog values, its selected child tree."""

    name: str
    info: CatalogFieldInfo
    value: Any
    child: _CatalogSelection | None


@dataclass(frozen=True)
class _WriteOperation:
    """A writer bound to its selected value, destination, and error-reporting name."""

    field_name: str
    info: CatalogFieldInfo
    value: Any
    context: CatalogContext
    exporting: bool

    def prepare(self) -> _PreparedWriteOperation:
        """Check collection destinations and bind the final values before execution."""
        return _PreparedWriteOperation(
            self.field_name,
            self.info.prepare_write(self.value, self.context, exporting=self.exporting),
        )


@dataclass(frozen=True)
class _PreparedWriteOperation:
    """One preflighted writer ready for execution and failure reporting."""

    field_name: str
    run: Callable[[], None]


@dataclass(frozen=True)
class _CatalogSelection:
    """A frozen catalog tree, shared by write planning and data validation."""

    catalog: Catalog
    fields: tuple[_SelectedField, ...]

    def validate(self, partitions: Literal["loaded", "all"]) -> None:
        """Validate the frozen tree, including branches whose writes are skipped."""
        self.catalog._validate_fields(
            tuple(field.name for field in self.fields),
            mode="loaded",
            partitions=partitions,
            recurse=False,
        )
        for field in self.fields:
            if field.child is not None:
                field.child.validate(partitions)

    def plan_writes(
        self, destination: CatalogContext, *, alternate: bool, field_prefix: str = ""
    ) -> list[_WriteOperation]:
        """Plan writes in declaration order; skipped branches remain available for validation."""
        writes: list[_WriteOperation] = []
        for field in self.fields:
            info = field.info
            label = field_prefix + field.name
            if alternate and not info.can_export(destination):
                continue
            if field.child is not None and not alternate:
                if not field.child.catalog.__catalog_allow_save__:
                    continue

            if info.writer is not None:
                context = destination if alternate else self.catalog.__catalog_state__
                info.check_context(context)
                writes.append(
                    _WriteOperation(label, info, field.value, context, exporting=alternate)
                )
            elif field.child is not None:
                # A field writer owns the whole value; only writerless catalog fields recurse.
                # Folder fields compose the destination prefix, while subcatalogs pass it through.
                child_destination = info.child_context(destination) if alternate else destination
                writes.extend(
                    field.child.plan_writes(
                        child_destination, alternate=alternate, field_prefix=label + "."
                    )
                )
        return writes


class _LazyDescriptor:
    """
    Descriptor for a single catalog field.

    On first access: loads via its reader, validates via `pydantic.TypeAdapter`,
    runs registered cross-field validators, then caches the result.  Subsequent
    accesses return the cached value directly.  Direct assignment also validates
    and caches, bypassing the reader.
    """

    def __init__(
        self, name: str, info: CatalogFieldInfo, adapter: TypeAdapter[Any], params: frozenset[str]
    ) -> None:
        self.name = name
        self.info = info
        self.adapter = adapter
        self.params = params

    def __set_name__(self, owner: type, name: str) -> None:  # pragma: no cover
        self.name = name

    def __get__(self, obj: Catalog | None, objtype: type[Catalog] | None = None) -> Any:
        """On access, return the cached value if available; otherwise load, validate, cache."""
        if obj is None:
            return self

        return self._get_value(obj, mark_accessed=True)

    def __set__(self, obj: Catalog, value: Any) -> None:
        """Replaces the field value with a new one, validating and caching it immediately."""
        self._validate_and_cache(obj, value)
        obj.__catalog_accessed__.add(self.name)

    def _get_value(self, obj: Catalog, *, mark_accessed: bool) -> Any:
        """Return the field value, optionally marking it as explicitly accessed."""

        cache: dict[str, Any] = obj.__catalog_cache__
        if self.name in cache:
            if mark_accessed:
                obj.__catalog_accessed__.add(self.name)
            return cache[self.name]

        if self.info.reader is None:
            raise TypeError(
                f"Catalog field {self.name!r} does not have a reader and has not "
                f"been assigned a value for retrieval."
            )

        loading: set[str] = obj.__catalog_loading__
        if self.name in loading:
            raise RuntimeError(
                f"Circular dependency detected while loading catalog field {self.name!r}. "
                f"Fields currently loading: {sorted(loading)}."
            )

        loading.add(self.name)
        try:
            raw = self.info.read(obj.__catalog_state__)
            validated = self.adapter.validate_python(raw)
            self._run_field_validators(obj, validated)
        finally:
            loading.discard(self.name)

        self._apply_save_policy(obj, validated)
        cache[self.name] = validated
        if mark_accessed:
            obj.__catalog_accessed__.add(self.name)
        return validated

    def _validate_and_cache(self, obj: Catalog, value: Any) -> None:
        """Validates a value and caches it, running validators and rolling back on failure."""

        cache: dict[str, Any] = obj.__catalog_cache__
        validated = self.adapter.validate_python(value)
        had_original = self.name in cache
        original_value = cache.get(self.name)
        cache[self.name] = validated

        try:
            # Run validators for this field (will materialize any unloaded dependencies)
            self._run_field_validators(obj, validated)

            # Run any validators for other fields that depend on this field
            for field_name, validators in type(obj).__catalog_validators__.items():
                if field_name == self.name or field_name not in cache:
                    continue
                if not any(self.name in validator.requires for validator in validators):
                    continue

                descriptor = getattr(type(obj), field_name)
                if isinstance(descriptor, _LazyDescriptor):  # pragma: no branch
                    descriptor._run_field_validators(obj, cache[field_name])
        except Exception:
            if had_original:
                cache[self.name] = original_value
            else:
                cache.pop(self.name, None)
            raise

        self._apply_save_policy(obj, validated)

    def _apply_save_policy(self, obj: Catalog, value: Any) -> None:
        """Apply inherited and field-level restrictions to loaded or assigned children."""
        if isinstance(value, Catalog) and not (obj.__catalog_allow_save__ and self.info.allow_save):
            value._disable_save()

    def _run_field_validators(self, obj: Catalog, value: Any) -> None:
        """Runs all registered validators that depend on this field."""

        cache: dict[str, Any] = obj.__catalog_cache__
        cls_validators = type(obj).__catalog_validators__.get(self.name, [])

        for validator in cls_validators:
            for dep in validator.requires:
                if dep not in cache:
                    descriptor = getattr(type(obj), dep)
                    if isinstance(descriptor, _LazyDescriptor):  # pragma: no branch
                        descriptor._get_value(obj, mark_accessed=False)
                    else:  # pragma: no cover
                        getattr(obj, dep)

            params = {self.name: value, **{dep: cache[dep] for dep in validator.requires}}
            validator.func(obj, **params)

    def __repr__(self) -> str:
        return f"_LazyDescriptor(name={self.name!r})"


def _get_catalog_type_hints(cls: type[Any]) -> dict[str, Any]:
    """Resolve annotations or raise a clear error when runtime names are unavailable."""
    try:
        return typing.get_type_hints(cls, include_extras=True)
    except NameError as exc:
        raise TypeError(
            f"{cls.__qualname__}: catalog field annotations must resolve at runtime. "
            f"Import referenced types outside TYPE_CHECKING blocks or provide a runtime-visible "
            f"alias. Original error: {exc}"
        ) from exc


class SubcatalogField(BaseFieldSentinel):
    """Sentinel for a nested catalog field that inherits the parent context directly."""

    def __init__(self, *, allow_save: bool = True) -> None:
        self._allow_save = allow_save

    @override
    def get_format_params(self, annotation: Any = None) -> frozenset[str]:
        if (
            annotation is not None
            and isinstance(annotation, type)
            and issubclass(annotation, Catalog)
        ):
            return annotation.__catalog_params__
        return frozenset()

    def resolve(self, name: str, annotation: Any) -> CatalogFieldInfo:
        if not (isinstance(annotation, type) and issubclass(annotation, Catalog)):
            raise TypeError(
                f"Subcatalog field '{name}' requires a Catalog subclass annotation, "
                f"got {annotation!r}."
            )
        catalog_cls = annotation
        allow_save = self._allow_save

        def reader(context: CatalogContext) -> Any:
            # Pass both parameters and folder state explicitly when loading a child.
            return catalog_cls._load(context, allow_save=allow_save)

        return CatalogFieldInfo(reader=reader, allow_save=allow_save)
