"""Shared task configuration, argument binding and name resolution."""

import abc
import functools
import inspect
from collections.abc import Callable
from dataclasses import KW_ONLY
from dataclasses import dataclass
from typing import Any, Generic, ParamSpec, TypeVar

from daglite._templates import parse_template
from daglite._templates import resolve_template
from daglite.cache.core import CacheHashFn
from daglite.cache.core import default_cache_hash
from daglite.cache.store import CacheStore

# Built-in template variables available in name templates.
_TEMPLATE_VAR_MAP_INDEX = "map_index"
_TEMPLATE_VAR_ITER_INDEX = "iter_index"
_BUILTIN_TEMPLATE_VARS = {_TEMPLATE_VAR_MAP_INDEX, _TEMPLATE_VAR_ITER_INDEX}


def validate_task_name(name: str, func: Callable[..., Any]) -> None:
    """
    Checks that a task name uses only parameter names and built-in placeholders.

    Args:
        name: Task name template to validate.
        func: Function whose parameters supply values for the template.

    Raises:
        ValueError: The template is malformed or contains an unknown placeholder.
    """
    placeholders = parse_template(name)
    if not placeholders:
        return

    available = set(inspect.signature(func).parameters) | _BUILTIN_TEMPLATE_VARS
    if unknown := placeholders - available:
        raise ValueError(
            f"Name template '{name}' references {unknown} which won't be available "
            f"at runtime. Available placeholders: {sorted(available)}."
        )


P = ParamSpec("P")
R = TypeVar("R", covariant=True)


@dataclass(frozen=True)
class Task(abc.ABC, Generic[P, R]):
    """
    Wraps a callable with shared task configuration and its original call signature.

    In `Task[P, R]`, `P` describes the parameters and `R` is the result of calling
    the task. For a coroutine function, the call returns a coroutine. For a generator
    function, it returns a synchronous or asynchronous iterator.

    Tasks are created through the [`task`][daglite.tasks.task] decorator, which validates
    their configuration and selects the appropriate concrete implementation. Direct
    instantiation of concrete task classes is unsupported.

    Attributes:
        func: Wrapped user function.
        name: Name template rendered for each invocation.
        description: Task description supplied by the caller or taken from the docstring.
        backend: Recorded preference. For mapped calls, `map_tasks` selects the backend.
        retries: Number of additional attempts allowed after a task body failure.
        timeout: Requested timeout in seconds, currently stored for inspection only.
        cache: Whether to cache results, or a store or path to use for this task.
        cache_store: Optional store or path to use when `cache=True`.
        cache_ttl: Lifetime in seconds for each cached result.
        cache_hash_fn: Custom hash function for caching. Expects `(func, bound_args) -> str`.
    """

    func: Callable[P, R]
    name: str
    description: str | None = None
    backend: str | None = None

    _: KW_ONLY
    retries: int = 0
    timeout: float | None = None
    cache: bool | CacheStore | str = False
    cache_store: CacheStore | str | None = None
    cache_ttl: int | None = None
    cache_hash_fn: CacheHashFn | None = None

    # A docstring on __call__ can replace the user's docstring in editor hovers.
    @abc.abstractmethod
    def __call__(self, *args: P.args, **kwargs: P.kwargs) -> R:
        raise NotImplementedError()

    @property
    @abc.abstractmethod
    def is_async(self) -> bool:
        """Whether the wrapped function is a coroutine or an async generator function."""
        raise NotImplementedError()

    @property
    @abc.abstractmethod
    def is_generator(self) -> bool:
        """Whether the wrapped function is a generator function (sync or async)."""
        raise NotImplementedError()

    @functools.cached_property
    def name_placeholders(self) -> frozenset[str]:
        """Placeholder names in `name`, or an empty frozenset if there are none."""
        return parse_template(self.name)

    @functools.cached_property
    def signature(self) -> inspect.Signature:
        """Signature of the underlying function."""
        return inspect.signature(self.func)

    def __post_init__(self) -> None:
        """Preserves the wrapped function's docstring on the task instance."""
        object.__setattr__(self, "__doc__", self.func.__doc__)

    @property
    def __wrapped__(self) -> Callable[P, R]:
        """The original callable used by Python's inspection tools."""
        return self.func

    def resolve_name(
        self,
        bound: dict[str, Any],
        *,
        map_index: int | None = None,
        iter_index: int | None = None,
    ) -> str:
        """
        Renders the name for one invocation, including its map index when available.

        Supplied indices take precedence over arguments of the same name. If the
        template omits `{map_index}`, the map index appears in square brackets
        at the end of the name.

        Args:
            bound: Task arguments keyed by parameter name.
            map_index: Zero-based position in a map or gather operation.
            iter_index: Value for `{iter_index}` when supplied explicitly. Task
                execution resolves the name once, before a stream yields any items.
        """
        if self.name_placeholders:
            template_vars = {**bound}
            # The map and iter indices should be added prior to resolving the template
            if map_index is not None:
                template_vars[_TEMPLATE_VAR_MAP_INDEX] = map_index
            if iter_index is not None:
                template_vars[_TEMPLATE_VAR_ITER_INDEX] = iter_index

            resolved = resolve_template(self.name, template_vars)

            # If the template did NOT consume {map_index}, append [index] suffix.
            if map_index is not None and _TEMPLATE_VAR_MAP_INDEX not in self.name_placeholders:
                return f"{resolved}[{map_index}]"

            return resolved

        if map_index is not None:
            return f"{self.name}[{map_index}]"

        return self.name

    def bind_args(self, args: tuple[Any, ...], kwargs: dict[str, Any]) -> dict[str, Any]:
        """
        Binds arguments for task metadata, name resolution and cache keys.

        Args:
            args: Positional arguments to bind.
            kwargs: Keyword arguments to bind.

        Returns:
            Arguments keyed by parameter name, including defaults. If binding raises
            `TypeError`, the method returns the original keyword arguments so the
            invocation can still report the call failure.
        """
        try:
            ba = self.signature.bind(*args, **kwargs)
            ba.apply_defaults()
            return dict(ba.arguments)
        except TypeError:
            return kwargs

    def compute_cache_key(self, bound: dict[str, Any]) -> str:
        """
        Computes the cache key using the task's custom hash function or Daglite's default.

        Args:
            bound: Bound arguments for the task.
        """
        hash_fn = self.cache_hash_fn or default_cache_hash
        return hash_fn(self.func, bound)
