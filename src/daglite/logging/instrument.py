"""Time ordinary Python calls and blocks without starting a Daglite session."""

from __future__ import annotations

import inspect
import logging
from collections.abc import Callable
from collections.abc import Generator
from contextlib import contextmanager
from functools import wraps
from typing import ParamSpec, TypeVar, cast
from uuid import uuid4

from daglite._instrument import instrument_context
from daglite._templates import parse_template

P = ParamSpec("P")
T = TypeVar("T")


@contextmanager
def log_session(logger: logging.Logger) -> Generator[None, None, None]:
    """
    Log an application run with a unique ID and elapsed time.

    Failures include a traceback and propagate to the caller. The context manager
    uses the supplied logger's existing configuration.
    """
    with instrument_context(
        logger, f"log session {uuid4()}", ("starting", "finished"), start_level=logging.INFO
    ):
        yield


@contextmanager
def log_step(
    logger: logging.Logger, label: str, *, verbose: bool = False
) -> Generator[None, None, None]:
    """
    Time a block and log its completion at INFO.

    Set verbose to log the start at INFO instead of DEBUG. Errors propagate
    after a short failure message so an outer log_session can log the traceback.
    """
    with instrument_context(
        logger,
        label,
        ("starting", "finished"),
        start_level=logging.INFO if verbose else logging.DEBUG,
        log_traceback=False,
    ):
        yield


def log_call(
    logger: logging.Logger, label: str, *, verbose: bool = False
) -> Callable[[Callable[P, T]], Callable[P, T]]:
    """
    Time a regular or async function with the same logging policy as log_step.

    Use named parameters in the label, e.g. "read {path}". Defaults are bound
    before formatting. For generators, wrap iteration in log_step instead.
    """

    def decorate(func: Callable[P, T]) -> Callable[P, T]:
        if inspect.isgeneratorfunction(func) or inspect.isasyncgenfunction(func):
            raise TypeError("Use log_step around iteration to time a generator")
        signature = inspect.signature(func)
        fields = parse_template(label)
        unknown = fields.difference(signature.parameters)
        if unknown:
            raise ValueError(f"Unknown log label parameters: {', '.join(sorted(unknown))}")

        def resolve_label(*args: P.args, **kwargs: P.kwargs) -> str:
            bound = signature.bind(*args, **kwargs)
            bound.apply_defaults()
            return label.format_map(bound.arguments)

        if inspect.iscoroutinefunction(func):

            @wraps(func)
            async def run_async(*args: P.args, **kwargs: P.kwargs) -> object:
                with log_step(logger, resolve_label(*args, **kwargs), verbose=verbose):
                    return await func(*args, **kwargs)

            return cast(Callable[P, T], run_async)

        @wraps(func)
        def run(*args: P.args, **kwargs: P.kwargs) -> T:
            with log_step(logger, resolve_label(*args, **kwargs), verbose=verbose):
                return func(*args, **kwargs)

        return run

    return decorate
