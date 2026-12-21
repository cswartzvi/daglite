"""Timing and logging shared by standalone calls and catalog I/O."""

from __future__ import annotations

import logging
import time
from collections.abc import Callable
from collections.abc import Generator
from contextlib import contextmanager
from functools import wraps
from typing import ParamSpec, TypeVar

P = ParamSpec("P")
T = TypeVar("T")


@contextmanager
def instrument_context(
    logger: logging.Logger,
    label: str,
    verb: tuple[str, str],
    *,
    start_level: int = logging.DEBUG,
    log_traceback: bool = True,
) -> Generator[None, None, None]:
    """Log the start, completion, or failure of one operation."""
    start = time.perf_counter()
    logger.log(start_level, "%s %s", verb[0].capitalize(), label)
    try:
        yield
    except Exception:
        logger.error(
            "Failed %s after %s",
            label,
            format_duration(time.perf_counter() - start),
            exc_info=log_traceback,
        )
        raise
    else:
        logger.info(
            "%s %s in %s", verb[1].capitalize(), label, format_duration(time.perf_counter() - start)
        )


def instrument_call(
    logger: logging.Logger, label: str, verb: tuple[str, str], func: Callable[P, T]
) -> Callable[P, T]:
    """Wrap a reader or writer while preserving its signature."""

    @wraps(func)
    def wrapped(*args: P.args, **kwargs: P.kwargs) -> T:
        with instrument_context(logger, label, verb):
            return func(*args, **kwargs)

    return wrapped


def format_duration(duration: float) -> str:
    """Format duration in seconds to human-readable string."""
    if duration < 1:
        return f"{duration * 1000:.0f} ms"
    elif duration < 60:
        return f"{duration:.2f} s"
    else:
        minutes = int(duration // 60)
        seconds = duration % 60
        return f"{minutes} min {seconds:.2f} s"
