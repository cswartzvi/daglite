"""Standard logging for standalone catalog I/O."""

from __future__ import annotations

import logging
import os
import re
import time
from collections.abc import Callable
from collections.abc import Generator
from contextlib import contextmanager
from functools import wraps
from pathlib import Path
from typing import ParamSpec, TypeVar

P = ParamSpec("P")
T = TypeVar("T")


@contextmanager
def instrument_context(
    logger: logging.Logger, label: str, verb: tuple[str, str]
) -> Generator[None]:
    """Log the start, completion, or failure of one catalog operation."""
    start = time.perf_counter()
    logger.debug("%s %s", verb[0].capitalize(), label)
    try:
        yield
    except Exception:
        logger.exception("Failed %s after %.3fs", label, time.perf_counter() - start)
        raise
    else:
        logger.info("%s %s in %.3fs", verb[1].capitalize(), label, time.perf_counter() - start)


def instrument_call(
    logger: logging.Logger, label: str, verb: tuple[str, str], func: Callable[P, T]
) -> Callable[P, T]:
    """Wrap a reader or writer while preserving its signature."""

    @wraps(func)
    def wrapped(*args: P.args, **kwargs: P.kwargs) -> T:
        with instrument_context(logger, label, verb):
            return func(*args, **kwargs)

    return wrapped


def display_path(path: str) -> str:
    """Render local paths with native separators and leave remote URLs intact."""
    if "://" in path:
        return path
    if os.name == "nt" and re.match(r"^/[A-Za-z]:/", path):
        path = path[1:]
    return str(Path(path).resolve())
