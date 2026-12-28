"""Select worker log levels and replay forwarded records on the coordinator."""

import logging
from collections.abc import Callable
from collections.abc import Iterable

from daglite.logging._handlers import WorkerLog
from daglite.logging._handlers import WorkerLogLevels
from daglite.logging.plugin import CentralizedLoggingPlugin


def _minimum_log_level(plugins: Iterable[object]) -> int:
    levels = (plugin._level for plugin in plugins if isinstance(plugin, CentralizedLoggingPlugin))
    return min(levels, default=logging.NOTSET)


def worker_log_receiver(plugins: Iterable[object]) -> Callable[[WorkerLog], None]:
    """Replay worker records through coordinator logging, even without a logging plugin."""
    minimum = _minimum_log_level(plugins)

    def replay(message: WorkerLog) -> None:
        record = logging.makeLogRecord(message.fields)
        logger = logging.getLogger(record.name)
        if record.levelno >= minimum and logger.isEnabledFor(record.levelno):
            record._daglite_already_forwarded = True  # type: ignore[attr-defined]
            logger.handle(record)

    return replay


def snapshot_worker_log_levels(plugins: Iterable[object]) -> WorkerLogLevels:
    """Capture logger settings and the coordinator threshold for process workers."""
    minimum = _minimum_log_level(plugins)
    root = logging.getLogger()
    return WorkerLogLevels(
        root=root.level,
        named={
            name: (logger.level, logger.disabled)
            for name, logger in root.manager.loggerDict.copy().items()
            if isinstance(logger, logging.Logger) and (logger.level or logger.disabled)
        },
        disabled_through=root.manager.disable,
        minimum=minimum,
    )
