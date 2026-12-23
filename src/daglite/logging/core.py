"""Task context and formatting for standard logging."""

import logging
from uuid import UUID

from daglite._resolvers import resolve_task_metadata

LOGGER_EVENT = "daglite.logging"  # Event name for log records sent via reporter

TASK_EXTRA_ID = "daglite_task_id"  # LogRecord extra field for task ID
TASK_EXTRA_NAME = "daglite_task_name"  # LogRecord extra field for task name
TASK_EXTRA_KEY = "daglite_task_key"  # LogRecord extra field for task key (name + map index)


class TaskContextFilter(logging.Filter):
    """
    Fill missing task fields on a log record before a handler formats or queues it.

    Attach to a handler in the emitting thread. Explicit fields and forwarded task
    metadata take precedence. Outside a task each missing field defaults to "".
    """

    def filter(self, record: logging.LogRecord) -> bool:
        """Enrich the record without suppressing it."""
        fields = vars(record)
        for key, value in _task_log_extra().items():
            fields.setdefault(key, value)
        return True


def _task_log_extra() -> dict[str, str]:
    meta = resolve_task_metadata()
    if meta is None:
        return {TASK_EXTRA_ID: "", TASK_EXTRA_NAME: "", TASK_EXTRA_KEY: ""}

    return build_task_extra(meta.id, meta.name)


def build_task_extra(task_id: UUID, task_name: str) -> dict[str, str]:
    """Build task context dict for logging extra fields."""
    return {TASK_EXTRA_ID: str(task_id), TASK_EXTRA_NAME: task_name, TASK_EXTRA_KEY: task_name}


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
