# Logging

Use a standard Python logger in tasks and ordinary functions. Configure output once in the application entry point before starting workers.

```python
import logging
from pathlib import Path

from daglite.logging import configure_logging, log_call, log_session, log_step

logger = logging.getLogger(__name__)


@log_call(logger, "read {filename}")
def read(filename: str) -> str:
    return Path(filename).read_text(encoding="utf-8")


if __name__ == "__main__":
    configure_logging(console="plain", log_file="app.log")
    with log_session(logger), log_step(logger, "import data"):
        data = read("README.md")
```

The helpers work outside a Daglite session. `log_call` times regular and async functions. Wrap iteration in `log_step` to time a generator. Failures propagate to the caller, and `log_session` logs the traceback.

## Task fields

Daglite's handlers supply `daglite_task_id`, `daglite_task_name`, and `daglite_task_key`. Mapped tasks include the index in their resolved name. Explicit `extra=` values take precedence. Outside a task, missing fields default to empty strings.

For an application with its own logging configuration, attach the filter to each handler that needs task fields. If using a queue, attach it to the producer's `QueueHandler` while the task context is active. Daglite captures process worker fields before forwarding records to the coordinator.

```python
import logging

from daglite.logging import TaskContextFilter

logger = logging.getLogger(__name__)
handler = logging.StreamHandler()
handler.addFilter(TaskContextFilter())
handler.setFormatter(logging.Formatter("%(daglite_task_key)s %(message)s"))
logger.addHandler(handler)
```

## API

::: daglite.logging
