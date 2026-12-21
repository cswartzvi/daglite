# Logging

Use a standard Python logger in tasks and ordinary functions. Configure output once in the application entry point before starting workers.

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
logger.setLevel(logging.INFO)
logger.info("Ready")
```

## API

::: daglite.logging
