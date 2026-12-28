# Logging

Use a standard Python logger in tasks and ordinary functions. Configure output once in the application entry point before starting workers.

## Ordered session logs

Wrap your destination with `SessionLogHandler(target)` and attach only the wrapper to the logger. This standalone application sends task, lifecycle and caller messages to one stream.

```python
import logging

from daglite import map_tasks, session, task
from daglite.logging import LifecycleLoggingPlugin, SessionLogHandler

logger = logging.getLogger("pipeline")


@task
def double(value: int) -> int:
    logger.info("Computing %s", value)
    return value * 2


if __name__ == "__main__":
    target = logging.StreamHandler()
    logger.addHandler(SessionLogHandler(target))
    logger.setLevel(logging.INFO)
    logger.propagate = False
    with session(backend="process", plugins=LifecycleLoggingPlugin(name=logger.name)):
        [result] = map_tasks(double, [3])
        logger.info("Received %s", result)
```

The explicit logger name keeps the script and its spawned worker on the same logger. Within an importable module, `logging.getLogger(__name__)` also works. For accepted records in this session, the handler receives the task start, `Computing 3`, task completion and `Received 6` in that order. Independent tasks may interleave. Ordinary `print()` calls and unwrapped handlers can appear earlier. [Session shutdown](../plugins/creating.md#delivery-and-shutdown) waits for pending output.

Outside a session the wrapper delegates directly to the target. The application retains control of its formatter, filters and lifetime. Keep the target open until the session exits.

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
