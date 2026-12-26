# Tasks

Both `@task` and `@task(...)` produce a `Task[P, R]`. The parameters `P` come from
the decorated function. The return type `R` describes what the caller receives
immediately, including a coroutine for an async function or an iterator for a stream.

```python
from daglite import Task, task


@task
def answer() -> int:
    """Returns the meaning of life."""
    return 42


def run(operation: Task[[], int]) -> int:
    return operation()


assert run(answer) == 42
```

Daglite chooses the concrete wrapper at runtime. Code that needs a specific
wrapper can narrow the type with an `isinstance` check.

::: daglite.tasks
    options:
      members:
        - task
        - Task
        - SyncTask
        - AsyncTask
        - SyncTaskStream
        - AsyncTaskStream
        - TaskMetadata
