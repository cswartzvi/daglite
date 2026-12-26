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

Generator tasks should declare `Iterator[T]` for synchronous streams and
`AsyncIterator[T]` for asynchronous streams, where `T` is the type of each
yielded item. Both decorator forms preserve the declared return type for
static type checking. For example, `Generator[int, str, None]` tells a type
checker that `stream.send("hello")` is valid, but after a yield that call
closes the task stream and raises `TypeError`.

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
