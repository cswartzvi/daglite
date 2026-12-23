# Creating Plugins

## Register plugins

Use `register_plugins(...)` to set defaults for subsequent sessions, or pass `plugins=...` to `session()` or `async_session()` for one session. Register each plugin instance once. Daglite keeps the registered instance for session hooks and coordinator event handlers.

Daglite generates distinct names for unnamed instances. Use keyword names with `register_plugins()` or a mapping with `session(plugins=...)` when names are useful in diagnostics.

Use one Daglite decorator per method. For example, a plugin can use `@hook.before_task`, `@event.task` and legacy `@hook_impl` on separate methods. Stacking them raises `TypeError` when Python defines the class.

## Participate in execution

Choose a `@hook` decorator and give the method a name that describes what it does. For example, this plugin collects results from two inline calls.

```pycon
>>> from daglite import session, task
>>> from daglite.plugins import hook
>>> class Results:
...     def __init__(self):
...         self.values = []
...
...     @hook.after_task
...     def collect(self, result):
...         self.values.append(result)
...
>>> @task
... def square(x):
...     return x * x
...
>>> results = Results()
>>> with session(plugins=[results]):
...     values = [square(2), square(3)]
>>> results.values
[4, 9]

```

Write ordinary synchronous instance methods, even for async tasks. Include only the arguments you need, using the names below. Leave out defaults, variadic arguments and keyword-only parameters. Pluggy validates required argument names at registration. Hook exceptions propagate to the operation, so a before hook can prevent work.

| Decorator | Available arguments | When it runs |
| --- | --- | --- |
| `@hook.before_session_start` | `session_id` | Before the session body |
| `@hook.after_session_end` | `session_id, duration` | After accepted notifications drain |
| `@hook.before_task` | `metadata` | Once before execution on a cache miss or uncached call |
| `@hook.after_task` | `metadata, result, duration` | After success or normal generator exhaustion, which supplies `result=None` |
| `@hook.on_task_error` | `metadata, error, duration` | On terminal execution failure |
| `@hook.before_retry` | `metadata, attempt, error` | Before a retry, starting at attempt 1 |
| `@hook.after_retry` | `metadata, attempt, succeeded` | After a retry attempt |
| `@hook.on_cache_hit` | `metadata, key, value` | Before returning a cached value, skipping execution hooks |
| `@hook.on_task_yield` | `metadata, index` | Before each yield, starting at index 0 |

Session hooks run on the caller. Task hooks run where the task runs and can see live Python objects. Durations are in seconds. Existing `@hook_impl` methods keep their original names and signatures.

## Supply task hooks

A plugin author implements `create_worker_plugin()` when the plugin needs hooks to run with a task. The method returns the component that implements those hooks. Inline and thread-backed tasks use that component from the session, and each process worker reconstructs its own instance under the same registration name.

For process execution, the component class must be importable and implement `to_config()` and `from_config()` with a pickle-serializable configuration. A plugin that defines task hooks directly can use them for inline or thread-backed tasks. Daglite names the plugin if its task-side component is missing or invalid. If reconstruction fails in a worker, that worker returns the named error before it executes the task body.

## Observe lifecycle events

The typed event API is being introduced in stages. This release provides registration and dispatch. Automatic task and catalog publication will follow separately. Existing log records and custom topics still use their current handlers.

```python
from daglite.plugins import CatalogEvent, TaskEvent, event


class Activity:
    @event.task
    def record_task(self, event: TaskEvent) -> None:
        print(event.name, event.phase)

    @event.catalog
    def record_io(self, event: CatalogEvent) -> None:
        print(event.field, event.action, event.phase)
```

Use one synchronous method with signature `(self, event)` per event family on a plugin. Daglite rejects duplicate subscriptions during session setup. Each subscriber receives a frozen snapshot with the session identity, timestamp, originating process and thread. The catalog type is available without the catalog extra.

Daglite uses a separate Pluggy namespace to call subscribers in plugin registration order on the session's coordinator thread. If a subscriber raises, Daglite logs the error and continues to the next subscriber. An observer can share state with its own `@hook.after_session_end` method. An observer-only plugin needs no worker component.

## Existing event handlers

Use `register_event_handlers(registry)` to register coordinator callbacks. A task hook can call its `reporter.report(event_type, data)` to publish a notification. One coordinator thread runs these callbacks for inline, thread, and process producers. Events from an individual producer retain publication order. Events from separate producers can interleave.

Publishing queues the event and lets the producer continue. Session shutdown closes backend submissions, stops the workers, and waits for accepted handlers to finish before calling `after_session_end`. An async session keeps the event loop running while it waits and finishes cleanup before propagating cancellation. Use a synchronous hook when a caller needs a decision before continuing.

The coordinator queue and each process backend's event queue hold up to 1,024 pending events. If a queue is full, Daglite logs the drop and discards the incoming notification. Process transport diagnostics are logged locally on the worker. A handler exception is logged and other handlers can continue. Treat payload values as read-only after publishing.

Local process workers send a serialized envelope with an event identifier, schema version, timestamp, process and thread identity, and session and task IDs where available. The process transport uses Python pickle between trusted local processes. An unserializable event is logged at publication. If a worker exits abruptly, events already accepted by the queue remain available for dispatch. An event still in transit may be lost.
