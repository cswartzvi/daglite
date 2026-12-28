# Creating Plugins

Use a hook to participate in execution or an event to observe it on the coordinator. If your plugin used the topic registry or a `reporter` argument, see [Migrating Plugins](migrating.md).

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
| `@hook.after_session_end` | `session_id, duration` | After accepted lifecycle events and worker logs drain |
| `@hook.before_task` | `metadata` | Once before execution on a cache miss or uncached call |
| `@hook.after_task` | `metadata, result, duration` | After success or normal generator exhaustion, which supplies `result=None` |
| `@hook.on_task_error` | `metadata, error, duration` | When the task body fails and has no retries left |
| `@hook.before_retry` | `metadata, attempt, error` | Before a retry, starting at attempt 1 |
| `@hook.after_retry` | `metadata, attempt, succeeded` | After a retry attempt |
| `@hook.on_cache_hit` | `metadata, key, value` | Before returning a cached value, skipping execution hooks |
| `@hook.on_task_yield` | `metadata, index` | Before each yield, starting at index 0 |

Session hooks run on the caller. Task hooks run where the task runs and can see live Python objects. Durations are in seconds. Existing `@hook_impl` methods can keep their original names. Remove the obsolete `reporter` argument from their signatures.

## Supply task hooks

A plugin author implements `create_worker_plugin()` when the plugin needs hooks to run with a task. The method returns the component that implements those hooks. Inline and thread-backed tasks use that component from the session, and each process worker reconstructs its own instance under the same registration name.

For process execution, the component class must be importable and implement `to_config()` and `from_config()` with a pickle-serializable configuration. A plugin that defines task hooks directly can use them for inline or thread-backed tasks. Daglite names the plugin if its task-side component is missing or invalid. If reconstruction fails in a worker, that worker returns the named error before it executes the task body.

## Observe lifecycle events

Use `@event.task` to follow task execution from the coordinator. For example, a plugin can collect task outcomes without installing a logger or sending its state to workers.

```pycon
>>> from daglite import map_tasks, session, task
>>> from daglite.plugins import TaskEvent, event
>>> class Activity:
...     def __init__(self):
...         self.transitions = []
...
...     @event.task
...     def record(self, event: TaskEvent) -> None:
...         self.transitions.append((event.name, event.phase))
...
>>> @task
... def double(x):
...     return 2 * x
...
>>> activity = Activity()
>>> with session(plugins=activity):
...     values = map_tasks(double, [3], backend="thread")
>>> activity.transitions
[('double[0]', 'started'), ('double[0]', 'completed')]

```

Each invocation has its own `task_id`, shared across retries. The frozen record includes the session ID, resolved task name, execution backend, timestamp, originating process and thread, and the parent ID and map index when available. Durations are in seconds. Task events omit input dictionaries, results, cache keys, exception objects and exception messages. Keep sensitive values out of task name templates because the resolved name is visible to subscribers.

| Execution path | Phases in publication order |
| --- | --- |
| Success or generator exhaustion | `started` → `completed` |
| Cache hit | `cache_hit` only |
| Body failure without retries | `started` → `failed` |
| Success on the first retry | `started` → `retrying` → `retry_finished` → `completed` |
| Failure after one retry | `started` → `retrying` → `retry_finished` → `failed` |
| Cancellation during execution | `started` → `cancelled` |
| Early close or rejected non-`None` send after a yield | `started` → `closed` |

Retries count from `attempt=1`. Inspect `succeeded` on `retry_finished`. A `failed` event identifies the exception class in `error_type` and the `failure_stage` as `body`, `hook` or `cache`. A cache lookup can fail before `started`. A cache write or completion hook can fail after the body returns. Only body failures trigger retries. If the error hook also raises, `TaskError` keeps the original body error as its cause.

Generators begin on the first pull. Each yield calls the local `@hook.on_task_yield` without sending a notification. Breaking out of a loop can leave an iterator suspended. Use `close()` or `aclose()` for deterministic early cleanup.

Use one synchronous method with signature `(self, event)` per event family on a plugin. Daglite rejects duplicate subscriptions at session setup. The second family, `@event.catalog`, accepts a `CatalogEvent`. Automatic catalog publication is planned separately.

Daglite calls ordinary subscribers in plugin registration order on a dedicated coordinator thread. If a subscriber raises an exception, including `SystemExit`, Daglite logs the error and continues to the next subscriber. A synchronous hook can still raise `SystemExit` at the call site. An observer can share state with its own `@hook.after_session_end` method. An observer-only plugin needs no worker component.

Read the collected events after the session exits. A task can return before its subscribers finish. A worker can also complete a computation and fail to serialize its result. Use the task call or future to determine whether the caller received the result. If `gather_tasks` fails or is cancelled, it cancels and awaits its unfinished children before propagating the original error.

## Delivery and shutdown

Each session orders accepted task events, [process logs](built-in.md#worker-logging) and [managed application logs](../api-reference/logging.md#ordered-session-logs) in one queue. Concurrent tasks can interleave. A task can return as soon as its result is ready, even while output is pending.

The `DagliteLogs` thread handles log records and renders lifecycle messages in place. It passes events to a separate `DagliteEvents` thread when ordinary subscribers are present. A slow subscriber can delay other subscribers without holding up logging. A slow log handler can delay subsequent events. See [how one result reaches the caller and the log](../architecture.md#follow-one-result).

Event methods on `LifecycleLoggingPlugin` and its subclasses run on the log thread. Put unrelated work in a separate subscriber so the writer can keep up.

Both queues grow in memory as messages arrive. A sustained backlog can exhaust memory and prolong shutdown. Keep handlers short and filter noisy loggers before starting the process pool.

Daglite uses Python pickle between trusted local processes. Workers log serialization failures locally. If a worker exits abruptly, notifications already accepted by the queue remain available for dispatch. A notification still in transit may be lost.

If a log handler raises `SystemExit` during replay, the consumer continues with the next message. If a consumer thread itself fails, Daglite stops accepting messages for that queue. Failure of the logging thread also stops worker forwarding. Tasks can still run. Cleanup reports incomplete delivery before the final session hook, so any counts collected by observers can be partial.

Leave shutdown to the session owner. A subscriber or replay handler that tries to stop its own process backend or backend manager synchronously gets a `RuntimeError` because shutdown would wait for that same callback.

On graceful shutdown, Daglite closes backend submissions, stops workers and waits for handlers to finish processing accepted events and log records before calling `@hook.after_session_end`. An async session keeps the event loop running while it waits and finishes cleanup before propagating cancellation.
