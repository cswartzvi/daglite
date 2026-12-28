# Migrating Plugins

Daglite now publishes task lifecycle events itself. Plugins can subscribe to these events or run synchronous hooks where a task executes. Both use Pluggy. The beta removes custom topics, the event registry and the `reporter` hook argument.

## Configure logging at startup

Constructing `LifecycleLoggingPlugin()` now leaves application logging unchanged. If you relied on automatic console and file output in a Python application, call `daglite.logging.configure_logging()` once before opening a session. The CLI continues to install its preset automatically.

For a custom configuration, pass your `dictConfig` dictionary to `configure_logging(config)`. Existing `LifecycleLoggingPlugin(config=...)` calls apply the configuration during session setup. Remove that argument if your application already configures logging.

## Replace a topic with a subscription

For example, a plugin might have counted completions by forwarding a message from a worker hook to a registered handler.

```python
# Previous API
@hook_impl
def after_node_execute(self, reporter):
    reporter.report("finished", {})

def register_event_handlers(self, registry):
    registry.register("finished", self.count)
```

Delete both methods and subscribe to `completed` on the coordinator. A plugin that only counts events can also drop its worker component and serialization methods.

```pycon
>>> from daglite import session, task
>>> from daglite.plugins import TaskEvent, event
>>> class Completions:
...     def __init__(self):
...         self.count = 0
...
...     @event.task
...     def record(self, event: TaskEvent) -> None:
...         if event.phase == "completed":
...             self.count += 1
...
>>> @task
... def square(value):
...     return value * value
...
>>> plugin = Completions()
>>> with session(plugins=plugin):
...     result = square(3)
>>> result, plugin.count
(9, 1)

```

Read the counter after session exit or in `@hook.after_session_end`, once accepted notifications have drained. Delivery is [best effort](creating.md#delivery-and-shutdown). Use the task result to confirm success. A cache hit has its own `cache_hit` phase.

For the six former `daglite-logging-node-*` topics, use the [topic-to-phase table](built-in.md#migrating-logging-topics). For ordinary worker logs, replace the `daglite.logging` topic with a standard Python logging handler on the coordinator. Sessions forward process logs automatically.

## Keep hooks that need live objects

Keep a task hook if it needs the actual result, exception, or cache value, or if it can prevent execution. See the [hook arguments](creating.md#participate-in-execution) and [worker setup](creating.md#supply-task-hooks). You can keep `@hook_impl` and the original method name, or apply a named decorator to a method of your choice.

| Method under `@hook_impl` | Named decorator |
| --- | --- |
| `before_session_start` | `@hook.before_session_start` |
| `after_session_end` | `@hook.after_session_end` |
| `before_node_execute` | `@hook.before_task` |
| `after_node_execute` | `@hook.after_task` |
| `on_node_error` | `@hook.on_task_error` |
| `before_node_retry` | `@hook.before_retry` |
| `after_node_retry` | `@hook.after_retry` |
| `on_cache_hit` | `@hook.on_cache_hit` |
| `node_iteration` | `@hook.on_task_yield` |

Remove `reporter` even if it has a default. Named decorators check the signature when Python defines the class. Daglite checks `@hook_impl` signatures and rejects `register_event_handlers` when it registers a plugin or worker component.

## Remove direct publication

Remove imports from `daglite.plugins.events` and `daglite.plugins.reporters`, including `EventRegistry`, `PluginEvent` and the reporter classes. The `EventHandlerPlugin` protocol and the session's `event_reporter` and `event_processor` attributes are gone.

Keep application-specific messages in your own application. Daglite defines two event families, `@event.task` and `@event.catalog`. The catalog decorator is available now. Automatic catalog notifications will arrive in a later change.
