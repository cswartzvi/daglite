# Creating Plugins

## Register plugins

Use `register_plugins(...)` to set defaults for subsequent sessions, or pass `plugins=...` to `session()` or `async_session()` for one session. Register each plugin instance once. Daglite keeps the registered instance for session hooks and coordinator event handlers.

Daglite generates distinct names for unnamed instances. Use keyword names with `register_plugins()` or a mapping with `session(plugins=...)` when names are useful in diagnostics.

```python
from daglite import session
from daglite.plugins import register_plugins

register_plugins(ProgressPlugin())
with session(backend="process", plugins=AuditPlugin()):
    ...
```

## Supply task hooks

A plugin author implements `create_worker_plugin()` when the plugin needs hooks to run with a task. The method returns the component that implements those hooks. Inline and thread-backed tasks use that component from the session, and each process worker reconstructs its own instance under the same registration name.

For process execution, the component class must be importable and implement `to_config()` and `from_config()` with a pickle-serializable configuration. A plugin that defines task hooks directly can use them for inline or thread-backed tasks. Daglite names the plugin if its task-side component is missing or invalid. If reconstruction fails in a worker, that worker returns the named error before it executes the task body.

In the example, `ProgressPlugin` keeps its state on the coordinator. `AuditPlugin` supplies the component that publishes audit notifications from task hooks. The application uses the same registration when switching backends.

## Event handlers

Use `register_event_handlers(registry)` to register coordinator callbacks. A task hook can call its `reporter.report(event_type, data)` to publish a notification. One coordinator thread runs these callbacks for inline, thread, and process producers. Events from an individual producer retain publication order. Events from separate producers can interleave.

Publishing queues the event and lets the producer continue. Session shutdown closes backend submissions, stops the workers, and waits for accepted handlers to finish before calling `after_session_end`. An async session keeps the event loop running while it waits and finishes cleanup before propagating cancellation. Use a synchronous hook when a caller needs a decision before continuing.

The coordinator queue and each process backend's event queue hold up to 1,024 pending events. If a queue is full, Daglite logs the drop and discards the incoming notification. Process transport diagnostics are logged locally on the worker. A handler exception is logged and other handlers can continue. Treat payload values as read-only after publishing.

Local process workers send a serialized envelope with an event identifier, schema version, timestamp, process and thread identity, and session and task IDs where available. The process transport uses Python pickle between trusted local processes. An unserializable event is logged at publication. If a worker exits abruptly, events already accepted by the queue remain available for dispatch. An event still in transit may be lost.
