# Creating Plugins

## Plugin placement

Use `register_plugins(...)` to set defaults for subsequent sessions, or pass `plugins=...` to `session()` or `async_session()` for one session. Plain plugin instances run in the coordinator process, which includes inline and thread-backed task hooks.

Use `PluginRegistration` to give a plugin a stable name. Set `placement="worker"` to run its hooks in process workers. Each process constructs its own instance from `to_config()` and `from_config()` on an importable class. The configuration must be pickle-serializable. Daglite preserves the registration name across that reconstruction, so two instances of the same class can have different configurations. Names must be unique within a session.

```python
from daglite import session
from daglite.plugins import PluginRegistration, register_plugins

register_plugins(PluginRegistration("progress", ProgressPlugin()))

with session(
    backend="process",
    plugins=[PluginRegistration("audit", AuditPlugin(), placement="worker")],
):
    ...
```

Here, `ProgressPlugin` owns the progress state and subscribes to coordinator events. `AuditPlugin` implements the configuration methods and can publish notifications from its process worker hooks.

## Event handlers

Use `register_event_handlers(registry)` to register coordinator callbacks. A task hook can call its `reporter.report(event_type, data)` to publish a notification. One coordinator thread runs these callbacks for inline, thread, and process producers. Events from an individual producer retain publication order. Events from separate producers can interleave.

Publishing queues the event and lets the producer continue. Session shutdown closes backend submissions, stops the workers, and waits for accepted handlers to finish before calling `after_session_end`. An async session keeps the event loop running while it waits and finishes cleanup before propagating cancellation. Use a synchronous hook when a caller needs a decision before continuing.

The coordinator queue and each process backend's event queue hold up to 1,024 pending events. If a queue is full, Daglite logs the drop and discards the incoming notification. Process transport diagnostics are logged locally on the worker. A handler exception is logged and other handlers can continue. Treat payload values as read-only after publishing.

Local process workers send a serialized envelope with an event identifier, schema version, timestamp, process and thread identity, and session and task IDs where available. The process transport uses Python pickle between trusted local processes. An unserializable event is logged at publication. If a worker exits abruptly, events already accepted by the queue remain available for dispatch. An event still in transit may be lost.
