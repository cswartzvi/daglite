# Creating Plugins

<!-- TODO: Implementing custom plugins via pluggy -->

## Event handlers

Use `register_event_handlers(registry)` to register coordinator callbacks. A task hook can call its `reporter.report(event_type, data)` to publish a notification. One coordinator thread runs these callbacks for inline, thread, and process producers. Events from an individual producer retain publication order. Events from separate producers can interleave.

Publishing queues the event and lets the producer continue. Session shutdown closes backend submissions, stops the workers, and waits for accepted handlers to finish before calling `after_session_end`. An async session keeps the event loop running while it waits and finishes cleanup before propagating cancellation. Use a synchronous hook when a caller needs a decision before continuing.

The coordinator queue and each process backend's event queue hold up to 1,024 pending events. If a queue is full, Daglite logs the drop and discards the incoming notification. Process transport diagnostics are logged locally on the worker. A handler exception is logged and other handlers can continue. Treat payload values as read-only after publishing.

Local process workers send a serialized envelope with an event identifier, schema version, timestamp, process and thread identity, and session and task IDs where available. The process transport uses Python pickle between trusted local processes. An unserializable event is logged at publication. If a worker exits abruptly, events already accepted by the queue remain available for dispatch. An event still in transit may be lost.
