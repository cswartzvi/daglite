# Built-in Plugins

## Worker logging

Use Python's standard `logging.getLogger(__name__)` in your code. Process workers started in a Daglite session forward log records to the coordinator using the event queue. Configure logger levels, formatters, and file handlers on the coordinator. Workers copy the logger levels when the process pool starts so filtered records stay off the queue. The coordinator applies its logging configuration when it receives a record. Forwarded records retain the original logger name, level, source location, process and thread information, and exception text. Custom record fields must be pickle-serializable.

`CentralizedLoggingPlugin(level=...)` sets a minimum level for worker logs. If multiple logging plugins specify a level, the lowest wins. The coordinator replays each record once. Worker forwarding also works with the application's existing Python logging setup.

## Lifecycle logging

`LifecycleLoggingPlugin` logs session boundaries through synchronous hooks and receives [task events](creating.md#observe-lifecycle-events) on the coordinator. Each instance receives one copy of each delivered transition. Adding a second logger leaves the number of events seen by other subscribers unchanged. The logger needs no worker component.

By default it sends `daglite.lifecycle` and `daglite.tasks` to the Rich console and `run.log`. The root logger sends warnings and above to the console. Pass a `config=` dictionary to use Python’s `dictConfig` with your own handlers. Add [`TaskContextFilter`](../api-reference/logging.md#task-fields) to handlers that need task fields.

### Migrating logging topics

Replace handlers for the six former topics with a single `@event.task` method. Select messages using `event.phase`.

| Former topic | Phase |
| --- | --- |
| `daglite-logging-node-start` | `started` |
| `daglite-logging-node-complete` | `completed` |
| `daglite-logging-node-fail` | `failed` |
| `daglite-logging-node-retry` | `retrying` |
| `daglite-logging-node-retry-result` | `retry_finished` |
| `daglite-logging-node-cache-hit` | `cache_hit` |

The logger also reports `cancelled` and `closed`. Lifecycle messages use the exception type and failure stage and omit raw error text and cache keys. Ordinary Python log records still carry their original messages and exception information.
