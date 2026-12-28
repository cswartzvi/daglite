# Built-in Plugins

## Worker logging

Use Python's standard `logging.getLogger(__name__)`. Inline and thread-backed tasks use your existing logging setup. In a session, process workers automatically forward records to the coordinator through the [same queue as task events](creating.md#delivery-and-shutdown), even without a plugin.

Configure logger levels, formatters and handlers on the coordinator. Workers copy the logger levels when the pool starts so filtered records stay off the queue. Forwarded records retain the original logger name, level, source location, process and thread information, and exception text. Custom record fields must be pickle-serializable.

`CentralizedLoggingPlugin(level=...)` sets a minimum level for worker logs. If multiple logging plugins specify a level, the lowest wins. The coordinator replays each record once.

## Lifecycle logging

`LifecycleLoggingPlugin` logs session boundaries through synchronous hooks and receives [task events](creating.md#observe-lifecycle-events) on the coordinator. Each instance applies its own minimum level to lifecycle messages. The logger and handler levels also apply. Task records retain the time of the transition even if delivery takes longer.

The CLI installs the plugin and bundled logging preset unless you already registered a lifecycle logger. The preset routes `daglite.lifecycle` and `daglite.tasks` to the Rich console and rotating `run.log`. The root logger sends warnings and above to the console.

In a Python application, [configure your own handler](../api-reference/logging.md#ordered-session-logs) or call `daglite.logging.configure_logging()` once at startup to use the CLI preset. Pass `LifecycleLoggingPlugin()` to the session to include lifecycle messages.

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
