# Built-in Plugins

## Worker logging

Use Python's standard `logging.getLogger(__name__)` in your code. Process workers started in a Daglite session forward log records to the coordinator using the event queue. Configure logger levels, formatters, and file handlers on the coordinator. Workers copy the logger levels when the process pool starts so filtered records stay off the queue. The coordinator applies its logging configuration when it receives a record. Forwarded records retain the original logger name, level, source location, process and thread information, and exception text. Custom record fields must be pickle-serializable.

`CentralizedLoggingPlugin(level=...)` sets a minimum level for worker logs. If multiple logging plugins specify a level, the lowest wins. The coordinator replays each record once. Worker forwarding also works with the application's existing Python logging setup.

`LifecycleLoggingPlugin` adds session and task lifecycle messages. By default it sends `daglite.lifecycle` and `daglite.tasks` to the Rich console and `run.log`. The root logger sends warnings and above to the console. Call [`configure_logging()`](../api-reference/logging.md) before constructing the plugin to use the same handlers for application and lifecycle logs. An explicit `config=` dictionary takes precedence and goes through Python's `dictConfig`.
