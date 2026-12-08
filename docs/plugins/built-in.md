# Built-in Plugins

## Worker logging

Use Python's standard `logging.getLogger(__name__)` in your code. Process workers started in a Daglite session forward log records to the coordinator using the event queue. Configure logger levels, formatters, and file handlers on the coordinator. Workers copy the logger levels when the process pool starts so filtered records stay off the queue. The coordinator applies its logging configuration when it receives a record. Forwarded records retain the original logger name, level, source location, process and thread information, and exception text. Custom record fields must be pickle-serializable.

`CentralizedLoggingPlugin(level=...)` sets a minimum level for replayed worker logs. `LifecycleLoggingPlugin` also logs session and task lifecycle messages and configures Rich console output and `run.log` by default. Its configuration is applied on the coordinator. Worker logging can also use the coordinator's existing Python logging setup without a logging plugin.

`daglite.logging.get_logger()` adds task context to a standard logger. Ordinary Python loggers in process workers also get task context when they publish a record.
