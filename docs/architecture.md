# Daglite architecture

Daglite runs typed Python workflows eagerly. A direct task call executes in the caller's context and returns a value, coroutine, or iterator according to the wrapped function. Python controls branching, iteration, and data flow. Applications submit work to a backend when they want concurrency and save results through a catalog when they want durable output.

This document describes how Daglite and its catalog fit together and outlines the planned parallel execution tools. See [design decisions](design-decisions.md) for the rationale and the [migration plan](migration-plan.md) for the order of changes.

## Package boundaries

```mermaid
flowchart LR
    App["Application code"] --> Runtime["Tasks, workflows, and sessions"]
    App --> Parallel["Parallel API and backends"]
    App --> Catalog["Catalog"]
    App --> Handler["SessionLogHandler"]
    Handler --> Transport
    Runtime --> Cache["Computational cache"]
    Runtime --> Parallel
    Runtime --> Hooks["Synchronous Pluggy hooks"]
    Runtime --> Transport["Session transport"]
    Parallel --> Transport
    Transport --> Coordinator["Session coordinator"]
    Coordinator --> Output["Lifecycle and application logs"]
    Coordinator --> Events["Subscriber queue"]
    Events --> Plugins["Plugin callbacks"]
    Catalog --> Adapters["Validation and format adapters"]
```

| Component | Responsibility |
| --- | --- |
| Tasks, workflows, and sessions | Tasks instrument calls and may cache results. Workflows provide typed entry points. Sessions own backends, plugin placement, and event delivery. |
| Parallel API and backends | Submit plain callables and tasks, transport inputs and outputs, and manage concurrency. The submission and scheduling code is useful outside a workflow. |
| Catalog | Declare, load, validate, and explicitly persist application data. Catalogs work without an active session. |
| Validation and format adapters | Bind field annotations and formats to specific libraries without requiring the workflow runtime. |
| Events and hooks | Events carry notifications. Synchronous Pluggy hooks run where a caller explicitly allows a plugin to affect behavior. |
| Python logging | Applications configure standard Python handlers. Daglite supplies task context, optional lifecycle logging, and process worker forwarding. |
| Cache | Store disposable results of computations independently of application data. |

Two independently installable distributions share a `uv` workspace and lockfile. Both support Python 3.11 and later and ship a `py.typed` marker.

- `daglite` owns execution, the CLI, plugins, logging, and caching. It can run a workflow without the catalog or Pydantic.
- `daglite-catalog` supplies `daglite.catalog` and owns fields, persistence, formats, and validation. It requires Pydantic v2 for field validation and works without the workflow runtime. Pandera, pandas, and Polars are optional.

The `daglite[catalog]` extra installs both distributions. Each wheel owns a distinct set of files under `daglite/`. A standalone catalog install uses Python's implicit namespace package. When installed together, the workflow package's `daglite/__init__.py` calls `pkgutil.extend_path` so Python can also find the catalog in a separate editable source tree. The same imports work in both setups. See [Installation](getting-started/installation.md).

## Catalogs and persistence

Catalogs support typed fields, lazy loading, nested and folder catalogs, custom readers and writers, `FileFormat`, read and write modes, cross-field validation, `PartitionMap`, template-based partition identities, and `save_to()`. Support path-based I/O and Windows path handling. Validate selected values before writing. If a later write fails, report which writes already succeeded.

The usual workflow receives task results on the coordinator, assigns them to a catalog, and saves explicitly. This gives a caller the same persistence path whether the result was computed or read from cache. A worker can own a catalog for explicitly assigned, disjoint output partitions on shared storage. The caller is responsible for allocating those destinations and handling retries. Tasks and backends have no implicit dataset writer.

Add targeted field and partition persistence after the port. Releasing a persisted value should preserve its partition identity and avoid silently discarding dirty data. Define what release means for a write-only partition, where a reader is unavailable. Keep write selection, validation dependencies, and export behavior separate from eviction. Catalogs may expose local lifecycle callbacks at the read and write boundaries. Runtime integration can adapt those callbacks into events.

## Execution and lifecycles

Retain the Future-based backend contract and the inline, thread, and standard-library process backends. Futures stay at the submission boundary. Backend adapters own serialization and document which callables and values they accept. Direct calls stay eager even when a task has a submission preference.

Use one bounded submission engine for ordered and unordered result iteration, with a separate async entry point for event-loop concurrency. The sync selection order is an explicit override, a task preference, then the session or standalone default. A nested call without an explicit override defaults to inline, and submission that would wait on the same saturated pool must fail clearly. Carry the actual backend, session ID, parent task ID, and map index across a submission. Keep the stable task name distinct from its invocation display label.

Use a portable spawn baseline for process execution, with an explicit multiprocessing context where supported. Define stop and wait guarantees by backend. Cancelling queued work, ceasing to wait, and stopping work already running are distinct operations. A partially consumed stream should close its producer and release resources. Task context belongs to the work that resumes the generator and should be restored before yielding back to the caller.

A workflow reuses an enclosing session by default. An explicit isolated session owns its own resources. Session options should be supplied separately from wrapped function arguments. Cleanup must cover partial initialization, cancellation, hook failure, and failure of another resource to stop. Track computation, persistence, and observation separately so an observer cannot trigger a retry of a successful computation.

## Events, hooks, and logging

Start with `_coordinator.py` to see where a message goes. The session owns startup and shutdown. A backend returns results through futures. A task can finish before its lifecycle records reach the file or its subscribers run.

| Component | Responsibility |
| --- | --- |
| `tasks/_execution.py` | Run synchronous hooks at the execution site and publish a snapshot at each transition. |
| `_transport.py` | Accept local notifications and process messages in order and drain them during shutdown. |
| `_coordinator.py` | Route each accepted record to its destination. Render lifecycle messages in their original position in the stream. |
| `logging/_handlers.py` and `logging/_receiver.py` | Capture task context at emission and replay worker logs through the coordinator's named loggers. |
| `plugins/_events.py` and `plugins/_dispatcher.py` | Define the snapshots and dispatch them to registered subscribers through Pluggy. |

### Follow one result

In the [ordered logging example](api-reference/logging.md#ordered-session-logs), the caller maps `double` over `[3]`. Suppose the task runs in a process and a plugin pauses on `started`.

```mermaid
sequenceDiagram
    participant Task as Worker
    participant Q as Session queue
    participant App as Caller
    participant Logs as DagliteLogs
    participant Events as DagliteEvents
    Task->>Q: started
    Task->>Q: Computing 3
    Task->>Q: completed
    Task-->>App: Future returns 6
    App->>Q: Received 6
    Q->>Logs: started
    Logs--)Events: started
    Note over Events: Subscriber pauses
    Logs->>Logs: Write task start
    Q->>Logs: Computing 3
    Q->>Logs: completed
    Logs--)Events: completed
    Logs->>Logs: Write task completion
    Q->>Logs: Received 6
```

This is one possible schedule. The writer can also begin immediately. Either way, the worker submits its completion before returning the value, and the caller queues `Received 6` after obtaining it. Those two facts determine their order in the file. Independent tasks can interleave.

The `DagliteLogs` thread renders task transitions for lifecycle logging plugins and writes ordinary records. A session with other event subscribers starts a second thread, `DagliteEvents`, to call them in registration order. A paused subscriber can delay other subscribers. A slow destination can delay reading later messages. Neither thread must finish before the caller gets the result.

On graceful exit, the session closes submissions, joins producers, drains the ordered stream, drains subscribers and calls the final session hooks. See [delivery and shutdown](plugins/creating.md#delivery-and-shutdown) for failure behavior.

## Computational cache

Start with a cache-specific interface and a filesystem store. Publish a value and its expiry metadata atomically, define concurrent-writer behavior, and report corrupt or incompatible entries as misses. Use versioned keys that distinguish input types and include qualified function identity. Expose explicit versions or input fingerprints for changes the cache cannot infer, such as external files and dependency versions.

Worker reconstruction must preserve a custom store's behavior or fail clearly. Pickle-based stores are for trusted local cache locations. A cold cache is a supported upgrade path.

Joblib batching, memmapping, typed artifact references, and distributed transports are follow-up work. An optional Loky adapter needs a demonstrated benefit and the same conformance checks as other backends. Geospatial and network algorithms stay outside Daglite.
