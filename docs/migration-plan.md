# Migration plan

Start from the `0.9.0b6` eager API and land the work in focused PRs on the path to the [target architecture](architecture.md). The [design decisions](design-decisions.md) explain the catalog extra, the Python 3.11 minimum, and the direct cutover from legacy datasets.

The Phase 0 baseline uses Daglite main at `002c01d`. On macOS arm64, Daglite had 664 passing checks and 100% measured coverage with branch measurement enabled. Its public typing assertions passed with Pyright, mypy, Pyrefly, and ty, while wider checker runs exposed diagnostics outside that contract. Use this baseline to identify regressions alongside the new contract tests below.

## Implementation PRs

### 1. Baseline and lifecycle fixes

- [x] Make test, coverage, docs example, and typing commands reproducible in clean environments. Reconcile the lock and record internal typing diagnostics separately from the public contract checks. [PR #95](https://github.com/cswartzvi/daglite/pull/95) · [PR #97](https://github.com/cswartzvi/daglite/pull/97)
- [x] Add failure checks for partial session startup, raising hooks, concurrent starts of the same backend, and failure to stop one of several backends. [PR #96](https://github.com/cswartzvi/daglite/pull/96)
- [x] Fix teardown and backend ownership. Keep completion observers outside the task computation's retry boundary. [PR #96](https://github.com/cswartzvi/daglite/pull/96)
- [x] Run the test matrix through Nox and provide local sessions for testing, type checking, and linting. [PR #112](https://github.com/cswartzvi/daglite/pull/112)

Acceptance: startup and shutdown exceptions leave no active manager or processor behind. Each backend starts once per manager and every acquired resource is offered cleanup. A successful computation runs once when an observer raises.

### 2. Add the catalog and validation

- [x] Confirm redistribution rights and attribution for source, tests, and examples before porting them.
- [x] Add the catalog, partitions, formats, and relevant tests. Cover Pydantic and Pandera validation with Pandas and Polars in tests and examples. [PR #97](https://github.com/cswartzvi/daglite/pull/97)
- [x] Add the `catalog` extra and keep dataframe libraries in opt-in integrations. Port useful path-based formats as readers and writers. [PR #97](https://github.com/cswartzvi/daglite/pull/97)

Catalog and validation tests must pass without a session, including lazy I/O, cross-field validation, nested catalogs, partial saves, write-only outputs, exports, and partition identity on Windows paths. A clean workflow install runs without Pydantic. The standalone `daglite-catalog` wheel works without the workflow distribution. Verify that `daglite.catalog` imports work in both standalone and combined installations, including editable installs.

### 3. Remove the legacy dataset runtime

Depends on the catalog acceptance checks in PR 2.

- [x] Replace documentation and examples that save implicitly or call `save_dataset()` and `load_dataset()`. [PR #98](https://github.com/cswartzvi/daglite/pull/98)
- [x] Remove the store, format registry and entry points, reporters, processor, save requests, worker queues, hooks, task options, session settings, environment setting, and associated resolver logic. [PR #98](https://github.com/cswartzvi/daglite/pull/98)
- [x] Document direct replacements and the behavior change in the [migration guide](user-guide/migrating-datasets.md). Remove the unsupported remote dataset reporter with the rest of this path. [PR #98](https://github.com/cswartzvi/daglite/pull/98)

Acceptance: an end-to-end workflow saves explicitly after both a computation and a cache hit. A failed catalog write reaches the caller. Runs using only tasks and backends have no hidden persistence or dataset queue. Existing output files are left in place.

### 4. Events, plugin placement, and worker logging

- [x] Dispatch inline, thread, and process events on one coordinator thread. Define the event envelope, serialization, overflow handling, and graceful draining, including async shutdown. [PR #99](https://github.com/cswartzvi/daglite/pull/99)
- [x] Register plugin instances once. Let plugin authors supply task-side hooks, preserve registration names when rebuilding components in process workers, and report invalid components before running tasks. [PR #100](https://github.com/cswartzvi/daglite/pull/100)
- [x] Install standard log forwarding at process worker startup. Replay records through the coordinator's logging configuration. [PR #100](https://github.com/cswartzvi/daglite/pull/100)
- [x] Add task fields to standard Python log records across inline, thread, and process execution. Preserve explicit fields and forwarded metadata. Render bracketed task names literally in the bundled console. [PR #101](https://github.com/cswartzvi/daglite/pull/101)

Acceptance: a slow handler, high message volume, an invalid payload, and a worker exit have defined outcomes. Graceful teardown waits for accepted handlers before final reporting. The same registration supplies task hooks across inline, thread, and process execution. A worker with a misconfigured component reports the plugin name before running its task. Standard and third-party logger records arrive with original metadata and exception text. Coordinator file handlers receive a single copy.

#### Plugin PR 0 — plan the migration

- [x] Schedule the plugin changes before the parallel work in sections 5 and 6. Keep the existing queue, process transport and shutdown behavior as the baseline.

Daglite defines the lifecycle operations. Plugins use synchronous hooks to participate at the call site and typed events to observe them on the coordinator. Both use Pluggy. Keep the two event families fixed and leave application-specific hooks to applications.

#### Plugin PR 1 — decorators and dispatch ([#105](https://github.com/cswartzvi/daglite/pull/105))

- [x] Expose `hook` and `event` from `daglite.plugins`. Build separate Pluggy namespaces from the same named plugin registrations. Preserve `@hook_impl` and the current event registry during migration.
- [x] Map the session hooks to `before_session_start` and `after_session_end`. Map the task hooks to `before_task`, `after_task`, `on_task_error`, `before_retry`, `after_retry`, `on_cache_hit` and `on_task_yield`. Preserve argument subsets, worker reconstruction and hook tracing.
- [x] Route `@event.task` and `@event.catalog` on the coordinator thread. Validate synchronous signatures and reject duplicate subscriptions to one family on a plugin. Test dispatch with injected records before adding runtime producers.

With subscribers A, B and C registered in that order, C still runs when B raises. A failing synchronous hook reaches the caller. Coordinator-only state stays out of process worker configuration.

#### Plugin PR 2 — task events and lifecycle logging ([#106](https://github.com/cswartzvi/daglite/pull/106))

- [x] **Independent fix before sign-off.** When `gather_tasks` fails or is cancelled, cancel and await its remaining children before session shutdown. Preserve the original error. Test that sibling cleanup finishes before the final session hook.
- [x] Give each execution transition one runtime producer. Publish immutable `TaskEvent` records for `started`, `retrying`, `retry_finished`, `completed`, `failed`, `cache_hit`, `cancelled` and `closed`. Keep per-item yields local. Track result delivery separately in parallel PR 1.
- [x] Make lifecycle logging a subscriber. Remove its worker component and six logging-specific topics. Keep session hooks and the single receiver for ordinary process logs.

An independent subscriber sees one sequence with zero, one or two lifecycle loggers. Check cache hits, retry ordering, errors, cancellation and early generator close across sync and async execution. Observer failures never repeat a computation.

#### Plugin PR 3 — retire arbitrary event publication ([#107](https://github.com/cswartzvi/daglite/pull/107))

- [x] Connect the processor directly to the typed dispatcher and private log receiver. Remove `EventRegistry`, `register_event_handlers`, public topic publication, the hook `reporter` argument and the unused remote reporter.
- [x] Document the [breaking changes](plugins/migrating.md), map old hook names and logging topics to the new API, and diagnose obsolete plugin signatures at registration.

Retest queue overflow, invalid messages, worker loss, log replay and draining accepted events before final reporting.

#### Plugin PR 3.1 — share transport for worker logs and lifecycle events ([#108](https://github.com/cswartzvi/daglite/pull/108))

- [x] Move serialization, queues and draining into `daglite._transport`. Keep one FIFO queue per process backend for worker logs and events, and one consumer per session.
- [x] Route messages on the coordinator. Keep log capture and replay in the logging package and typed event dispatch in the plugins package. Forward process logs even when there are no task subscribers.
- [x] Verify that worker logs stay between the corresponding task start and completion messages, even during a burst with a blocked subscriber. Test handler failure, failed pool startup and worker loss. Drain accepted messages before final session hooks.
- [x] Isolate `SystemExit` in event subscribers and log replay. If the consumer fails, stop forwarding and report incomplete delivery during cleanup. Attach the worker queue after pool construction so failed startup can return while a callback is running.

[Delivery preserves each producer's send order](plugins/creating.md#delivery-and-shutdown). Different producers can interleave. Local and process queues grow on demand without a fixed message limit. Slow handlers can increase memory use and delay shutdown.

#### Plugin PR 3.2 — validate cached catalog values before writing

- [x] Keep normalization on read and assignment. Reject cached field and partition values that still need coercion or filtering, preserving the original object for correction and retry.
- [x] Check that failed validation prevents all selected writes and that rechecking a Polars lazy frame leaves its rows unevaluated.

#### Plugin PR 3.3 — ordered session logging and observer isolation

- [x] Move notification routing into the session coordinator. Separate event definitions from dispatch and log capture from replay.
- [x] Order task transitions, forwarded worker logs and participating application handlers in one session stream. Verify the caller's receipt follows task completion for inline, thread, process, mixed and async execution.
- [x] Run ordinary event subscribers independently of the log writer. Drain both before final session hooks. Exercise blocked callbacks and recovery after an IPC failure.
- [x] Make logging configuration explicit while retaining the CLI preset. Document [handler setup](api-reference/logging.md#ordered-session-logs) and [one result's path](architecture.md#follow-one-result).

Leave progress and console presentation to reporting work after Parallel PR 1 establishes authoritative result tracking.

#### Plugin PR 4 — standalone catalog instrumentation

Build on the catalog validation checks in plugin PR 3.2.

- [ ] Use private callbacks around actual discovery, reads and writes. Time discovery from before listing or globbing. Preserve field and partition identity, partial saves and original errors. Keep the catalog independent of tasks, sessions and backends.
- [ ] Isolate standalone logging from the I/O result. Check that a broken log handler cannot repeat a successful append, cached reads emit nothing and failed preflight emits no writes.

#### Plugin PR 5 — catalog events in sessions

Depends on plugin PRs 3 and 4.

- [ ] Bind the catalog callbacks at I/O time. Publish one `CatalogEvent` per transition using actions `discover`, `read` and `write` and phases `started`, `completed` and `failed`. Include an operation ID, duration on completion or failure and available task and session identity.
- [ ] Test lazy reads across sessions, discovery failure, partition exports and worker execution. Verify that `log=False` leaves other subscribers active, observers cannot trigger a second write, and the base plugin API imports without the catalog extra.

### 5. Backend contracts and process serialization

#### Parallel PR 1 — submission, task context and delivery

- [ ] Keep `start`, `submit`, `stop` and standard futures. Add a typed `submit_task(fn, /, *args, **kwargs)` that forwards all function keywords. Apply task backend preferences only to explicit sync submissions. Direct calls stay eager.
- [ ] Allocate an invocation ID at dispatch. Carry the session, parent, actual backend, item index within the stage, stable task name and display label across the worker boundary. Give nested calls fresh IDs.
- [ ] Restore caller context before each sync or async generator yield and re-enter task context on resume and close.
- [ ] Keep retries, cache lookup and execution hooks with the worker. Have the coordinator record submission, delivery and cancellation by invocation ID, even for ignored futures. Drive progress from these outcomes independently of the event queue. Consider a relay future only if coordinator approval must precede result availability.
- [ ] Add a shared inline, thread and process conformance suite. Serialize at the process boundary and remove synthetic module registration. Document pool ownership, start methods and cancellation guarantees. Resolve backend aliases before pool lookup. Default nested submissions to inline and reject unsafe re-entry into the same pool.

**Acceptance checks**

- Spawn runs decorated and plain functions without changing their identity. Test Windows and macOS spawn and supported Linux contexts. Unsupported inputs fail clearly. A nested call cannot deadlock a single-worker pool.
- Distinguish a cache hit, cancellation before execution, a task error, a result that fails serialization and a lost worker. Verify session recovery. A blocked coordinator observer or dropped notification leaves result delivery and counts intact.
- Logs between generator yields and after early exit carry the caller's context. Worker logs and hooks agree on the invocation and actual backend.

### 6. Parallel APIs and task lifecycle

#### Parallel PR 2 — bounded, composable iterators

- [ ] Add `stream_tasks(fn, inputs)` as a lazy iterator with optional context management. Support multiple inputs and constant keywords. Keep typed call capture optional. Start work on first pull. Yield one result per invocation.
- [ ] Drive directly linked stages from the final consumer. Return eligible output before refilling. Move ready values into available downstream slots. Use a separate completion queue to wake the caller when any stage finishes. Workers receive values and never pull upstream iterators.
- [ ] Bound each stage with `max_in_flight`. Count queued, running and completed results until handoff. Default to input order per stage, offer completion order and document when errors surface. Specify single-consumer ownership and the limits of blocking Python sources.
- [ ] Keep a bare `break` resumable. On exhaustion, failure, explicit close or context exit, close the owned chain, release buffered results and attempt to cancel queued work. Running jobs may finish. Leave borrowed session pools usable and close standalone resources.

**Acceptance checks**

- Chain a four-slot thread reader into a two-slot process stage. At most six inputs are outstanding, including results held behind a slow first item. Pausing the consumer stops new reads.
- Hold the second read until the caller receives the first output. The first output must still arrive. Separately, run a chain of ordinary transforms on a shared single-worker pool. Closing one chain leaves another usable.

#### Parallel PR 3 — async iteration and eager helpers

- [ ] Add `astream_tasks` with the same ordering and admission rules. Use `asyncio.create_task` within the window for coroutines. Offload blocking functions explicitly to threads or processes. Retain the underlying future when bridging to the loop so cancelling a wait does not imply a running job stopped.
- [ ] Cancel and await owned children on `aclose()` or async context exit. At session exit, close remaining streams, join workers and completion callbacks, drain accepted events, then run final hooks.
- [ ] Share bounded scheduling with `map_tasks` and `gather_tasks`. Preserve ordered lists, empty inputs, shortest-input truncation and per-call generator collection. Document that strict length checks can fail after work begins. Remove the ignored async backend argument at cutover.
- [ ] Keep workflow settings separate from function arguments. Define nested session ownership and terminal outcomes. Remove misleading timeout options until guarantees are defined.

**Acceptance checks**

- Cancelling a mixed async and process chain restores context, leaves no owned asyncio tasks running and accounts for work that finishes later. A slow event handler can delay shutdown without stalling result delivery.
- Exercise valid and invalid public calls with the supported type checkers. Keep workflow signatures intact. Teach ordered lists first, then streaming loops and independent submissions. Show `asyncio.TaskGroup` inside `async_session` for a few independent coroutines.

#### Optional backend follow-up

- [ ] Evaluate Loky in a separate PR if the conformance suite or workload measurements justify it.

### 7. Cache and incremental catalog writes

Use separate PRs for these two workstreams.

- [ ] Add the cache-specific store contract, atomic filesystem publication, type-tagged versioned keys, explicit fingerprints, TTL behavior, corruption recovery, and worker configuration.
- [ ] Add targeted field or partition persistence and release. Distinguish unpersisted changes from evictable values and retain partition identities after eviction.

Acceptance: concurrent cache readers see complete entries and custom stores reconstruct correctly or fail explicitly. Old cache entries have a documented cold-start path. A batch-processing example validates, persists, and releases one partition at a time. Failed writes leave affected values available for diagnosis or retry.

### 8. Release readiness

- [ ] Run platform checks alongside the work above and verify the final build on Linux, Windows, and macOS, including Python 3.11 and a current supported Python. Include free-threaded execution where practical.
- [ ] Validate base and optional wheels, offline installation from a prepared wheelhouse, supported type checkers, and runnable ETL, Monte Carlo, and batch-processing examples.
- [ ] Update the package description for eager execution, confirm licensing, review release automation, and write release notes and the migration guide.
- [ ] Prepare a new prerelease version. Publishing requires separate approval.

## Public API changes to call out

| From the eager beta | Consolidated behavior |
| --- | --- |
| `load_dataset()`, `save_dataset()`, task dataset options, session `dataset_store`, and `DAGLITE_DATASET_STORE` | Load and save through a catalog, with explicit paths, selection, and error handling. |
| Custom dataset classes, stores, drivers, format entry points, and dataset hooks | Use catalog readers and writers, format adapters, and catalog lifecycle callbacks. Move computational cache extensions to the cache store contract. |
| Hook reporters and `register_event_handlers()` | Use `@hook` methods for local decisions and `@event.task` or `@event.catalog` for coordinator observations. Application-defined topics will have no direct replacement. |
| Dataset path templates and task name templates | Use catalog path templates for persistence and keep task display labels distinct from the stable task name. |
| `daglite.logging.get_logger()` | Use `logging.getLogger(__name__)`. Add `TaskContextFilter()` to application handlers that need task fields. Use the `daglite.tasks` logger for the bundled task output in the CLI. |
| Ignored `gather_tasks(backend=...)`, `@task(timeout=...)`, and `max_timeout_workers` | Use event-loop concurrency for async gathering. Expose deadline or cancellation options only with documented guarantees. |
| Python 3.10 and existing cache directories | Upgrade to Python 3.11 or later for the consolidated line. Plan for cold caches when upgrading. |

Release notes target `0.9.0b6` callers. Users of the older lazy API can refer to the eager beta as the intermediate migration reference. There is no deprecation cycle or legacy dataset reader in the consolidated package.
