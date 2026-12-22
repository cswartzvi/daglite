# Migration plan

Start from the `0.9.0b6` eager API and land the work in focused PRs on the path to the [target architecture](architecture.md). The [design decisions](design-decisions.md) explain the catalog extra, the Python 3.11 minimum, and the direct cutover from legacy datasets.

The Phase 0 baseline uses Daglite main at `002c01d`. On macOS arm64, Daglite had 664 passing checks and 100% measured coverage with branch measurement enabled. Its public typing assertions passed with Pyright, mypy, Pyrefly, and ty, while wider checker runs exposed diagnostics outside that contract. Use this baseline to identify regressions alongside the new contract tests below.

## Implementation PRs

### 1. Baseline and lifecycle fixes

- [x] Make test, coverage, docs example, and typing commands reproducible in clean environments. Reconcile the lock and record internal typing diagnostics separately from the public contract checks. [PR #95](https://github.com/cswartzvi/daglite/pull/95) · [PR #97](https://github.com/cswartzvi/daglite/pull/97)
- [x] Add failure checks for partial session startup, raising hooks, concurrent starts of the same backend, and failure to stop one of several backends. [PR #96](https://github.com/cswartzvi/daglite/pull/96)
- [x] Fix teardown and backend ownership. Keep completion observers outside the task computation's retry boundary. [PR #96](https://github.com/cswartzvi/daglite/pull/96)

Acceptance: startup and shutdown exceptions leave no active manager or processor behind. Each backend starts once per manager and every acquired resource is offered cleanup. A successful computation runs once when an observer raises.

### 2. Add the catalog and validation

- [x] Confirm redistribution rights and attribution for source, tests, and examples before porting them.
- [x] Add the catalog, partitions, formats, and relevant tests. Cover Pydantic and Pandera validation with Pandas and Polars in tests and examples. [PR #97](https://github.com/cswartzvi/daglite/pull/97)
- [x] Add the `catalog` extra and keep dataframe libraries in opt-in integrations. Port useful path-based formats as readers and writers. [PR #97](https://github.com/cswartzvi/daglite/pull/97)

Acceptance: catalog and validation tests pass without a session, including lazy I/O, cross-field validation, nested catalogs, partial saves, write-only outputs, exports, and partition identity on Windows paths. A clean base wheel imports and runs without Pydantic. A missing or incompatible Pydantic produces the extra's installation error only when the catalog is imported. An installed compatible version enables catalog use.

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

#### Catalog hooks PR — separate lifecycle events from logging

- [ ] Give each lifecycle transition one producer. Let logging, progress and metrics subscribe independently. Keep synchronous policy hooks at the execution site and route notifications through the existing coordinator.
- [ ] Add local `before_catalog_read`, `after_catalog_read` and `on_catalog_read_error` callbacks and their write equivalents. Identify the field, operation and partition where applicable. Report elapsed time on success or failure and preserve the original error.
- [ ] Wrap the actual reader or writer. Start timing before partition discovery and report discovery separately from each lazy partition read. Reading an already loaded value emits no new read events.
- [ ] Adapt callbacks to session events in the runtime. Keep the catalog usable on its own, without imports of tasks, sessions or backends.

**Acceptance checks**

- With two logging subscribers, each receives one start and one completion for a successful task. A failing observer cannot cause a second computation or write.
- A failed discovery reports its duration and original error. Accessing one partition reads only that partition. A failed write reaches the caller with and without a session.

### 5. Backend contracts and process serialization

- [ ] Add a shared conformance suite for inline, threads, and processes. Replace synthetic module registration with serialization at the process boundary.
- [ ] Carry submission metadata through every backend. Document start methods, nested execution, pool ownership, worker loss, and cancellation capabilities.

Acceptance: spawn runs representative decorated and plain callables without changing their function identity. Unsupported values fail clearly. Nested calls do not hang a saturated pool, metadata identifies the actual execution backend and parent task, and worker failures leave sessions reusable. Cover Windows and macOS spawn and the supported Linux multiprocessing contexts.

### 6. Parallel APIs and task lifecycle

- [ ] Add bounded ordered and unordered iteration, multi-input mapping, constant keyword arguments, and typed captured calls. Keep sync submission and event-loop concurrency explicit. A strict zip mismatch in a stream may be discovered after earlier calls have run.
- [ ] Keep the existing list-returning `map_tasks` and `gather_tasks` behavior available, including input truncation. Remove the ignored async backend argument at the cutover. Apply task backend preferences only to explicit sync submission.
- [ ] Separate stable task names and display labels. Define workflow configuration, nested session ownership, generator closing, and task terminal outcomes. Remove misleading timeout options until their replacement has a defined guarantee.
- [ ] Evaluate Loky in a separate PR if the conformance suite or workload measurements justify it.

Acceptance: large or lazy inputs stay within the in-flight limit even behind a slow first result. Early close and failures cancel queued work and clean up owned resources. Async cancellation and generator finalization restore context. Workflow configuration leaves the wrapped function's signature intact. Public typing checks exercise valid and invalid calls.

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
| Dataset path templates and task name templates | Use catalog path templates for persistence and keep task display labels distinct from the stable task name. |
| `daglite.logging.get_logger()` | Use `logging.getLogger(__name__)`. Add `TaskContextFilter()` to application handlers that need task fields. Use the `daglite.tasks` logger for the bundled task output in the CLI. |
| Ignored `gather_tasks(backend=...)`, `@task(timeout=...)`, and `max_timeout_workers` | Use event-loop concurrency for async gathering. Expose deadline or cancellation options only with documented guarantees. |
| Python 3.10 and existing cache directories | Upgrade to Python 3.11 or later for the consolidated line. Plan for cold caches when upgrading. |

Release notes target `0.9.0b6` callers. Users of the older lazy API can refer to the eager beta as the intermediate migration reference. There is no deprecation cycle or legacy dataset reader in the consolidated package.
