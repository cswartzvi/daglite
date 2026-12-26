# Design decisions

These decisions guide the [target architecture](architecture.md) and [migration plan](migration-plan.md). The implementation PRs can settle signatures and wire formats against the acceptance checks in the plan.

## Keep eager calls and explicit submission

The eager API in Daglite `0.9.0b6` is the starting point. Ordinary Python makes control flow and values visible to callers and type checkers. Retain the Future-based backend interface so scheduling, cancellation of queued work, and result collection have a common contract.

Share a bounded scheduler across the sync parallel APIs. Keep event-loop concurrency separate from process and thread submission. Start with inline, thread, and standard-library process backends. Evaluate Loky after the common contract works across platforms. A separate batch engine would be justified by measurable gains from batching or memmapping.

## Put durable writes at the catalog boundary

Start with typed catalogs that can read and write through ordinary paths and custom handlers. Define save and export behavior, including how errors report partial success. Targeted persistence and eviction can then build on a tested contract.

The eager beta's worker dataset queue could acknowledge a request before the writer failed. Task-associated saving also skipped the write when a task returned from cache. Explicit catalog saves give the caller a place to handle errors and let the same workflow persist a cached result. The coordinator is the default owner. Workers can persist disjoint partitions when the application can guarantee their ownership.

## Ship the catalog independently

Catalogs already have their own context, validation, and standard Python logging. Keeping the catalog and its data integrations in `packages/daglite-catalog` lets a script read and validate files without installing the workflow runtime. Both distributions depend directly on `fsspec`, which supports catalog partitions and the workflow cache.

Keep `daglite` at the workspace root so existing checkouts, editable installs, and CLI builds keep their entry point. The two packages share development tools and a lockfile. Each builds its own wheel and can be versioned separately. The only dependency between them is optional and points from Daglite's extras to the catalog. A plugin registration step would add setup to ordinary Python use without helping the workflow runtime, which already accepts catalog values as task inputs.

Keep one import path for each module. The catalog wheel supplies `daglite.catalog` and `daglite.integrations` and leaves `daglite/__init__.py` to the workflow wheel. This keeps existing imports and logger names stable and lets either distribution be uninstalled without removing files owned by the other.

## Require Pydantic for users of the catalog

`daglite-catalog` requires `pydantic>=2.12,<3`. A base Daglite install can run workflows, tasks, and parallel work without it. Users who previously installed Pydantic manually alongside Daglite need to install `daglite[catalog]` to get the catalog modules.

Use Pydantic for annotation-based parsing and coercion, strict revalidation, and `Annotated` Pandera schemas. A single validation engine gives catalogs consistent behavior across environments. There is no runtime setting, discovery mechanism, or silent fallback. If a second engine becomes useful, make the choice explicit and define its behavior before introducing it.

## Separate notification, policy, and logging

One consumer dispatches notification events to coordinator plugins. That lets stateful handlers rely on serialized dispatch and gives shutdown a point at which it can confirm handler completion. Let synchronous hooks control policy where their contract allows it. Run observability outside task retry decisions.

Send worker logs and task events through the same FIFO queue for each process backend. This keeps a worker's accepted progress logs between its task start and completion events. Let reporting queues grow during bursts so producers can finish even when a subscriber is waiting for a result. Sustained overload can exhaust memory. Install forwarding at worker startup and keep handlers and formatting under coordinator control.

Applications register each plugin once. Plugin authors supply a task-side component when they need hooks to run with the task. Rebuild that component under the same registration name in each process, and leave coordinator state with its owner.

## Treat cached results as disposable

A cache key represents a computation and its inputs. A catalog represents application data. Keep the interfaces and on-disk lifecycles separate. Use a new key format and allow cold starts when old entries cannot be reused. Explicit versions and external-input fingerprints cover inputs Python introspection cannot reliably infer.

## Set the Python floor and cut over directly

Use Python 3.11 as the minimum for the consolidated line and backport typing features through `typing_extensions`. Verify the minimum version in CI and state the support change in release notes.

Use the published `0.9.0b6` eager API as the migration baseline. Once the catalog replacement is usable, remove legacy dataset APIs and machinery directly. There is no deprecation release, compatibility shim, or legacy reader. Document the break and show callers where to make explicit writes. Existing data remains in place, and users can use the published beta to read it if needed. The consolidated build will have a new prerelease version.
