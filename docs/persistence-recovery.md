# TrustRoute AI — Persistence and Recovery

## 1. Supported persistence model

The tested deployment uses one Controller process and one local file-backed
SQLite database with schema version **1**. In-memory/non-persistent operation
remains supported for development and tests.

```text
DATABASE_URL=sqlite:///C:/path/to/trustroute.db
TRUSTROUTE_TASK_ENCRYPTION_KEY=<base64 32-byte key>
```

When persistence is enabled, the task encryption key is mandatory and must be
stable across restarts. SQLite opens with:

- WAL journal mode for file-backed databases;
- `synchronous=FULL`;
- foreign keys ON;
- 5-second busy timeout;
- one serialized writer connection;
- a sibling `<database>.controller.lock` OS ownership lock held by the active
  Controller.

A second Controller process using the same database is rejected before recovery
mutations. The lock file may remain after a process exits; the OS handle, not the
file's presence, is ownership. Do not delete the lock to bypass an active owner.

No schema migration is implemented. Schema version and columns are verified at
startup; unsupported/corrupt state fails closed.

## 2. Seven schema-v1 tables

### `controller_state`

| Aspect | Contract |
|---|---|
| Purpose | Single authoritative current Controller epoch and previous epoch. |
| Primary identity | `id = 1` singleton row. |
| Fields | `id`, `epoch`, `started_at`, `previous_epoch`. |
| Relationships | Standalone; one row. |
| Write path | Atomic recovery `_advance_controller_epoch` inside recovery transaction. |
| Read path | Recovery snapshot and runtime validation. |
| Recovery behavior | First persistent startup initializes epoch with `previous_epoch=NULL`; later startups rotate exactly once per legitimate startup. |
| Security | Epoch is a UUID; old epochs remain historical only. No secrets. |

### `nodes`

| Aspect | Contract |
|---|---|
| Purpose | Durable Node identity, Trust and Runtime state. |
| Primary identity | `node_id`. |
| Fields | `node_id`, `identity_json`, `trust_json`, `runtime_json`, `runtime_status`, `trust_version`, `registered_at`, `updated_at`, `last_heartbeat_at`. |
| Relationships | Referenced by Tasks/Attempts/Receipts as selected/assigned Worker. |
| Write path | `save_node`, `save_trust` (optimistic version), `save_runtime`. |
| Read path | `NodeRegistry.hydrate/list/get`; recovery validation. |
| Recovery behavior | All Nodes restore **OFFLINE**; old heartbeat timers are not trusted. Trust/identity persist. Workers reconnect and heartbeat in current lifecycle. |
| Security | No shared secret/HMAC material/token is stored. Trust version is authoritative. |

### `tasks`

| Aspect | Contract |
|---|---|
| Purpose | Durable Task request metadata, lifecycle, queue priority, selection and result summary. |
| Primary identity | `task_id`. |
| Fields | `task_id`, encrypted `request_json`, `status`, `task_version`, `priority`, timestamps, `selected_node_id` (FK nodes), `selected_trust_version`, encrypted `result_json`, `error_code`. |
| Relationships | One Task may have historical Attempts/Receipts; selected Node optional. |
| Write path | Atomic Task+Queue submission; conditional lifecycle transitions; final result transaction. |
| Read path | Recovery snapshot, TaskRegistry hydration, admin Task API, historical queries. |
| Recovery behavior | Only safe QUEUED Tasks restore. FILTERING/SCHEDULED/RUNNING or QUEUED-with-execution-evidence are failed with `controller_restart_execution_state_unknown`; never retried. Terminal Tasks preserve result/version. |
| Security | Request/result JSON are AES-256-GCM envelopes bound to Task ID/type/purpose. Responses do not echo payload content. |

### `queue_entries`

| Aspect | Contract |
|---|---|
| Purpose | Safe pending queue order. |
| Primary identity | `task_id` (FK tasks, cascade). |
| Fields | `task_id`, `priority`, unique `sequence`, `enqueued_at`. |
| Relationships | One entry per queued Task. |
| Write path | Submitted in the same transaction as the Task; removed with claim/cancel/terminal transition. |
| Read path | Recovery snapshot / queue restore. |
| Recovery behavior | Only entries proven safe for a QUEUED Task are restored with original priority/sequence. Orphans/stale/terminal entries fail integrity validation. |
| Security | No payload; order is deterministic by priority DESC, sequence ASC. |

### `attempts`

| Aspect | Contract |
|---|---|
| Purpose | Durable execution assignment/attempt lifecycle. |
| Primary identity | `attempt_id` (UUID). |
| Fields | `attempt_id`, `task_id` (FK), `worker_id` (FK nodes), `controller_epoch`, `selected_trust_version`, `status`, `created_at`, `started_at`, `finished_at`, `expires_at`, `result_digest`. |
| Relationships | Latest Attempt per Task for current lifecycle; all historical Attempts remain in a separate historical index. |
| Write path | Atomic scheduling transaction (Task SCHEDULED + Attempt OFFERED), Start transaction OFFERED → RUNNING, Result/close/expiry transaction. |
| Read path | Current AttemptRegistry, historical Attempt index, admin attempt API. |
| Recovery behavior | Active Attempts are closed `CANCELLED`; Tasks fail with restart code. Historical Attempt identity/Worker/selection/epoch is preserved. Historical Attempts never re-enter current Offer/expiry/Start/Result indexes. |
| Security | No payload; assignment and epoch binding prevent stale grants. |

### `receipts`

| Aspect | Contract |
|---|---|
| Purpose | Exactly one accepted result receipt per Attempt. |
| Primary identity | `attempt_id` (FK attempts). |
| Fields | `attempt_id`, `task_id` (FK), `worker_id`, `controller_epoch`, `status`, `task_version`, `result_digest`, `accepted_at`. |
| Relationships | One Receipt per Attempt; Task terminal state and encrypted result are committed with it. |
| Write path | Atomic Result transaction (`finalize_result_with_task`). |
| Read path | Current/historical Receipt lookup and admin result/attempt views. |
| Recovery behavior | Receipt, digest, acceptance timestamp, terminal Attempt/Task and epoch remain unchanged. No synthetic Receipt is created during recovery. Orphan/inconsistent Receipt fails recovery validation. |
| Security | Digest identifies the accepted signed Result; it is not proof of computation correctness. No output body is stored here. |

### `audit_events`

| Aspect | Contract |
|---|---|
| Purpose | Append-only security/management audit history. |
| Primary identity | `event_id` (UUID4). |
| Fields | `event_id`, `timestamp`, `actor_id`, `actor_type`, `action`, `attempted_action`, `node_id`, `previous_status`, `new_status`, `previous_version`, `new_version`, `reason`, `outcome`, `error_code`, `request_id`. |
| Relationships | Standalone; no FK (audit survives target history changes). |
| Write path | `AuditLogger.write()` → `SQLiteRepository.save_audit_event()` in one short transaction. |
| Read path | Typed repository `get_audit_event` / bounded `list_audit_events`; no public audit query endpoint. |
| Recovery behavior | History is never rewritten. New lifecycle appends events. Schema v1 has no Task ID or Controller epoch audit columns. |
| Security | Typed fields only; secrets/tokens/payloads rejected or never represented. Append-only at application level, **not cryptographically tamper-proof**. |

Useful indexes: audit timestamp/action/node; task status/created; queue
priority/sequence; attempt task/status/epoch; receipt task.

## 3. Task encryption

- AES-256-GCM, 32-byte base64 key from `TRUSTROUTE_TASK_ENCRYPTION_KEY`.
- Envelope metadata includes version, algorithm, purpose (`request`/`result`),
  Task ID, Task type, nonce and ciphertext.
- Envelope AAD binds purpose + Task ID + Task type; envelopes cannot be
  transplanted between Tasks/purposes/types.
- No plaintext fallback. Losing/rotating the key without re-encryption makes
  existing persisted Task content unrecoverable; key rotation tooling is not
  implemented.

## 4. Transaction boundaries

| Operation | Boundary |
|---|---|
| Task submission | Task + queue entry in one transaction; in-memory publish after commit. |
| Queue claim | Conditional Task transition to FILTERING; queue removal under TaskService/AttemptRegistry coordination. |
| Schedule | Attempt OFFERED + Task SCHEDULED + selection in one transaction. |
| Start | Attempt RUNNING + Task RUNNING in one transaction. |
| Result | Receipt + terminal Attempt + terminal Task + encrypted result in one transaction. |
| Cancel/expiry | Attempt close + Task terminal where applicable in one transaction. |
| Recovery | All reads/validation/Task/Attempt reconciliation/epoch rotation in one top-level transaction. |
| Audit | One independent short transaction per event; not atomic with business state. |

Nested database transactions are rejected. Commit uncertainty from execution
persistence marks the Dispatcher integrity-blocked; heartbeat/confirmation cannot
reopen it. Recovery commit uncertainty keeps the Controller unavailable pending
database reopen/validation.

## 5. Startup, ownership and recovery

```mermaid
sequenceDiagram
    participant L as Lifespan
    participant O as OwnershipGuard
    participant R as Repository
    participant S as RecoveryTransaction
    participant P as Services
    L->>O: acquire OS lock
    L->>R: open + verify schema v1
    L->>S: recover_controller_state() once
    S->>S: read/validate/reconcile/rotate epoch
    S-->>L: committed snapshot
    L->>P: hydrate OFFLINE nodes, Tasks, safe queue, historical indexes
    L->>P: construct/validate/publish Dispatcher + Runner
    L->>P: activate auth/audit, start Runner, recovery audit summary
```

Recovery failure before COMMIT rolls back all provisional recovery mutations.
A commit-uncertain outcome is not reported as rollback; the Controller remains
unavailable until reopen/validation.

The current Attempt index starts empty. Historical Attempts/Receipts are held in
separate indexes and cannot enter current Offer/Start/Result/expiry paths.
Current resource reservations always start empty; no old reservation is
restored.

## 6. Task reconciliation matrix

| Persisted state at startup | Recovery action | Automatic retry? |
|---|---|---|
| Safe QUEUED + matching queue entry, no execution evidence | Restore unchanged (ID, version, priority, sequence, timestamps) | No; can be scheduled after Worker admission |
| QUEUED with attempt/selection/start/result/error evidence | FAILED + restart error, remove queue, close related active Attempt | Never |
| FILTERING | FAILED + restart error, remove obsolete queue, close related active Attempts | Never |
| SCHEDULED + OFFERED Attempt | Attempt CANCELLED; Task FAILED + restart error; preserve assignment/epoch; no Receipt | Never |
| RUNNING + active Attempt | Attempt CANCELLED; Task FAILED + restart error; Worker becomes isolation evidence | Never |
| Terminal Task + valid Receipt | Preserve Task, Attempt, Receipt, result, digest, timestamp, version and epoch | N/A |
| Legacy restart-failed Task | Preserve Task; close any remaining active Attempt CANCELLED without rewriting Task | Never |

`controller_restart_execution_state_unknown` is the stable Task error code for
interrupted execution. Recovery never fabricates Attempts, Receipts or results.
Second restart does not increment already reconciled terminal Tasks.

## 7. Historical execution indexes and Worker epoch isolation

- Current Attempt lookup is separate from all historical Attempt/Receipt maps.
- Historical Attempts never receive current Offers and are excluded from current
  expiry.
- Old-epoch Start/Result requests are rejected even with fresh valid HMAC
  authentication.
- Old Result cannot overwrite a committed historical result or create/release a
  current reservation.
- Fresh Controller lifecycle nonce store invalidates all old authentication
  references.
- Controller epoch appears in current Offers/Receipts and must match the active
  AttemptRegistry epoch.

## 8. Per-Worker recovery admission

Recovery admission is independent of Trust, Runtime, Task and Attempt status. It
does not authorize execution by itself.

States:

- `waiting_for_drain_confirmation` — historical evidence indicates possible
  unresolved remote execution.
- `waiting_for_heartbeat` — fresh current-lifecycle heartbeat required, or a
  confirmation still requires a later heartbeat.
- `eligible` — admission permits existing policy checks to evaluate the Worker.

Isolation evidence can include closed active Attempts, selected Workers/Attempt
Workers for restart-failed Tasks, and started historical Attempts without a
committed Receipt. Valid completed history alone does not isolate a Worker.

Fresh heartbeat generation is Controller-observed, not Worker wall-clock. Drain
confirmation captures the latest **reserved** heartbeat generation, so a
heartbeat accepted before confirmation cannot satisfy the post-confirmation
requirement merely because its completion callback was delayed.

Administrator drain confirmation:

- Admin-authenticated, current-epoch bound;
- requires lifecycle isolation and no conflicting active current execution;
- lifecycle-scoped in memory; never persisted as a permanent allowlist;
- does not clear Trust/Runtime/policy/resource requirements;
- requires a subsequent fresh authenticated heartbeat;
- an audit write failure after the in-memory confirmation does not falsely claim
  rollback and does not permit execution before that heartbeat.

Isolation evidence is re-derived after every restart. A previous lifecycle's
confirmation is not reused.

## 9. Queue and reservation recovery

- Recovered safe queue head remains QUEUED with original version/sequence until
  recovery admission permits an eligible Worker.
- The exact previewed head/version is claimed under coordination; a changed head
  is not bypassed.
- Priority DESC / sequence ASC is preserved. Strict head-of-line blocking is
  intentional.
- A blocked head can be cancelled via the admin cancellation endpoint.
- No Attempt/reservation is allocated while waiting.
- Eligible scheduling creates a new current-epoch Attempt and logical
  reservation. Successful Result/cancel/expiry releases it.
- Current reservation registry is in-memory only; old reservations are never
  restored. Logical reservations do not prove physical GPU capacity.

## 10. Audit persistence and recovery

- Persistent Controller default is SQLite `audit_events`; non-persistent default
  and explicit injection can use JSONL.
- Audit rows are append-only through repository/application APIs; conflicting
  duplicate event IDs are rejected, identical retries are idempotent.
- Audit history survives shutdown/restart/epoch rotation. New epochs append new
  events; old rows are unchanged.
- Business state and audit are separate commits. If the process dies after a
  business commit but before the audit commit, that event can be missing; no
  compensating business rollback occurs.
- A committed business mutation is never represented as rolled back solely
  because audit persistence failed.
- Audit rows are not cryptographically chained or tamper-proof against a user
  with database/file access.
- Schema v1 cannot store structured `task_id` or Controller epoch audit columns;
  these are documented limitations, not encoded into unrelated fields.

## 11. Crash-recovery validation

`tests/test_controller_crash_recovery.py` uses real Controller subprocesses and
temporary file-backed SQLite databases. It covers:

- the 25 scenarios listed in [testing.md](testing.md);
- pre-commit Result/Recovery rollback;
- post-commit Result/Recovery durability;
- abrupt controller death and replacement;
- single-owner rejection;
- Worker epoch isolation;
- three-lifecycle repetition;
- delayed heartbeat/confirmation ordering;
- queue/reservation recovery;
- corrupt startup and commit uncertainty.

Guarantees are for tested abrupt process termination with local-file SQLite/WAL.
They do **not** prove resilience to physical power loss, storage-device failure,
filesystem-cache loss or network filesystems.

## 12. Operational limitations

- One Controller per supported database; no distributed consensus.
- No automatic retry of interrupted Tasks.
- No automatic remote computation cancellation/drain protocol.
- Administrator drain confirmation is operator attestation.
- No durable Worker-side deduplication.
- No exactly-once distributed execution.
- No persistent GPU reservations or hardware isolation.
- Strict head-of-line queue blocking.
- Audit/business commits are separate and can leave an audit gap.
- Audit storage is not tamper-proof; schema v1 has limited audit target fields.
- No public audit-history API.
- Physical multi-device LAN deployment has not been validated.
