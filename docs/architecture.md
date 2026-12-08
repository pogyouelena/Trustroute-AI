# TrustRoute AI — Architecture

This document describes the implemented Stage 4 architecture. It is aligned with
the current production wiring in `backend/main.py` and does not describe future
features as completed.

## 1. System context

TrustRoute AI is a Controller-mediated distributed compute orchestrator. A
Controller owns Task security, scheduling, execution coordination, persistence
and audit. Workers hold their own identities and credentials, connect outbound
to the Controller, request work, execute an authorized grant, and return a
signed result.

```mermaid
flowchart LR
    Admin[Administrator] -->|Bearer token| Controller[Controller<br/>FastAPI + Uvicorn]
    Controller -->|SQLite WAL<br/>schema v1| DB[(Controller SQLite)]
    WorkerCPU[CPU Worker<br/>classification] -->|HMAC HTTP / HTTPS| Controller
    WorkerGPU[GPU Worker<br/>CUDA embedding] -->|HMAC HTTP / HTTPS| Controller
    WorkerLLM[Cloud LLM Worker<br/>Chat Completions] -->|HMAC HTTP / HTTPS| Controller
    WorkerCPU --> H1[Local deterministic handler]
    WorkerGPU --> H2[CUDA embedding handler]
    WorkerLLM --> Provider[OpenAI-compatible provider]
```

Workers pull work. They cannot self-assign Tasks or claim an Attempt directly.
The Controller authenticates the Worker, selects an eligible Worker through the
Secure Scheduler, grants a signed Start, and accepts at most one terminal Result
and Receipt per Attempt.

## 2. Controller components

```mermaid
flowchart TB
    App[FastAPI application / lifespan]
    Repo[SQLiteRepository]
    Own[ControllerOwnershipGuard]
    Auth[IdentityAuthenticator]
    Nodes[NodeRegistry]
    Trust[TrustManager]
    Tasks[TaskService]
    Queue[TaskQueue]
    Attempts[AttemptRegistry]
    Res[ResourceReservationRegistry]
    Policy[PolicyEngine]
    Sched[SchedulerEngine + Scorer + Router]
    Disp[ExecutionDispatcher]
    Runner[ExecutionRunner]
    Admission[RecoveryAdmission]
    Audit[AuditLogger<br/>SQLite or JSONL]
    Cipher[TaskCipher]

    App --> Repo
    App --> Own
    App --> Auth
    App --> Nodes
    Nodes --> Trust
    App --> Tasks
    Tasks --> Queue
    App --> Attempts
    App --> Res
    App --> Policy
    Sched --> Policy
    App --> Sched
    App --> Disp
    Disp --> Sched
    Disp --> Nodes
    Disp --> Tasks
    Disp --> Attempts
    Disp --> Res
    Disp --> Admission
    App --> Runner
    Runner --> Disp
    App --> Audit
    Repo --> Cipher
```

| Component | Responsibility | Source |
|---|---|---|
| FastAPI application/lifespan | One lifecycle, startup ordering, publication, shutdown | `backend/main.py` |
| `SQLiteRepository` | Typed schema-v1 persistence and atomic transactions | `backend/database/repository.py` |
| `ControllerOwnershipGuard` | OS-level single-Controller lock on file-backed DB | `backend/database/ownership.py` |
| `IdentityAuthenticator` | Worker/admin HMAC challenge lifecycle | `backend/security/identity.py` |
| `NodeRegistry` | Registered Node identity, Trust, Runtime and re-registration | `backend/nodes/registry.py` |
| `TrustManager` | Trust transitions and versions | `backend/security/trust_manager.py` |
| `TaskService` / `TaskRegistry` / `TaskQueue` | Task submission, queue and transitions | `backend/tasks/` |
| `PolicyEngine` | Mandatory Trust/data/Runtime/capability evaluation | `backend/security/policy_engine.py` |
| `SchedulerEngine` / `SchedulerScorer` / `SchedulerRouter` | Eligibility, scoring and deterministic selection | `backend/scheduler/` |
| `ExecutionDispatcher` | Scheduling, Offer, Start, Result, cancellation, expiry | `backend/services/execution.py` |
| `AttemptRegistry` | Current Attempt index and separate historical indexes | `backend/services/attempt_registry.py` |
| `ResourceReservationRegistry` | In-memory current-epoch GPU-memory commitments | `backend/services/resource_reservations.py` |
| `RecoveryAdmission` | Lifecycle-scoped per-Worker reconnection/drain admission | `backend/services/recovery_admission.py` |
| `ExecutionRunner` | Periodic scheduling ticks | `backend/services/execution_runner.py` |
| `AuditLogger` | SQLite primary audit in persistent mode; JSONL otherwise | `backend/audit/` |
| `TaskCipher` | AES-256-GCM Task request/result encryption | `backend/security/task_encryption.py` |

There is one active Controller lifespan, one Dispatcher, one Runner, one current
Controller epoch, one current Attempt index and one current reservation
registry per process.

## 3. Worker architecture

```mermaid
flowchart LR
    Agent[WorkerAgent]
    Config[load_worker_config]
    Identity[NodeIdentity + secret]
    Transport[HttpTransport]
    Loop[WorkerExecutionLoop]
    Client[WorkerExecutionClient]
    Registry[HandlerRegistry]
    Capability[CapabilityPolicy]
    Handler[Local Handler]
    Monitor[ResourceMonitor]

    Config --> Identity
    Config --> Agent
    Agent --> Transport
    Agent --> Monitor
    Agent --> Loop
    Loop --> Client
    Client --> Transport
    Agent --> Registry
    Agent --> Capability
    Registry --> Handler
```

- `worker/agent.py` handles registration, authenticated heartbeats and optional
  execution mode. Registration and heartbeat can run without a compute handler.
- `scripts/run_worker.py` is the supported standalone launcher for the `cpu`,
  `gpu` and `cloud-llm` profiles.
- `worker/execution_loop.py` drives Poll → Start → Result one grant at a time.
- `worker/execution_client.py` performs challenge/sign/verify operations and
  never imports Controller registries.
- `worker/handler_registry.py` and `worker/capability_validation.py` ensure the
  Worker advertises only verified signed capabilities.
- `worker/transport.py` permits plain HTTP only for loopback; remote Controller
  addresses require HTTPS with certificate/hostname verification and no
  redirects.
- Local handlers: deterministic CPU classification, CUDA embedding, and
  OpenAI-compatible Cloud LLM inference. Missing handler prerequisites fail the
  Worker startup closed; there is no CPU fallback for GPU embedding.

## 4. Identity and HMAC authentication

```mermaid
sequenceDiagram
    participant W as Worker
    participant C as Controller
    participant A as IdentityAuthenticator
    W->>C: POST challenge {node_id, purpose}
    C->>A: issue one-time nonce bound to node + purpose
    A-->>C: nonce
    C-->>W: nonce
    W->>W: canonical JSON digest + HMAC signature
    W->>C: signed request {node_id, nonce, ..., signature}
    C->>A: verify node, purpose, digest, nonce
    A->>A: consume nonce exactly once
    A-->>C: verified Worker ID or rejection
```

Properties:

- HMAC-SHA256 over the canonical JSON body excluding the top-level signature.
- Purpose binding: `register`, `heartbeat`, `worker_poll`, `worker_start`,
  `worker_result`.
- One-time nonce consumption and TTL.
- Per-lifespan nonce store; a Controller restart invalidates every prior nonce.
- Worker identity and secret are not stored in SQLite.
- HMAC authenticates content but is not encryption; remote traffic requires
  HTTPS or a secure tunnel.

Administrator authentication is separate: a server-configured ID plus an RFC
6750-style Bearer token of at least 32 characters. The token must differ from
every Worker secret. Admin authorization is required for Task submission/query,
Trust management, Recovery status and recovery management.

## 5. Trust, Runtime and recovery admission

These are independent security dimensions:

| Dimension | Question | Does it authorize execution by itself? |
|---|---|---|
| Trust | Is the Worker trusted for the required data classes? | No |
| Runtime | Is the Worker online/eligible with sufficient resources? | No |
| Recovery admission | Has this Worker completed current-lifecycle reconnection requirements? | No |

Recovery admission states:

```mermaid
stateDiagram-v2
    [*] --> WaitingHeartbeat: recovered, no interruption evidence
    [*] --> WaitingDrain: unresolved interrupted execution evidence
    WaitingDrain --> WaitingHeartbeat: administrator confirmation + new heartbeat required
    WaitingHeartbeat --> Eligible: fresh authenticated heartbeat
    Eligible --> Eligible: fresh heartbeat
```

A Worker is execution-eligible only when recovery admission, Trust, Runtime,
data authorization, capability requirements and resource checks all pass.
Heartbeat, Trust approval or GPU availability alone cannot clear unresolved drain
isolation. Administrator confirmation is lifecycle-scoped and is an operator
attestation, not cryptographic proof that remote computation stopped.

## 6. Data classification and policy

Four data classes exist: `public`, `internal`, `confidential`, `restricted`.

- Task submission classification can only become more restrictive, never less.
- `NodeTrust.allowed_data_classes` is an exact set; there is no implicit
  hierarchy.
- `PolicyEngine` always evaluates Trust status/expiry, data authorization,
  Runtime status/health metrics and capability requirements.
- Capability labels are verified from the Worker Handler registry/locally
  configured CapabilityPolicy, never inferred from Node ID.
- A policy DENY does not mutate Trust, Runtime or Task security state.
- Runtime health is not an input to data authorization; the two checks are
  separate and both mandatory.

## 7. Secure Scheduler and resource reservations

```mermaid
flowchart LR
    Task[Task request] --> Engine[SchedulerEngine]
    Nodes[Node snapshots] --> Engine
    Engine -->|eligible candidates + reason codes| Scorer[SchedulerScorer]
    Scorer --> Router[SchedulerRouter]
    Router --> Select[Deterministic selected node]
    Select --> Reserve[ResourceReservationRegistry]
    Reserve --> Attempt[Attempt + Task SCHEDULED]
```

- Scheduler eligibility is deterministic and policy-first; scoring is heuristic,
  not an optimizer.
- Current-epoch resource reservations bound concurrent GPU-memory commitments
  per Worker and are released on terminal/cancel/expiry paths.
- Reservations are in-memory and are intentionally not restored after restart.
- Old Results cannot create or release current-lifecycle reservations.
- Strict queue head-of-line ordering is preserved. A blocked head can delay
  later Tasks; an administrator can cancel it.

## 8. Task, Attempt and Result lifecycle

```mermaid
stateDiagram-v2
    [*] --> Queued: atomic Task + queue commit
    Queued --> Filtering: atomic queue claim
    Filtering --> Scheduled: Offer Attempt + Task selection commit
    Scheduled --> Running: Start grant commit
    Running --> Completed: successful Result commit
    Running --> Failed: failed Result commit
    Running --> Cancelled: cancellation
    Scheduled --> Cancelled: cancellation
    Running --> Failed: expiry
    Queued --> Cancelled: cancellation
    Queued --> Rejected: no schedulable Worker (non-recovered path)
```

Each Attempt is bound to Task ID, Worker ID, Controller epoch, pinned Trust
version and expiry. A Result transaction atomically writes Receipt, terminal
Attempt, terminal Task and encrypted TaskResult. Matching duplicate Results
return the original Receipt; conflicting Results are rejected. No accepted
Receipt can exist for an incompatible active Attempt.

## 9. Persistent database architecture

Seven schema-v1 tables: `controller_state`, `nodes`, `tasks`, `queue_entries`,
`attempts`, `receipts`, `audit_events`. The same lifecycle-owned repository is
used by Controller startup recovery, Task/Attempt/Receipt persistence and the
SQLite audit logger.

- SQLite WAL, foreign keys, `synchronous=FULL`, busy timeout and one serialized
  writer.
- One OS-level ownership lock for file-backed databases.
- Current Attempt index is separate from historical Attempt/Receipt indexes.
- Task payloads and results use AES-256-GCM envelopes bound to Task ID, type and
  purpose; no plaintext fallback.
- Business transactions and audit transactions are separate; no atomicity
  across the two is claimed.

See [persistence-recovery.md](persistence-recovery.md) for the table-by-table
contract.

## 10. Audit pipeline

```mermaid
flowchart LR
    Operation[Trust/admin/recovery/task operation] --> Event[Canonical AuditEvent]
    Event --> Guard[Validation + sensitive-value protection]
    Guard --> Logger{AuditLogger}
    Logger -->|persistent Controller default| SQLite[audit_events]
    Logger -->|non-persistent or explicit JSONL| JSONL[JSONL append]
    Operation --> Bound[Business transaction boundary]
    SQLite --> Rows[Append-only rows]
```

- SQLite is primary durable audit storage for persistent Controllers unless an
  explicit logger is injected.
- JSONL remains supported for non-persistent mode and explicit injection; no
  automatic mirror or historical import is implemented.
- Event generation stays in the existing Trust/admin/recovery/task paths.
- Secret/token/HMAC/payload fields are rejected or never part of the event model.
- Audit failure after a committed business mutation is surfaced truthfully; no
  rollback or compensating Trust transition is performed.
- Audit rows are application-level append-only, not cryptographically chained or
  tamper-proof.

## 11. Controller lifecycle

Startup sequence:

1. `create_app()` constructs configuration, repository, NodeRegistry,
   inactive authentication, admin credentials and audit logger.
2. Lifespan acquires the single-Controller ownership lock.
3. Repository opens, verifies schema v1 and runs **one** atomic
   `recover_controller_state()` transaction (epoch rotation included).
4. Nodes hydrate OFFLINE; Tasks and safe queue entries restore; historical
   Attempts/Receipts enter separate historical indexes; current Attempt and
   reservation indexes start empty.
5. RecoveryAdmission is derived only when historical execution state exists.
6. Dispatcher/Runner are constructed, validated and published together.
7. Authentication and audit activate, the Runner starts, and one safe
   `recovery.complete` audit summary is attempted.

Shutdown sequence:

1. Global execution admission pauses for shutdown.
2. Authentication is invalidated; Runner stop is requested.
3. Admitted in-flight work drains.
4. Recovery admission and audit invalidate; execution references are removed.
5. Repository closes; ownership lock releases.
6. No stale service reference is left active over a closed database.

Startup failure removes unpublished services, closes the repository and releases
ownership. Commit uncertainty (`ControllerRecoveryCommitUncertain`) keeps the
Controller unavailable and requires database reopen/validation.

## 12. Source map

| Area | Source |
|---|---|
| Controller app/lifespan | `backend/main.py` |
| Routes | `backend/api/` |
| Auth/Trust/Policy/crypto | `backend/security/` |
| Nodes/Runtime | `backend/nodes/`, `backend/monitoring/` |
| Tasks/Queue | `backend/tasks/` |
| Scheduler | `backend/scheduler/` |
| Execution/Attempts/Reservations/Recovery admission | `backend/services/` |
| Persistence/ownership | `backend/database/` |
| Audit | `backend/audit/` |
| Worker agent/transport/client/handlers | `worker/` |
| Startup and demo scripts | `scripts/` |
| Tests | `tests/` |

This architecture is intentionally a single-Controller MVP. Distributed
Controller consensus, physical multi-device deployment and Stage 5 features are
not implemented.
