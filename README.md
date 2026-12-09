# TrustRoute AI

TrustRoute AI is a trusted distributed compute orchestrator for heterogeneous AI
Workers. A FastAPI Controller authenticates Workers, enforces Trust, data and
runtime policy, schedules Tasks by verified capability and resource state,
coordinates execution, and durably records execution and security history in
SQLite.

**Current status:** Stage 4 local single-Controller MVP is complete. Stage 5.1
secure LAN deployment foundation is implemented and locally validated; physical
two-host LAN deployment and secure tunnel/TLS setup are not yet verified. Stage
5.2 has not started.

## Core problem

Distributed AI compute requires more than a work queue. The Controller must know
which remote Worker is trustworthy for which data, whether its runtime is healthy
and capable, whether it is still authorized after a restart, and whether a result
was accepted exactly once for a current execution attempt. It must also recover
safely from abrupt Controller death without silently re-running uncertain work.

## Key innovation

TrustRoute separates five independent decisions:

1. **Identity** — one-time HMAC challenge authentication.
2. **Trust** — administrator-managed data authorization with versions/expiry.
3. **Runtime** — current heartbeat, health and capacity.
4. **Policy/scheduling** — mandatory data, capability and resource eligibility.
5. **Recovery admission** — lifecycle-scoped Worker reconnection, interruption
   isolation and administrator drain attestation.

No single check grants execution. A Worker receives work only when all applicable
checks pass, and the Controller keeps current execution state separate from
immutable historical Attempt/Receipt history.

## Main features

- HMAC-authenticated Worker registration, heartbeat, Poll, Start and Result APIs.
- One-time, purpose-bound nonces invalidated across Controller lifecycles.
- Trust state machine: `pending`, `trusted`, `untrusted`, `revoked`.
- Four data classifications: `public`, `internal`, `confidential`, `restricted`.
- Unified PolicyEngine and deterministic capability/resource-aware Scheduler.
- CPU classification, CUDA embedding and OpenAI-compatible Cloud LLM Worker
  profiles using the same Controller protocol.
- Atomic Task/Queue, Attempt, Start and Result/Receipt persistence.
- AES-256-GCM encryption of persisted Task requests/results with Task-bound AAD.
- One authoritative Controller epoch, single-Controller ownership lock, atomic
  recovery, safe queue restoration, historical execution indexes.
- Worker epoch isolation, per-Worker recovery admission, fresh heartbeat and
  administrator drain confirmation.
- SQLite audit integration for Trust, admin authentication, recovery management
  and Task cancellation operations.
- Real-process crash-recovery validation harness.

## Architecture at a glance

```mermaid
flowchart LR
    Admin[Administrator] -->|Bearer token| Controller[FastAPI Controller]
    Controller -->|schema-v1 SQLite WAL| DB[(Controller SQLite)]
    CPU[CPU Worker] -->|HMAC / HTTPS outside loopback| Controller
    GPU[CUDA GPU Worker] -->|HMAC / HTTPS outside loopback| Controller
    LLM[Cloud LLM Worker] -->|HMAC / HTTPS outside loopback| Controller
    Controller -->|signed Offer/Start grant| CPU
    Controller -->|signed Offer/Start grant| GPU
    Controller -->|signed Offer/Start grant| LLM
```

The Controller owns authentication lifecycle, Trust/Runtime registries, Task
queue/registry, policy, scheduling, Dispatcher, Attempt/Receipt indexes,
reservations, recovery admission and audit. Workers pull Offers and submit
signed Results; the Worker protocol is outbound-only from the Worker perspective.

See [docs/architecture.md](docs/architecture.md) for diagrams and component
relationships.

## Quick start (verified local Windows deployment)

### 1. Prerequisites

- Windows 11 (tested local environment).
- Python 3.14.7.
- PowerShell.
- Optional CUDA GPU Worker: NVIDIA driver + CUDA-enabled Python. Verified
  environment uses `torch 2.11.0+cu128` on an RTX 5060 Laptop GPU.

### 2. Install the Controller/CPU Worker environment

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

For a local GPU Worker, install `requirements-gpu.txt` into the CUDA-enabled
Python environment with the documented CUDA 12.8 index; do not use a CPU-only
PyTorch wheel.

### 3. Configure the Controller

Copy `.env.example` to `.env` and set at least:

```text
DATABASE_URL=sqlite:///./data/trustroute.db
TRUSTROUTE_TASK_ENCRYPTION_KEY=<base64-encoded 32-byte key>
TRUSTROUTE_NODE_SECRETS={"demo-cpu-worker":"<64-lowercase-hex-secret>"}
TRUSTROUTE_ADMIN_ID=<admin-id>
TRUSTROUTE_ADMIN_TOKEN=<at-least-32-character-random-token>
```

Generate placeholders locally; never commit real values:

```powershell
python -c "import base64, secrets; print(base64.b64encode(secrets.token_bytes(32)).decode())"
python -c "import secrets; print(secrets.token_hex(32))"
python -c "import secrets; print(secrets.token_urlsafe(32))"
```

The task-encryption key must remain stable across Controller restarts. Losing it
makes persisted Task payloads/results unrecoverable.

### 4. Start the Controller

```powershell
.\.venv\Scripts\python.exe -m uvicorn backend.main:app `
  --host 127.0.0.1 --port 8000
```

Check:

```powershell
Invoke-RestMethod http://127.0.0.1:8000/health
```

Interactive API docs: <http://127.0.0.1:8000/docs>

OpenAPI JSON: <http://127.0.0.1:8000/openapi.json>

### 5. Start a CPU Worker

```powershell
Copy-Item .env.worker.cpu.example .env.worker.cpu
# Set WORKER_NODE_ID, WORKER_CONTROLLER_URL, WORKER_ENDPOINT and WORKER_NODE_SECRET.
.\.venv\Scripts\python.exe -m scripts.run_worker `
  --profile cpu --env-file .env.worker.cpu
```

The Controller's `TRUSTROUTE_NODE_SECRETS` must contain the same Node ID and
secret. Workers are not executable until an administrator approves Trust.

### 6. Approve Trust

```powershell
$headers = @{ Authorization = "Bearer $env:TRUSTROUTE_ADMIN_TOKEN" }
$body = @{
  expected_version = 0
  allowed_data_classes = @("public", "internal")
  expires_at = (Get-Date).ToUniversalTime().AddHours(1).ToString("o")
  reason = "verification_passed"
} | ConvertTo-Json

Invoke-RestMethod -Method Post -Headers $headers `
  -ContentType "application/json" `
  -Uri "http://127.0.0.1:8000/api/trust/nodes/demo-cpu-worker/approve" `
  -Body $body
```

A matching heartbeat must also make Runtime eligible.

### 7. Submit a deterministic CPU Task

```powershell
$headers = @{ Authorization = "Bearer $env:TRUSTROUTE_ADMIN_TOKEN" }
$task = Invoke-RestMethod -Method Post -Headers $headers `
  -ContentType "application/json" `
  -Uri "http://127.0.0.1:8000/api/v1/tasks" `
  -Body (@{
    task_type = "classification"
    data_class = "internal"
    payload = @{ schema_version = 1; text = "The service is excellent." }
  } | ConvertTo-Json -Depth 6)

Invoke-RestMethod -Headers $headers `
  -Uri "http://127.0.0.1:8000/api/v1/tasks/$($task.task_id)/result"
```

Workers pull the Offer automatically; no Worker ID is hard-coded into scheduling.

## Environment requirements

| Component | Verified requirement |
|---|---|
| Controller/CPU Worker | Windows 11, Python 3.14.7, `.venv`, `requirements.txt` |
| GPU Worker | CUDA-enabled Python, `requirements-gpu.txt`, CUDA 12.8 PyTorch wheel, NVIDIA GPU + local model |
| Cloud LLM Worker | OpenAI-compatible HTTPS endpoint and `TRUSTROUTE_LLM_BASE_URL`, `TRUSTROUTE_LLM_API_KEY`, `TRUSTROUTE_LLM_MODEL` |
| Persistence | Local file-backed SQLite, schema v1, WAL, `synchronous=FULL` |
| Network | Tested loopback; remote Worker → Controller must use HTTPS |

## Minimal configuration

| Variable | Where | Required |
|---|---|---|
| `DATABASE_URL` | Controller | For persistent mode |
| `TRUSTROUTE_TASK_ENCRYPTION_KEY` | Controller | When persistence is enabled |
| `TRUSTROUTE_NODE_SECRETS` | Controller | JSON Node ID → 64-hex Worker secret map |
| `TRUSTROUTE_ADMIN_ID` / `TRUSTROUTE_ADMIN_TOKEN` | Controller | Admin APIs/audit |
| `WORKER_NODE_ID` / `WORKER_NODE_SECRET` | Worker | Matching Controller Node secret |
| `WORKER_NODE_TYPE` | Worker | `edge_worker`, `local_gpu`, or `cloud_llm` |
| `WORKER_CONTROLLER_URL` | Worker | Controller base URL |
| `WORKER_ENDPOINT`, `WORKER_GPU_INDEX`, `WORKER_HEARTBEAT_INTERVAL`, `WORKER_HTTP_TIMEOUT` | Worker | Worker identity/runtime configuration |
| `TRUSTROUTE_LLM_*` | Cloud LLM Worker | Provider configuration |

See [docs/deployment.md](docs/deployment.md) for exact rules, profiles and
placeholders. Only one Controller process may own a database.

## Testing

Final verified results for this stage:

```text
CPU full regression:  1884 passed, 2 skipped, 1 warning, 67.11s, exit 0
CUDA GPU handler:     22 passed, exit 0
CUDA multi-Worker:    1 passed, exit 0
Persistence audit:    32 passed
Crash recovery:       25 real-process tests passed (inside full run)
Local smoke test:     PASS
```

The two CPU skips are CUDA-only modules skipped because the CPU `.venv` lacks
PyTorch; targeted CUDA suites were run separately. See
[docs/testing.md](docs/testing.md) for exact skip reasons, commands and test
environment.

Stage 5.1 focused deployment validation:

```text
LAN deployment helper tests: 11 passed
Stage 5.1 local loopback smoke: PASS (not a physical LAN test)
```

See [docs/lan-deployment.md](docs/lan-deployment.md) for the secure LAN topology,
transport prerequisites, operator commands and physical-test status.

```powershell
.\.venv\Scripts\python.exe -m pytest tests/ -q
.\.venv\Scripts\python.exe -m pytest tests/test_controller_crash_recovery.py -q
D:\Coding\python.exe -m pytest tests/test_gpu_embedding_handler.py -q
D:\Coding\python.exe -m pytest tests/test_multi_worker_integration.py -q
```

## Documentation

- [Architecture](docs/architecture.md) — components, auth, Trust/Runtime,
  policy, scheduler, execution lifecycle, persistence, audit and Controller
  lifecycle.
- [Deployment](docs/deployment.md) — Windows setup, Controller/Worker profiles,
  configuration, startup, health, shutdown and troubleshooting.
- [API Reference](docs/api-reference.md) — implemented endpoints, authentication,
  request/response fields and error codes.
- [Persistence & Recovery](docs/persistence-recovery.md) — seven tables,
  encryption, transaction boundaries, recovery matrix, historical indexes and
  crash guarantees.
- [Testing](docs/testing.md) — CPU/CUDA test commands, verified results, skipped
  tests and smoke test.
- [LAN Deployment](docs/lan-deployment.md) — Stage 5.1 secure two-host topology,
  final SSH/TLS prerequisites, firewall allowlists, operator commands and
  physical verification status.
- [Windows Controller Deployment](docs/windows-controller-deployment.md) —
  Windows-specific Controller, OpenSSH Server, firewall, Trust approval and
  cross-device task acceptance.
- [macOS CPU Worker Deployment](docs/macos-cpu-worker-deployment.md) —
  macOS-specific Python environment, SSH tunnel, Worker registration and remote
  task acceptance.
- [Stage 4 Handover](docs/stage-4-handover.md) — final acceptance matrix,
  limitations register and Stage 5 readiness split.
- [Worker API inspection](worker_api_inspection.txt) — preserved protocol
  inspection artifact.

## Security and operational notes

- HMAC authenticates messages; it does not encrypt them. Remote Worker traffic
  requires HTTPS or a secure tunnel. Plain HTTP is accepted only for loopback.
- Admin tokens and Worker secrets must never be committed or sent to Workers
  other than their own.
- Task payloads/results are encrypted at rest; metadata and audit records are not
  encrypted, and SQLite access is equivalent to metadata/audit access.
- SQLite audit storage is application-level append-only, not cryptographically
  tamper-proof.
- Controller drain confirmation is operator attestation, not proof that remote
  computation stopped.
- Do not disable host firewalls or expose the Controller publicly for local
  testing.

## Known limitations

- One Controller process per database; no distributed consensus.
- Local SQLite single-writer storage only; no network-filesystem DB.
- No exactly-once distributed execution; no automatic retry of interrupted
  Tasks; no automatic remote computation cancellation.
- Drain confirmations are lifecycle-scoped operator attestations.
- No durable Worker-side deduplication or persistent GPU reservations.
- Strict queue head-of-line blocking.
- Audit/business commits are separate and not atomic.
- Audit schema v1 has no Task ID/Controller epoch columns and no public audit
  query API.
- Physical LAN/multi-device deployment is not yet verified; Stage 5.1 SSH/TLS
  transport has not been validated between two physical hosts.
- Full CUDA-suite regression is not yet verified; targeted CUDA suites were run.

The concise classification is in
[docs/stage-4-handover.md](docs/stage-4-handover.md); the detailed operational
contract is in [docs/persistence-recovery.md](docs/persistence-recovery.md).

## Current development status

Stage 4.6 functional modules, real-process crash recovery, SQLite audit
integration, final CPU regression, targeted CUDA validation and bounded local
smoke testing are complete. Stage 5.1 added deployment validators, safe
PowerShell wrappers and secure LAN operator documentation; helper tests and a
local loopback smoke test passed. Physical two-host LAN deployment remains
blocked on secondary-host access, SSH/TLS prerequisites and operator firewall
approval. Stage 5.2 has not started.
