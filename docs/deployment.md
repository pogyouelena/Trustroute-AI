# TrustRoute AI — Deployment

This document covers the verified **local Windows single-Controller deployment**
and clearly separates it from future LAN/physical multi-device deployment.

## 1. Verified deployment scope

Validated local configuration:

- Windows 11, PowerShell.
- Python 3.14.7.
- Controller, CPU Worker and Cloud LLM Worker: project `.venv`.
- GPU Worker: separate CUDA-enabled Python (`D:\Coding\python.exe` on the
  development machine), `torch 2.11.0+cu128`, RTX 5060 Laptop GPU.
- One Controller process and one file-backed SQLite database.
- Loopback Controller/Worker communication over HTTP.
- SQLite schema v1, WAL, `synchronous=FULL`, foreign keys, 5-second busy
  timeout.
- One OS-level Controller ownership lock per database.

Physical two-machine/LAN deployment is **not yet validated**. Do not treat this
document as LAN acceptance.

## 2. Python environment

From the repository root:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

For the CUDA embedding Worker, install GPU packages into the CUDA-enabled Python
environment used for that Worker:

```powershell
D:\Coding\python.exe -m pip install -r requirements-gpu.txt `
  --extra-index-url https://download.pytorch.org/whl/cu128
```

The GPU Worker must not use a CPU-only PyTorch build; the embedding handler fails
closed if CUDA/PyTorch capability is unavailable. It does not fall back to CPU.

## 3. Required Controller configuration

The Controller reads process environment variables first and the project `.env`
as a fallback.

| Variable | Required | Actual use |
|---|---|---|
| `DATABASE_URL` | Optional | Enables file-backed SQLite persistence. Supported form: `sqlite:///C:/path/trustroute.db`. Without it, execution/audit are in-memory/JSONL mode. |
| `TRUSTROUTE_TASK_ENCRYPTION_KEY` | Required when `DATABASE_URL` is set | Base64-encoded 32-byte AES-256-GCM Task encryption key. Must be stable across Controller restarts. |
| `TRUSTROUTE_NODE_SECRETS` | Required for Workers | JSON object mapping each Node ID to its unique 64-lowercase-hex shared secret. |
| `TRUSTROUTE_ADMIN_ID` | Required for admin APIs | Server-owned administrator identity used by audit events. |
| `TRUSTROUTE_ADMIN_TOKEN` | Required for admin APIs | Admin Bearer token, at least 32 characters, RFC 6750 b64token syntax, and distinct from every Worker secret. |

Generate placeholders:

```powershell
# Task encryption key (base64, 32 bytes)
python -c "import base64, secrets; print(base64.b64encode(secrets.token_bytes(32)).decode())"

# Worker shared secret (64 lowercase hex)
python -c "import secrets; print(secrets.token_hex(32))"

# Admin token placeholder (32+ characters)
python -c "import secrets; print(secrets.token_urlsafe(32))"
```

Example Controller environment:

```powershell
$env:DATABASE_URL = "sqlite:///D:/TrustRoute-AI/data/trustroute.db"
$env:TRUSTROUTE_TASK_ENCRYPTION_KEY = "<base64-32-byte-key>"
$env:TRUSTROUTE_NODE_SECRETS = '{"cpu-worker-01":"<64-hex-secret>","gpu-worker-01":"<different-64-hex-secret>"}'
$env:TRUSTROUTE_ADMIN_ID = "platform-admin"
$env:TRUSTROUTE_ADMIN_TOKEN = "<at-least-32-character-random-token>"
```

Security notes:

- Never commit `.env`, Worker secrets, the task key or the admin token.
- Losing the task encryption key makes persisted Task payloads/results
  unrecoverable.
- Changing `TRUSTROUTE_NODE_SECRETS` requires restarting the Controller and
  updating the corresponding Worker configuration.
- Only one Controller process may own a database. A second process is rejected
  by the OS ownership lock.
- Additional Worker/Controller runtime tuning variables in `.env.example` are not
  consumed by the current Controller; do not assume they change behavior.

## 4. Start the Controller

```powershell
.\.venv\Scripts\python.exe -m uvicorn backend.main:app `
  --host 127.0.0.1 --port 8000
```

Readiness and documentation:

```powershell
Invoke-RestMethod -Uri "http://127.0.0.1:8000/health"
Invoke-WebRequest -Uri "http://127.0.0.1:8000/docs" -UseBasicParsing
Invoke-WebRequest -Uri "http://127.0.0.1:8000/openapi.json" -UseBasicParsing
```

`/health` is public and exposes only safe aggregate execution/admission/queue
diagnostics. It does not expose Task payloads, Worker secrets or detailed audit
history.

Startup behavior:

- Ownership lock is acquired before recovery.
- Schema v1 is initialized/verified.
- Controller epoch recovery runs exactly once.
- Nodes hydrate OFFLINE; safe queued Tasks restore; historical Attempts/
  Receipts go to historical indexes.
- Authentication and audit activate only after service publication.
- A failed startup publishes no services and releases the repository/ownership.

## 5. Worker configuration

Each Worker has its own environment file. Copy the applicable example and
replace every placeholder:

```powershell
Copy-Item .env.worker.cpu.example .env.worker.cpu
Copy-Item .env.worker.gpu.example .env.worker.gpu
Copy-Item .env.worker.cloud-llm.example .env.worker.cloud-llm
```

| Worker variable | Required | Meaning |
|---|---|---|
| `WORKER_NODE_ID` | Yes | Stable Node ID; must match a key in Controller `TRUSTROUTE_NODE_SECRETS`. 3–64 chars, pattern `[A-Za-z0-9][A-Za-z0-9._-]*`. |
| `WORKER_NODE_NAME` | Yes | Display name. |
| `WORKER_NODE_TYPE` | Yes | `edge_worker` (CPU), `local_gpu`, or `cloud_llm`; must match the selected `--profile`. |
| `WORKER_CONTROLLER_URL` | Yes | Controller base URL. Plain HTTP is accepted only for loopback; remote addresses require HTTPS. |
| `WORKER_ENDPOINT` | Yes | Informational Worker endpoint retained in Node identity. |
| `WORKER_NODE_SECRET` | Yes | 64 lowercase hex chars; must equal the Controller mapping for this Node ID. |
| `WORKER_GPU_INDEX` | Yes | NVIDIA GPU index for local GPU monitoring/handler; non-negative. |
| `WORKER_HEARTBEAT_INTERVAL` | Yes | 1–10 seconds. |
| `WORKER_HTTP_TIMEOUT` | Yes | `0 < timeout <= 30` seconds. |

Registration uses a signed one-time challenge. A new Worker starts with Trust
`pending` and cannot receive execution work until an administrator approves
Trust and a fresh heartbeat marks Runtime eligible.

### CPU Worker

```powershell
.\.venv\Scripts\python.exe -m scripts.run_worker `
  --profile cpu --env-file .env.worker.cpu
```

Capabilities: `classification`, `cpu_compute`, `local_processing`.
Deterministic local CPU sentiment classifier; no network model/API.

### GPU Worker

```powershell
D:\Coding\python.exe -m scripts.run_worker `
  --profile gpu --env-file .env.worker.gpu
```

Capabilities: `embedding`, `gpu_compute`, `local_processing`.
Requires CUDA-enabled PyTorch and the local embedding model. The Handler fails
closed when CUDA/model prerequisites are missing.

### Cloud LLM Worker

The Cloud LLM Worker uses the project `.venv` and requires provider environment
variables in the same Worker process:

| Variable | Required | Meaning |
|---|---|---|
| `TRUSTROUTE_LLM_BASE_URL` | Yes | HTTPS API root, e.g. `https://api.example.com/v1`; loopback HTTP permitted for local testing. |
| `TRUSTROUTE_LLM_API_KEY` | Yes | Provider bearer key; never put it in Task payloads or repository files. |
| `TRUSTROUTE_LLM_MODEL` | Yes | Provider model name. |
| `TRUSTROUTE_LLM_TIMEOUT_SECONDS` | Optional | Default 30; 0 < value <= 300. |
| `TRUSTROUTE_LLM_MAX_OUTPUT_TOKENS` | Optional | Default 1024; 1..8192. |

```powershell
$env:TRUSTROUTE_LLM_BASE_URL = "https://api.example.com/v1"
$env:TRUSTROUTE_LLM_API_KEY = "<inject-from-secret-store>"
$env:TRUSTROUTE_LLM_MODEL = "<provider-model>"
.\.venv\Scripts\python.exe -m scripts.run_worker `
  --profile cloud-llm --env-file .env.worker.cloud-llm
```

Cloud execution is a real external API call and requires explicit provider
configuration. It is not mocked by production code. The Handler sends one
non-streaming Chat Completions request per authorized Task and never
automatically retries.

## 6. Approve Worker Trust

Workers are pending by default. Use the Controller admin token:

```powershell
$headers = @{ Authorization = "Bearer $env:TRUSTROUTE_ADMIN_TOKEN" }
$approval = @{
  expected_version = 0
  allowed_data_classes = @("public", "internal")
  expires_at = (Get-Date).ToUniversalTime().AddHours(1).ToString("o")
  reason = "Local deployment approval"
} | ConvertTo-Json

Invoke-RestMethod -Method Post -Headers $headers `
  -ContentType "application/json" `
  -Uri "http://127.0.0.1:8000/api/trust/nodes/<worker-id>/approve" `
  -Body $approval
```

Approval does not bypass Runtime eligibility. Revocation blocks new grants. Trust
and Runtime remain independent.

## 7. Submit and inspect a Task

```powershell
$headers = @{ Authorization = "Bearer $env:TRUSTROUTE_ADMIN_TOKEN" }
$body = @{
  task_type = "classification"
  data_class = "internal"
  payload = @{ schema_version = 1; text = "The service is excellent and reliable." }
} | ConvertTo-Json -Depth 6

$task = Invoke-RestMethod -Method Post -Headers $headers `
  -ContentType "application/json" `
  -Uri "http://127.0.0.1:8000/api/v1/tasks" -Body $body

Invoke-RestMethod -Headers $headers `
  -Uri "http://127.0.0.1:8000/api/v1/tasks/$($task.task_id)"
Invoke-RestMethod -Headers $headers `
  -Uri "http://127.0.0.1:8000/api/v1/tasks/$($task.task_id)/attempt"
Invoke-RestMethod -Headers $headers `
  -Uri "http://127.0.0.1:8000/api/v1/tasks/$($task.task_id)/result"
```

Workers pull Offers automatically through their execution loop. The Controller
selects only Workers with valid Trust, eligible Runtime, required verified
capabilities, sufficient resource capacity, and applicable recovery admission.

## 8. Safe shutdown and restart

- Stop Workers first (Ctrl+C) to reduce in-flight execution.
- Stop the Controller with Ctrl+C. Uvicorn closes the lifespan; shutdown pauses
  admission, invalidates authentication/audit, drains admitted work, closes the
  repository and releases ownership.
- Histories remain in SQLite. Restart with the same `DATABASE_URL`,
  `TRUSTROUTE_TASK_ENCRYPTION_KEY`, Node secrets and admin configuration.
- A restart rotates the Controller epoch and may leave interrupted Tasks
  FAILED/reconciled. It never automatically retries interrupted Tasks.
- Workers must reconnect, register/heartbeat, and satisfy current Lifecycle
  recovery admission. A Worker with unresolved interrupted execution requires
  an administrator drain confirmation and a subsequent fresh heartbeat.
- Do not remove `<database>.controller.lock` to bypass an active Controller.
  The lock is an OS-held file handle; the file may remain after exit.

Back up the SQLite main file plus WAL/SHM consistently while the Controller is
stopped, and preserve the task-encryption key separately.

## 9. Troubleshooting

| Symptom | Likely cause / action |
|---|---|
| Controller exits with ownership error | Another Controller owns the database. Stop it; do not delete the lock file. |
| `Task persistence requires configured payload encryption` | Set `TRUSTROUTE_TASK_ENCRYPTION_KEY` and restart. |
| Admin API returns 401 | Missing/mismatched `TRUSTROUTE_ADMIN_ID`/`TOKEN`, token <32 chars, invalid b64token, or token collides with a Worker secret. |
| Worker registration/heartbeat 401 | Node ID missing from `TRUSTROUTE_NODE_SECRETS`, wrong/malformed secret, replay/expired nonce, or Controller restarted and invalidated old nonces. |
| Worker registers but never gets Tasks | Trust pending/revoked/expired, Runtime offline, missing capability, recovery drain isolation, or queue head-of-line blocking. |
| Worker transport rejects Controller URL | Remote HTTP is rejected; use HTTPS. Plain HTTP only for loopback. |
| GPU Worker exits 2 | CUDA/PyTorch/model unavailable or profile Node type mismatch. It will not fake/fail over to CPU. |
| Cloud LLM Worker exits 2 | Missing/invalid `TRUSTROUTE_LLM_*` provider configuration. |
| Recovery status shows isolation | Inspect recovery endpoints; confirm the old computation was drained, then send current-epoch admin confirmation and a later heartbeat. |
| `/health` shows waiting/queue reason | Inspect `execution_state`, `recovery_admission`, and `queue_waiting_reason`; detailed Worker admission is admin-only. |
| Encrypted records cannot be read after restart | Wrong or missing `TRUSTROUTE_TASK_ENCRYPTION_KEY`. The key is not recoverable from SQLite. |

## 10. LAN deployment foundation (Stage 5.1)

Stage 5.1 adds secure LAN deployment validation helpers, PowerShell wrappers and
the operator guide at [lan-deployment.md](lan-deployment.md). Physical two-host
LAN connectivity, SSH-server setup and TLS reverse-proxy setup are not yet
verified and were not performed.

Prerequisite summary:

- Controller bind address/port must be chosen and network access restricted to
  intended Worker hosts.
- Remote Worker → Controller traffic must use HTTPS or a secure tunnel; TLS
  certificate/hostname verification cannot be disabled.
- Firewall rules must be configured explicitly; do not disable host firewalls.
- Worker Node IDs/secrets and the Controller copy must match.
- Admin credentials must be protected separately from Worker hosts.
- Controller SQLite remains a single-writer local-file deployment; network
  filesystems and multi-Controller operation are unsupported.
- GPU/LLM provider prerequisites must be installed on the actual Worker hosts.
- Physical two-machine connectivity, latency, routing and failure behavior have
  not yet been accepted.

See [stage-4-handover.md](stage-4-handover.md) for the Stage 5 readiness split
and [lan-deployment.md](lan-deployment.md) for the current Stage 5.1 topology,
transport decision, exact commands and blockers.
