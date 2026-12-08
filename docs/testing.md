# TrustRoute AI — Testing

## 1. Test environment

CPU regression environment:

- Windows 11
- Python 3.14.7
- Project virtual environment `.venv`
- Dependencies from `requirements.txt` (no PyTorch)
- SQLite schema version 1
- Loopback network only

Targeted CUDA environment:

- `D:\Coding\python.exe`
- Python 3.14.7
- `torch 2.11.0+cu128`
- CUDA available: yes
- One GPU: NVIDIA GeForce RTX 5060 Laptop GPU
- Local test handlers/models only; no paid Cloud LLM API calls

The CPU and CUDA configurations are separate verified environments. GPU tests
must be launched with the CUDA interpreter.

## 2. Commands

Final CPU regression:

```powershell
.\.venv\Scripts\python.exe -m pytest tests/ -q
```

Final CPU regression with skip reasons:

```powershell
.\.venv\Scripts\python.exe -m pytest tests/ -q -rs
```

Persistence audit suite:

```powershell
.\.venv\Scripts\python.exe -m pytest tests/test_persistence_audit.py -q
```

Real-process crash recovery suite:

```powershell
.\.venv\Scripts\python.exe -m pytest tests/test_controller_crash_recovery.py -q
```

Targeted CUDA suites (separate processes):

```powershell
D:\Coding\python.exe -m pytest tests/test_gpu_embedding_handler.py -q
D:\Coding\python.exe -m pytest tests/test_multi_worker_integration.py -q
```

Static checks:

```powershell
git diff --check
.\.venv\Scripts\python.exe -m compileall -q backend worker tests
.\.venv\Scripts\python.exe -m pip check
```

## 3. Final verified results — Stage 4.6.7

### Full CPU regression

```text
1884 passed, 2 skipped, 1 warning in 67.11s
exit code 0
```

### Exact skipped tests and reasons

```text
SKIPPED [1] tests/test_gpu_embedding_handler.py:15:
  PyTorch is required for GPU embedding tests
SKIPPED [1] tests/test_multi_worker_integration.py:14:
  PyTorch is required for the integrated GPU Worker test
```

Both skips occur because the CPU `.venv` does not contain PyTorch. They are not
reported as passed. Equivalent GPU coverage was executed separately with the
CUDA interpreter below.

### Existing warning

One warning:

```text
fastapi/telemetry/_api.py:10 DeprecationWarning:
The opentelemetry._logs module is deprecated since version 1.46.0
```

This is a third-party dependency warning, not a project test warning.

### Targeted CUDA regression

GPU embedding handler:

```text
22 passed, 1 warning in 11.15s
exit code 0
```

Multi-worker integration:

```text
1 passed, 1 warning in 11.44s
exit code 0
```

These are targeted GPU suites, not a claim that the entire test suite was run
under CUDA.

### Persistence audit suite

```text
32 passed, 1 warning
```

No tests were skipped or weakened.

### Related focused suite

Audit logger/models, admin authentication, Trust API/manager/state/filter, Node/
Task/Execution persistence, recovery admission/lifespan, Task API, execution
lifespan and controller execution integration:

```text
438 passed, 1 warning
```

### Real-process crash recovery

The full CPU regression includes all 25 tests in
`tests/test_controller_crash_recovery.py`; no crash-recovery test was skipped.

## 4. Real-process crash recovery coverage

The harness starts independent Controller subprocesses with real Uvicorn/FastAPI
lifespans and temporary file-backed SQLite databases. It uses test-only exit
wrappers at existing transaction/publication boundaries.

Covered scenarios:

- abrupt Controller termination;
- safe QUEUED Task recovery;
- FILTERING interruption;
- SCHEDULED/OFFERED interruption;
- RUNNING interruption;
- Result transaction pre-commit crash;
- Result transaction post-commit crash;
- Result success and failure boundaries;
- six recovery checkpoints before commit;
- recovery post-commit/pre-publication crash;
- single-Controller ownership rejection;
- ownership ownership release after abrupt death;
- equivalent database path ownership identity;
- Worker epoch isolation and old request rejection;
- per-Worker recovery admission;
- administrator drain confirmation;
- delayed heartbeat vs confirmation ordering;
- Queue priority/reservation recovery;
- recovered blocked-head cancellation;
- repeated Controller restarts;
- corrupt database startup failure;
- commit uncertainty.

No physical power-loss, storage-device failure or exactly-once distributed
execution guarantee is claimed.

## 5. Security coverage

Key existing suites:

- `tests/test_identity.py`
- `tests/test_worker_challenge_api.py`
- `tests/test_worker_poll_api.py`
- `tests/test_worker_start_api.py`
- `tests/test_worker_result_api.py`
- `tests/test_worker_http_e2e.py`
- `tests/test_worker_epoch_isolation.py`
- `tests/test_admin_auth.py`
- `tests/test_trust_api.py`
- `tests/test_trust_manager.py`
- `tests/test_trust_state_machine.py`
- `tests/test_data_classification.py`
- `tests/test_policy.py`
- `tests/test_policy_engine.py`
- `tests/test_runtime_filter.py`
- `tests/test_recovery_admission.py`
- `tests/test_recovery_lifespan.py`
- `tests/test_persistence_audit.py`

Validated themes:

- one-time nonce, purpose binding, expiry and lifecycle invalidation;
- HMAC Worker identity and old-epoch request rejection;
- admin token validation and protected actor identity;
- Trust/Runtime separation and independent recovery admission;
- data-class authorization and mandatory policy/capability/runtime checks;
- old Results cannot overwrite history or alter current reservations;
- delayed heartbeat cannot satisfy post-confirmation requirement;
- audit secret/payload redaction and failure semantics.

## 6. Persistence and execution coverage

Key suites:

- `tests/test_database.py`
- `tests/test_persistence_nodes.py`
- `tests/test_persistence_tasks.py`
- `tests/test_persistence_execution.py`
- `tests/test_persistence_audit.py`
- `tests/test_controller_epoch.py`
- `tests/test_controller_recovery.py`
- `tests/test_controller_crash_recovery.py`
- `tests/test_worker_epoch_isolation.py`
- `tests/test_task_api.py`
- `tests/test_execution_attempt.py`
- `tests/test_resource_monitor.py`
- `tests/test_secure_scheduler.py`
- `tests/test_multi_worker_integration.py` (CUDA only)

Validated themes:

- schema-v1 tables/indexes/foreign keys and WAL/synchronous/busy-timeout setup;
- atomic Task/Queue claim, schedule, Start, Result, cancel and expiry paths;
- Receipt idempotency/conflict rejection;
- GPU reservation allocation/release and current-epoch reservation isolation;
- Controller epoch rotation and atomic recovery;
- historical Attempt/Receipt separation from current indexes;
- audit append-only/idempotency/conflict/bounded query behavior.

## 7. Deployment smoke test — final Stage 4.6.7

A bounded smoke test was executed with the real Controller startup command
(`python -m uvicorn backend.main:app`) and a real CPU Worker subprocess. It used
a temporary SQLite database, temporary admin/Worker credentials, a temporary
portfolio/key/task-encryption configuration, and isolated loopback ports.

Observed result: **PASS**.

Verified:

- Controller started and `/health` returned `execution_state="available"`.
- `/docs` and `/openapi.json` were available; OpenAPI contained 24 paths.
- SQLite initialized with schema v1; one Controller epoch row existed.
- Test CPU Worker registered with initial Trust `pending`.
- Administrator authentication worked; Trust approval changed `pending` to
  `trusted`.
- Authenticated heartbeat changed Runtime to `online`.
- Deterministic CPU classification Task completed.
- Selected Worker was the test CPU Worker.
- Attempt and ResultReceipt were persisted and digest-matched.
- Persisted counts after completion:
  - controller_state 1
  - nodes 1
  - tasks 1
  - queue_entries 0
  - attempts 1
  - receipts 1
  - audit_events 3
- Audit actions included `auth.admin_success`, `trust.approve`, and
  `recovery.complete`.
- Task payload text was not present in stored request/result envelopes (AES-GCM
  encryption verified by absence of plaintext marker).
- Controller stopped via `CTRL_BREAK_EVENT` (exit code 3); the ownership lock
  file remained, but ownership was released sufficiently for restart.
  A separate bounded diagnostic captured Uvicorn's normal shutdown sequence:
  `Shutting down`, `Waiting for application shutdown`,
  `Application shutdown complete`, `Finished server process`. Exit code 3 is the
  Uvicorn/Windows signal exit status, not a shutdown-lifespan failure.
- Replacement Controller acquired the same database, changed Controller epoch
  while preserving the prior epoch as `previous_epoch`.
- Historical Task/Attempt/Receipt remained available and unchanged.
- Audit history remained unchanged and one new `recovery.complete` event was
  appended (4 total).
- Controller restarted and shut down with bounded test cleanup; no orphan test
  Controller/Worker process remained.

The smoke test used no real Cloud LLM call. It was a deterministic local CPU
deployment test, not a physical LAN/cloud-provider test.

## 8. Known test/environment limitations

- Physical LAN Controller/Worker deployment on two machines was not executed.
- Only the targeted GPU suites were run under CUDA, not the full repository suite.
- CPU full regression skips the two CUDA-only modules because that environment
  lacks PyTorch; targeted CUDA execution covers those modules separately.
- Audit tests use temporary files/databases and synthetic credentials only.
- No real paid Cloud LLM API call was made.
- Crash-recovery tests cover tested Windows/local-file SQLite abrupt process
  death, not physical power-loss/storage-device failure.
- The existing FastAPI/OpenTelemetry deprecation warning is environmental.
