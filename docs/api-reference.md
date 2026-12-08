# TrustRoute AI — API Reference

Base URL for the tested local deployment:

```text
http://127.0.0.1:8000
```

All request/response bodies are JSON unless noted. Implemented OpenAPI docs are
available at `/docs`; the machine-readable schema is `/openapi.json`; ReDoc is at
`/redoc`.

Authentication modes:

- **Public**: no credentials.
- **Admin**: `Authorization: Bearer <TRUSTROUTE_ADMIN_TOKEN>`. The server-owned
  admin identity comes from `TRUSTROUTE_ADMIN_ID`; clients cannot assert it.
- **Worker HMAC**: one-time challenge nonce plus HMAC-SHA256 proof bound to the
  Node ID and purpose. Signed bodies omit only the top-level `signature` from the
  canonical JSON digest.
- HMAC is authentication, not encryption. Remote Worker traffic requires HTTPS.

There is no public audit-history endpoint.

## 1. Health and monitoring

### `GET /`

Public project/version probe.

### `GET /health`

Public readiness/aggregate execution diagnostics. It never returns Task
payloads, Worker secrets, tokens or detailed audit history.

Important fields:

- `status`: `ok`
- `service`: `controller`
- `execution_paused`: true only for shutdown/integrity global admission
- `execution_admission`: global pause state/reason
- `execution_state`: `available`, `waiting_for_workers`, `shutting_down`,
  `integrity_blocked`, `unavailable`
- `recovered_queued_task_count`
- `recovery_admission`: active, epoch, total Workers, awaiting heartbeat,
  awaiting drain confirmation, eligible, isolated counts
- `queue_waiting_reason`: safe reason code or `null`

## 2. Node registration and inspection

### `POST /api/v1/nodes/challenge`

Public registration challenge request.

Request:

```json
{"node_id": "cpu-worker-01"}
```

Response `200`: `node_id`, one-time `nonce`, `purpose="register"`.
Errors: `401` unknown/malformed Worker identity or authentication unavailable.

### `POST /api/v1/nodes`

Public but identity-proof required. Registers or reconnects a Node identity.

Request:

```json
{
  "identity": {
    "node_id": "cpu-worker-01",
    "name": "CPU Worker",
    "node_type": "edge_worker",
    "endpoint": "http://127.0.0.1:9101",
    "capabilities": ["classification", "cpu_compute"]
  },
  "nonce": "<64-hex nonce>",
  "signature": "<64-hex HMAC>"
}
```

Success `201`: `ComputeNode` containing `identity`, `trust` and `runtime`.
Errors: `401` invalid proof, `409` conflicting re-registration.

### `GET /api/v1/nodes`

Public Node snapshot list.

### `GET /api/v1/nodes/{node_id}`

Public Node snapshot. `404` if absent.

Node responses expose identity/Trust/Runtime metadata only; Worker secrets are
never returned.

## 3. Runtime heartbeat

### `POST /api/v1/runtime/challenge`

Challenge for a heartbeat.

Request: `{"node_id": "cpu-worker-01"}`
Response `200`: `node_id`, `nonce`, `purpose="heartbeat"`.
Errors: `401`.

### `POST /api/v1/runtime/heartbeat`

Request fields:

- `node_id`
- `nonce`
- `signature` over canonical `metrics`
- `metrics`: `ResourceSnapshot` with `gpu_metrics_available` and
  `collected_at` required, plus CPU/memory/GPU/latency fields.

Success `200`: updated `ComputeNode`.
Errors: `401` invalid/replayed proof, `404` missing Node, `409` recovery
admission lifecycle inactive.

A heartbeat updates Runtime only. It cannot promote Trust or clear unresolved
drain isolation by itself.

## 4. Trust management

All Trust endpoints require Admin authentication.

| Method | Path | Purpose |
|---|---|---|
| GET | `/api/trust/nodes` | List Trust views |
| GET | `/api/trust/nodes/{node_id}` | Get one Trust view |
| POST | `/api/trust/nodes/{node_id}/approve` | PENDING → TRUSTED |
| POST | `/api/trust/nodes/{node_id}/reject` | PENDING → UNTRUSTED |
| POST | `/api/trust/nodes/{node_id}/review` | UNTRUSTED → PENDING |
| POST | `/api/trust/nodes/{node_id}/revoke` | TRUSTED → REVOKED |

Approve request:

```json
{
  "expected_version": 0,
  "allowed_data_classes": ["public", "internal"],
  "expires_at": "2026-12-09T12:00:00Z",
  "reason": "verification_passed"
}
```

Reject/review/revoke:

```json
{"expected_version": 1, "reason": "administrative_decision"}
```

Trust response fields: `node_id`, `trust_status`, `allowed_data_classes`,
`approved_by`, `expires_at`, `version`.

Errors use a structured detail object:

- `401` admin authentication required
- `404` `node_not_found`
- `409` `version_conflict` or `invalid_trust_transition`
- `422` `invalid_trust_configuration` or malformed request
- `500` `audit_unavailable` / `audit_write_failed_after_commit` / internal error

`REVOKED` is terminal. Trust and Runtime are independent. Successful Trust
changes and failures are audited without changing the state machine.

## 5. Task submission and queries

All Task endpoints require Admin authentication.

### `POST /api/v1/tasks`

Request:

```json
{
  "task_type": "classification",
  "payload": {"schema_version": 1, "text": "The service is excellent."},
  "data_class": "internal",
  "required_capabilities": ["classification"],
  "priority": 5
}
```

Fields:

- `task_type`: `classification`, `embedding`, or `llm_inference`.
- `payload`: JSON object, max 64 KiB; whole body max 256 KiB.
- `data_class`: `public`, `internal`, `confidential`, `restricted`; default
  `public`. Classification may only become more restrictive.
- `required_capabilities`: optional; if supplied must include the mandatory set
  (`classification`; `embedding` + `gpu_compute`; `llm_generation` +
  `cloud_llm`).
- `priority`: 1–10, default 5.
- `requires_gpu`: strict boolean; embedding is always forced to GPU.
- `min_gpu_memory_gb`: optional; embedding has a 2 GiB minimum floor.
- `max_latency_ms`: optional.

Success `201`: `TaskStatusResponse` with task ID, status, version, data class,
priority, capabilities, timestamps, selection and error code.
Errors: `401`, `413`, `422`, `503`.

### `GET /api/v1/tasks/{task_id}`

Admin. `200` Task status view; `404`; `401`.
Response never echoes payload/result content.

### `GET /api/v1/tasks/{task_id}/result`

Admin. Terminal Task result plus `ResultReceipt`.
`200`; `404`; `409` Task not terminal; `401`.

### `GET /api/v1/tasks/{task_id}/attempt`

Admin. Latest Attempt/assignment and Receipt.
`200`; `404` Task or Attempt missing; `401`.

### `POST /api/v1/tasks/{task_id}/cancel`

Admin. Optimistic cancellation using the same coordination boundary as the
mutation.

Request: `{"expected_version": <task_version>}`
Success `200`: `TaskStatusResponse` with status `cancelled` (or the already
cancelled Task for idempotent repeat).
Errors: `401`, `404`, `409` stale version/illegal transition/conflict, `422`.

Audit failure after a committed cancellation returns `500` with
`audit_write_failed_after_commit`; the cancellation is not rolled back. The
response includes safe `task_id`, `task_status`, `task_version`, `request_id`.

## 6. Worker execution protocol

The Worker protocol is HMAC-authenticated and unchanged by Stage 4.6.7. Each
operation obtains its own fresh challenge nonce.

### `POST /api/v1/worker/challenge`

Request: `{"node_id": "...", "purpose": "worker_poll" | "worker_start" | "worker_result"}`
Response `200`: `node_id`, `nonce`, `purpose`.
Errors: `401`, `422`, `429` pending-challenge capacity, `503`.

### `POST /api/v1/worker/poll`

Request: `node_id`, `nonce`, `signature` for purpose `worker_poll`.
Response:

- `200`: Offer assignment `task_id`, `attempt_id`, `controller_epoch`,
  `expires_at`.
- `204`: no current eligible Offer.
- `401`, `409`, `422`, `500`, `503`.

Polling issues no grant and consumes no Offer.

### `POST /api/v1/worker/start`

Request: `node_id`, `nonce`, `signature`, `task_id`, `attempt_id`,
`controller_epoch` for purpose `worker_start`.
Success `200`: `{offer: {...}, request: {task request including payload}}`;
`Cache-Control: no-store`.

Errors:

- `401` authentication failure
- `403` policy/authorization denial
- `404` missing/foreign Attempt
- `409` stale epoch/lifecycle conflict
- `410` expired Attempt
- `413` oversized body
- `422` invalid request
- `500` wire/internal failure
- `503` unavailable

A grant is single-use. A lost response may still mean the Controller committed
the grant; this is not exactly-once execution.

### `POST /api/v1/worker/result`

Request: all Start identifiers, fresh `worker_result` nonce/signature, `success`,
optional `output`, `latency_ms`, `error_code`, `error_message`.
Success `200`: `ResultReceipt` (`task_id`, `attempt_id`, `worker_id`,
`controller_epoch`, `status`, `task_version`, `result_digest`, `accepted_at`),
`Cache-Control: no-store`.

Errors: `401`, `404`, `409`, `410`, `413`, `422`, `500`, `503`.
Matching duplicate result returns original Receipt; conflicting result is
rejected. Old-epoch/historical Attempt requests are rejected.

## 7. Recovery management

### `GET /api/v1/recovery/status`

Admin. Returns:

- `active`
- `controller_epoch`
- `execution_state`
- `queue_waiting_reason`
- `recovered_queued_task_count`
- aggregate `recovery_admission`
- per-Worker admission state/confirmation/heartbeat timestamps

Errors: `401`, `503` recovery services unavailable.

### `POST /api/v1/recovery/workers/{worker_id}/confirm-drained`

Admin. Lifecycle-scoped operator attestation for an isolated recovered Worker.

Request:

```json
{
  "controller_epoch": "<current-epoch-uuid>",
  "confirmed": true,
  "reason": "old Worker process stopped by operator"
}
```

`confirm_drained: true` or `drain_confirmed: true` is accepted as the explicit
confirmation field.

Success `200` response: `worker_id`, `controller_epoch`, `admission_state`,
`drain_confirmed`, `heartbeat_required`, `confirmed_at`, `message`.

Errors:

- `401` admin required
- `404` Worker not found
- `409` stale epoch, not isolated, active conflicting execution, or inactive
  recovery admission
- `422` missing explicit confirmation/malformed request
- `503` recovery services unavailable

Confirmation requires a new authenticated heartbeat afterward. Confirmation is
not durable and cannot be reused in another Controller lifecycle. Audit failure
after a committed confirmation returns `500` with
`audit_write_failed_after_commit`; isolation remains in effect until the required
heartbeat and normal policy checks succeed.

## 8. Error and cache conventions

- Security-sensitive task/start/result/cancellation responses use
  `Cache-Control: no-store`.
- Trust errors use a structured `detail` object with stable `code` and safe
  `message`; other routes generally use a safe string `detail`.
- Payloads, raw tokens, Worker secrets, HMAC signatures, nonces and detailed
  audit history are not returned in public errors.
- Audit-failure codes: `audit_unavailable` and
  `audit_write_failed_after_commit`.

## 9. Not implemented

- Public Task submission/end-user portal.
- Public audit-history query API.
- Controller shutdown/restart HTTP control endpoint.
- Distributed Controller/consensus API.
- Task retry/resumption endpoint.
- Worker protocol changes for Stage 5.
