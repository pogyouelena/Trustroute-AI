# TrustRoute AI

## Worker credentials

Give each Worker its own secret in `TRUSTROUTE_NODE_SECRETS`. If the process environment sets this variable, it replaces the `.env` mapping. The Controller reads the effective mapping at startup. To revoke or rotate a Worker credential, remove or replace its entry in the effective configuration and restart the Controller. A Worker receiving a replacement secret must update its local configuration before reconnecting. An administrator's node trust revocation controls execution authorization independently of the Worker credential.

`POST /api/v1/worker/challenge` issues a nonce for `worker_poll`, `worker_start`, or `worker_result` when the requested Worker ID is registered and has a configured credential. Issuing a nonce grants no execution access. Pending challenge limits bound stored nonces, but unauthenticated callers can still fill available slots. Rate limiting is a separate control. Remote execution deployments must require HTTPS. Use loopback for HTTP smoke tests.

## Worker Challenge → Poll → Start

1. Request a fresh `worker_poll` nonce from `POST /api/v1/worker/challenge`. Sign the JSON object with `node_id` and `nonce` and send it with its `signature` to `POST /api/v1/worker/poll`. HTTP `200` returns `task_id`, `attempt_id`, `controller_epoch`, and `expires_at`. HTTP `204` has an empty body and means the Worker has no eligible offer.
2. Request a separate `worker_start` nonce. Send `node_id`, `nonce`, `task_id`, `attempt_id`, `controller_epoch`, and `signature` to `POST /api/v1/worker/start`. Copy the task, attempt, and epoch identifiers from the Poll response.
3. A successful Start returns HTTP `200` with `offer` metadata and the authorized `request`, including its payload. Start responses carry `Cache-Control: no-store`.

For either operation, call `execution_body_digest()` on the complete JSON object before adding the top-level `signature`, then call `create_signature()` with the corresponding nonce and purpose. JSON signing uses UTF-8, sorted keys, compact separators, and unique keys at every level. The server verifies the original submitted body and omits only the top-level signature from its digest. HMAC authenticates request content. It provides no encryption, so remote Worker traffic requires HTTPS.

Start checks ownership, controller epoch, task and attempt state, current node trust and runtime, the selected trust version, and the attempt deadline. An offer can become stale after Poll. If trust is revoked before Start is authorized, the Worker receives no payload. A grant already committed before revocation follows the existing execution lifecycle.

Start request bodies are limited to 4,096 bytes. The complete serialized grant must fit within 1 MiB and 32 levels of JSON containers. Payloads must contain only JSON-native values with string object keys, valid Unicode, and finite numbers. Unsupported Python values, cycles, or excess size or depth cause a server error before `RUNNING` is published.

Start returns `401` for authentication failures, `403` for authorization denials, `404` for missing or foreign attempts, `409` for a stale epoch or invalid lifecycle transition, and `410` for expired owned attempts. It returns `413` for oversized requests, `422` for invalid JSON or fields, `500` for wire preparation or internal failures, and `503` when an application service is unavailable. Errors omit payloads, proofs, and internal diagnostics.

Start grants are single-use. Replaying the same nonce yields `401`, and a second Start with a fresh nonce yields `409` while the granted attempt is active. The Controller can commit a grant even when the Worker never receives the response. HTTP delivery provides no exactly-once execution guarantee. The Controller does not automatically issue another grant or requeue the task after a lost response.
