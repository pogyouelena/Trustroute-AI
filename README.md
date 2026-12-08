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

## Submit a Worker result

After an authorized Start, request a fresh `worker_result` nonce and submit to `POST /api/v1/worker/result`. The request requires `node_id`, `nonce`, `signature`, `task_id`, `attempt_id`, `controller_epoch`, and a JSON boolean `success`. Use the assignment identifiers from the Start grant. `output`, `latency_ms`, `error_code`, and `error_message` are optional subject to the result rules. Latency must be finite and nonnegative. The limits are 100 characters for `error_code` before trimming and 1,024 characters for `error_message`.

For a successful computation, the result fields can be `{"success":true,"output":{"prediction":"positive"},"latency_ms":125.5}`. A computation failure requires an `error_code`, and output must be omitted or `null`. For example, send `{"success":false,"output":null,"error_code":"inference_failed","error_message":"Worker computation failed"}`. Add the identifiers and proof fields to either example. A successful result cannot include non-null error diagnostics.

Call `execution_body_digest()` with every supplied field before adding the top-level `signature`. Then call `create_signature()` with the Worker ID, fresh nonce, Worker secret, purpose `worker_result`, and that digest. Attach the resulting signature and send the JSON. Nested fields named `signature` are ordinary signed data. The complete streamed request and its canonical JSON must each fit within 1 MiB, including the authentication envelope. JSON allows at most 32 levels of objects or arrays, counting the root object. Duplicate keys, invalid Unicode, and non-finite numbers are rejected.

HTTP `200` means the Controller accepted the result. The `ResultReceipt` contains `task_id`, `attempt_id`, `worker_id`, `controller_epoch`, `status` (`completed` or `failed`), `task_version`, `result_digest`, and UTC `accepted_at`. Response bodies omit Worker output and diagnostics. Result responses carry `Cache-Control: no-store`. A receipt with status `failed` reports an authenticated computation failure. An HTTP `401` reports an authentication failure.

| HTTP status | Result submission outcome |
|---|---|
| `200` | New result accepted or original receipt returned |
| `401` | Authentication failed, including nonce replay |
| `404` | Attempt missing or assignment does not match |
| `409` | Stale controller epoch, invalid lifecycle, or conflicting result |
| `410` | First result arrived at or after the owned attempt's deadline |
| `413` | Raw or canonical body exceeded 1 MiB |
| `422` | Invalid JSON or request fields |
| `500` / `503` | Internal failure or shared service unavailable |

An identical accepted result retried with a fresh valid proof returns its original receipt, even after the attempt deadline. A conflicting result returns `409` and preserves the first result. A Worker may submit a result from an active grant after its node goes offline or its trust is revoked. Revocation still blocks new grants.

Receipts and accepted results are held in the Controller process and are lost on restart. Use HTTPS for remote Workers. HMAC authenticates the sender and signed content, and the receipt digest identifies the accepted result. Neither provides independent evidence that the Worker performed the computation correctly.

## Worker execution client

`worker/execution_client.py` provides the standalone, heartbeat-independent execution client. It reaches the Controller only through a transport with a `request()` method and reuses the existing canonical JSON digest and `create_signature()` helpers; it never imports Controller registries. Every execution operation obtains its own fresh one-time challenge. The signed body includes every field except the top-level `signature`, including nested fields that happen to be named `signature`.

```python
from backend.models.execution import ExecutionResponse
from worker.config import load_worker_config
from worker.execution_client import WorkerExecutionClient

client = WorkerExecutionClient.from_worker_config(load_worker_config())

offer = client.poll()                    # validated PollOffer, or None for HTTP 204
if offer is not None:
    grant = client.start(offer)          # fully validated ExecutionRequest
    result = ExecutionResponse(
        task_id=grant.request.task_id,
        attempt_id=grant.offer.attempt_id,
        controller_epoch=grant.offer.controller_epoch,
        success=True,
        output={"labels": ["positive"]},
        latency_ms=12.5,
    )
    receipt = client.submit_result_with_retry(result)
```

- `request_challenge(purpose)` requests and validates one nonce for `worker_poll`, `worker_start`, or `worker_result`. Holding a nonce is not an execution grant.
- `poll()` is read-only, returns a strict `PollOffer`, and returns `None` for HTTP `204`. It never calls Start.
- `start(offer)` validates the grant's task, attempt, epoch, Worker, expiry, and bounded JSON payload before returning it. A 5xx from the Start POST, a lost response, or an invalid grant raises `StartOutcomeUnknown`. The Controller may already have committed the grant. The `before_send` hook can prevent the POST after the challenge completes if the Worker is stopping or awaiting heartbeat verification.
- `submit_result(result)` freezes an independent snapshot, validates it against the wire limits, submits once with a fresh challenge, and validates the receipt. `submit_result_with_retry(result, max_attempts=3)` (maximum 5) only retries idempotent cases such as `ResultOutcomeUnknown`, rate limiting, and service unavailability. Every attempt uses a fresh `worker_result` challenge for the identical frozen result; `409` conflicts and other definitive rejections are never retried.
- A receipt is the Controller's acceptance acknowledgement, not proof that the computation was correct. The client verifies `task_id`, `attempt_id`, `worker_id`, `controller_epoch`, `status`, `task_version`, `result_digest` (against `ExecutionResponse.result_digest()`), and `accepted_at`. A mismatched receipt raises `ReceiptValidationError` and must not be treated as confirmation that the result was accepted.
- Failures are classified as transport errors (`WorkerConnectTimeout`/`WorkerConnectError` before the request is sent, `WorkerReadTimeout`/`WorkerRequestSendError` after it), authentication, authorization, attempt-not-found, attempt-expired, conflict, request-rejected, rate-limited, service-unavailable, protocol, and receipt-validation errors. HTTP `401` is reported as a credential or registration configuration problem rather than merged with other failures.
- `HttpTransport` requires HTTPS for remote Controllers, permits plain HTTP only for loopback, keeps certificate and hostname verification enabled (no option disables it), never follows redirects, separates connect and read timeouts, preserves every HTTP status, and bounds response bodies to 1 MiB by default. Its `post()` method retains the original registration/heartbeat contract.

## Standalone Worker execution loop

The existing `python -m worker.agent` entry point remains registration and heartbeat only. To enable execution, configure explicit local handlers with a `HandlerRegistry`, inject an explicit `CapabilityPolicy`, and pass both with an execution transport to `WorkerAgent`, then call `run_forever()`. There is no implicit production capability allowlist: execution mode rejects a missing or invalid policy. With the built-in `HttpTransport`, registration, heartbeat, and execution can share a transport configured once at startup. Each request owns and closes its own connection. Custom shared transports must support concurrent requests.

```python
from backend.models.task import TaskType
from backend.monitoring.resource_monitor import ResourceMonitor
from worker.agent import WorkerAgent
from worker.capability_validation import CapabilityPolicy
from worker.config import load_worker_config
from worker.executor import ExecutionError, ExecutionOutcome
from worker.handler_registry import HandlerRegistry, HandlerSpec
from worker.transport import HttpTransport


def count_items(grant):
    payload = grant.request.payload
    if not isinstance(payload, dict) or not isinstance(payload.get("items"), list):
        raise ExecutionError("invalid input")
    return ExecutionOutcome(success=True, output={"count": len(payload["items"])})


def validate_items(grant):
    payload = grant.request.payload
    if not isinstance(payload, dict) or not isinstance(payload.get("items"), list):
        raise ValueError("items are required")


registry = HandlerRegistry([
    HandlerSpec(
        task_type=TaskType.CLASSIFICATION,
        capabilities=("classification",),
        handler=count_items,
        validate_input=validate_items,
    ),
])
policy = CapabilityPolicy({
    TaskType.CLASSIFICATION: ("classification",),
})
config = load_worker_config()
transport = HttpTransport(config.controller_url, timeout=config.http_timeout)
monitor = ResourceMonitor(gpu_index=config.gpu_index)
agent = WorkerAgent(
    config.identity, config.secret, transport.post, monitor.get_all_metrics,
    interval=config.heartbeat_interval,
    handler_registry=registry,
    capability_policy=policy,
    execution_transport=transport,
)
agent.run_forever()
```

`CapabilityValidator` consumes the Registry's fixed startup-ready snapshot and the policy. Only task types whose handler, startup evidence, binding, and declared labels pass validation become `VerifiedCapabilities`. The signed `NodeIdentity.capabilities` is exactly the sorted, de-duplicated verified labels; it never inherits static `NodeType` defaults or unverified handler labels. The execution whitelist is the verified task-type set derived from the same snapshot. A handler rejected by the policy, an unregistered task type, or a handler added to the `HandlerRegistry` catalog after construction is never executable by the current agent. To add capabilities, construct a new Worker and register again; the Controller must no longer hold the previous identity for that node ID (the in-memory registry survives only until a Controller restart, and a duplicate registration or changed identity is rejected by the existing protocol).

`HandlerSpec` entries carry the task type, capability tags, a validated resource requirement descriptor, and optional initialization, health check, and input validation callables. Duplicate task type mappings raise `HandlerConfigurationError` before any handler runs; initialization or health check failures are isolated to that handler while independent ready handlers continue.

The first signed registration POST is health-gated: after the registration Challenge exchange and before the POST is sent, the verified handlers' current health is checked again. If a declared handler is unhealthy, no registration POST is sent; the existing heartbeat retry loop waits and retries until the handlers recover. Once a registration POST may have reached the Controller, the identity and verified capability declaration are frozen: timeouts, lost responses, and connection failures during the POST are retried with exactly the same `NodeIdentity`, even if handler health changes. Health changes never rewrite an already-sent registration identity.

Readiness is evaluated again before each Poll, before a Start transition, and inside the client's `before_send` guard immediately before the signed Start POST, but only for handlers in the verified declaration. An unverified handler cannot pause admission. If a verified handler becomes unhealthy, the Worker stops new Poll and Start operations and backs off; when all verified handlers recover, Poll resumes automatically without re-registering or changing the identity. An already authorized computation and unresolved Result continue through the existing lifecycle and are not gated by handler health. Health loss does not stop heartbeats, does not trigger Controller redispatch, and does not notify the Controller: the Controller may keep treating the node as eligible until its runtime or trust state changes.

The legacy `executor=` parameter remains for compatibility, but execution mode only accepts a `HandlerExecutor` bound to a real `HandlerRegistry` (for example `executor=HandlerExecutor.from_registry(registry)`). If the policy rejects some startup-ready handlers, build the bound executor for the verified subset, for example `HandlerExecutor.from_registry(registry, task_types=(TaskType.CLASSIFICATION,))`. Bare `execute()` objects, an executor bound to a different Registry, an executor containing handlers not verified by the policy, and execution without a `CapabilityPolicy` are rejected with a configuration error. The legacy path never falls back to static identity capabilities; migrate old executors to `HandlerSpec` entries plus a Registry and policy.

Input validators run after the Start grant is fully authorized and before the handler. Unsupported task types and rejected input follow the existing failure-result and receipt flow with fixed failure codes (`unsupported_task_type`, `invalid_task_input`); the computation handler is not invoked.

The loop binds the result to the grant and measures latency with a monotonic clock. Handler failures and invalid or oversized output produce fixed failure codes. Execution status is local and does not change reported metrics, capabilities, trust, or Controller lifecycle state.

Explicit `required_capabilities` are recommended on tasks. A task with an empty capability requirement can be routed to a Worker without a matching verified handler; the failure-result flow then reports `unsupported_task_type`.

The agent verifies registration and the first signed heartbeat before Poll. Heartbeats continue on their own thread while computation or Result submission blocks. A transient heartbeat failure pauses new Poll and Start operations while the agent reconnects. Fatal heartbeat authentication, identity, or protocol errors stop execution, as does an execution `401` received before heartbeat detects a Controller restart.

`WorkerExecutionConfig` provides programmatic settings. Defaults are a one-second idle Poll interval and exponential backoff from 0.5 to eight seconds. It permits three attempts in the first Result submission batch and two later recovery cycles with one attempt each. `WorkerExecutionLoop.run_once()` runs one iteration without waiting between cycles. `run()` applies interruptible Poll and recovery delays.

The loop handles one grant or unresolved result at a time. It remembers granted or ambiguous attempts by Controller epoch and attempt ID. The default tracking limit is 4,096 entries. It stops at capacity instead of evicting an entry that could allow a duplicate. A known pre-send connection failure can be followed by a fresh Poll. An ambiguous Start cannot be resent for that attempt in the running process.

If Result submission is unconfirmed, the Worker retains one independent, validated result snapshot in memory and never recomputes it. Every retry submits the same result with fresh authentication. A matching receipt clears the pending snapshot. Recovery exhaustion, conflict, missing or expired attempts, and invalid receipts stop the loop with a local reason and retain the snapshot. Those responses do not establish what happened to an earlier unconfirmed submission. Restart loses pending results and the attempt tracking set.

`agent.request_stop()` and Ctrl+C in the managed agent interrupt waits and stop new Poll or Start operations. A Poll already sent can finish, and an offer received during shutdown is ignored. A Start challenge can finish without sending the Start POST. A Start already sent can return a verified grant, which the Worker processes before shutdown. An authorized computation can finish and submit its final bounded Result batch. Shutdown interrupts retry delays, allows an in-flight submission to finish, and preserves any unresolved pending result without starting a new recovery cycle. Heartbeat remains active through the normal drain, then both owned threads are joined. A fatal heartbeat identity failure prevents a newly returned grant from reaching the executor. An indefinitely blocked synchronous handler can delay shutdown indefinitely.

## CPU sentiment classification handler

`worker/handlers/cpu_classification.py` provides the first real local computation handler, `CpuSentimentClassificationHandler`, for `TaskType.CLASSIFICATION`. It is a deterministic rule-based English lexicon classifier implemented with the Python standard library. It is not a trained machine-learning model and not an LLM: it downloads no model, uses no GPU, calls no external API, and performs no file access, subprocess creation, or dynamic code execution.

Input schema version 1 (unknown fields are rejected):

```json
{"schema_version": 1, "text": "The service is excellent and reliable."}
```

- `schema_version` must be the integer `1`; `true` and `"1"` are rejected.
- `text` must be a non-empty string of at most 16 KiB UTF-8 and at most 512 tokens.
- Invalid Unicode, unknown or missing fields, oversized text, and excess token counts raise the existing `InvalidTaskInput`. The Worker then submits the existing `invalid_task_input` failure Result and the computation routine does not run. Raw input is never logged or included in error messages.

Output schema version 1:

```json
{
  "schema_version": 1,
  "label": "positive",
  "scores": {"positive": 2, "negative": 0},
  "token_count": 6,
  "matched_terms": {"positive": ["excellent", "reliable"], "negative": []},
  "method": "cpu_lexicon_v1"
}
```

Algorithm: lowercase the text, tokenize ASCII English words with a regular expression, and count exact-word hits against a fixed positive set (`good, great, excellent, happy, love, useful, reliable, fast, safe, success`) and negative set (`bad, poor, terrible, unhappy, hate, useless, unreliable, slow, unsafe, failure`). More positive hits produce `positive`; more negative hits produce `negative`; a tie, including no hits, produces `neutral`. At most 10 distinct matched terms are reported per polarity. Identical input always produces identical output, and the output never contains the original text.

Register and run it through the explicit factories (no capability is enabled implicitly):

```python
from backend.monitoring.resource_monitor import ResourceMonitor
from worker.agent import WorkerAgent
from worker.config import load_worker_config
from worker.handlers import (
    create_cpu_capability_policy,
    create_cpu_handler_registry,
)
from worker.transport import HttpTransport

registry = create_cpu_handler_registry()   # CLASSIFICATION handler only
policy = create_cpu_capability_policy()    # classification + cpu_compute

config = load_worker_config()
transport = HttpTransport(config.controller_url, timeout=config.http_timeout)
monitor = ResourceMonitor(gpu_index=config.gpu_index)
agent = WorkerAgent(
    config.identity, config.secret, transport.post, monitor.get_all_metrics,
    interval=config.heartbeat_interval,
    handler_registry=registry,
    capability_policy=policy,
    execution_transport=transport,
)
agent.run_forever()
```

The verified signed identity declares exactly the task capability `classification` and the resource capability `cpu_compute`. Until a public submission API exists, a task can be created through the Controller-side trusted `TaskService`:

```python
task = app.state.task_service.submit_task(TaskRequest(
    task_type=TaskType.CLASSIFICATION,
    required_capabilities=["classification"],
    payload={"schema_version": 1, "text": "The service is excellent and reliable."},
))
```

The Scheduler then selects the Worker; `Poll → Start → CPU computation → Result` returns a `ResultReceipt` (verified with its digest binding) and the Controller task reaches `COMPLETED`. The complete chain is exercised over the real Worker HTTP APIs in `tests/test_cpu_classification_handler.py`.

## GPU embedding handler (CUDA)

`worker/handlers/gpu_embedding.py` provides `GpuEmbeddingHandler`, the first real GPU compute capability, for `TaskType.EMBEDDING`. It runs the multilingual `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` Transformer encoder on an NVIDIA CUDA device and returns 384-dimensional L2-normalized sentence embeddings (mean pooling over token embeddings with the attention mask). It is not an LLM prompt/response flow.

GPU dependencies are optional and separate from the CPU Worker requirements. The versions verified on the development machine are in `requirements-gpu.txt` (PyTorch 2.11.0+cu128, Transformers 5.24.0, CUDA 12.8 runtime, Python 3.14.7):

```powershell
python -m pip install -r requirements-gpu.txt `
    --extra-index-url https://download.pytorch.org/whl/cu128
```

PyTorch and Transformers are imported lazily by `initialize()`; importing `worker.handlers` never downloads or loads a model and does not require the GPU packages. The first initialization downloads the model from the Hugging Face Hub into the local Hugging Face cache (roughly 470 MB). Use `TRUSTROUTE_GPU_MODEL_CACHE` or the `cache_dir=` factory argument to select a configured cache directory, and `TRUSTROUTE_GPU_EMBEDDING_MODEL` or `model_name=` to select a compatible model. The model is loaded exactly once per Handler instance and kept on CUDA.

Input schema version 1 (unknown fields are rejected):

```json
{
  "schema_version": 1,
  "texts": [
    "TrustRoute AI distributes trusted computing tasks.",
    "可信计算节点负责执行 AI 推理任务。"
  ]
}
```

- `schema_version` must be the integer `1`; `true` and `"1"` are rejected.
- `texts` must be a non-empty list of at most 8 non-empty strings.
- Each text must be at most 8,192 UTF-8 bytes and at most 128 model tokens. Over-limit tokenization is rejected explicitly; inputs are never silently truncated.
- Invalid Unicode, unknown or missing fields, oversized batches, and oversized texts raise `InvalidTaskInput`, which produces the existing `invalid_task_input` failure Result and never reaches CUDA.

Output schema version 1 (each input text gets one complete 384-value finite vector):

```json
{
  "schema_version": 1,
  "model": "paraphrase-multilingual-MiniLM-L12-v2",
  "dimensions": 384,
  "normalized": true,
  "device": "cuda",
  "embeddings": [[0.012, -0.023, 0.034]]
}
```

The original input text is never returned. CUDA OOM is caught, the CUDA cache is cleared, and the existing execution-failure Result path is used; the Worker never falls back to CPU inference.

Run a GPU Worker with the explicit factories:

```python
from backend.monitoring.resource_monitor import ResourceMonitor
from worker.agent import WorkerAgent
from worker.config import load_worker_config
from worker.handlers import (
    create_gpu_embedding_capability_policy,
    create_gpu_embedding_handler_registry,
)
from worker.transport import HttpTransport

registry = create_gpu_embedding_handler_registry()  # loads the model onto CUDA
policy = create_gpu_embedding_capability_policy()   # embedding + gpu_compute

config = load_worker_config()
transport = HttpTransport(config.controller_url, timeout=config.http_timeout)
monitor = ResourceMonitor(gpu_index=config.gpu_index)
agent = WorkerAgent(
    config.identity, config.secret, transport.post, monitor.get_all_metrics,
    interval=config.heartbeat_interval,
    handler_registry=registry,
    capability_policy=policy,
    execution_transport=transport,
)
agent.run_forever()
```

The GPU Worker's verified signed identity declares exactly the task capability `embedding` and the resource capability `gpu_compute`. A CPU Worker declares `classification` and `cpu_compute`; it is never selected for an EMBEDDING task that requires `embedding` and `gpu_compute`. Until a public submission API exists, a GPU task can be created through the trusted Controller-side `TaskService`:

```python
task = app.state.task_service.submit_task(TaskRequest(
    task_type=TaskType.EMBEDDING,
    required_capabilities=["embedding", "gpu_compute"],
    payload={
        "schema_version": 1,
        "texts": [
            "TrustRoute AI distributes trusted computing tasks.",
            "可信计算节点负责执行 AI 推理任务。",
        ],
    },
))
```

The Scheduler selects the GPU Worker; `Poll → Start → CUDA embedding inference → Result → Receipt` completes the Controller task as `COMPLETED`. The full chain and CPU/GPU isolation are exercised over the real Worker HTTP APIs in `tests/test_gpu_embedding_handler.py` on a CUDA-enabled interpreter.

**CUDA unavailable / initialization failure:** the Handler fails closed. `torch.cuda.is_available()` is checked first, the model is moved only to an explicit CUDA device, and the actual parameter devices are re-verified. Any failure excludes the handler from the Registry's fixed ready snapshot, so the Worker advertises no `embedding`/`gpu_compute` capability and admits no GPU task; model-loading failures are never downgraded to CPU. Heartbeat and runtime state remain independent of Handler health.

**Memory:** the development target is an NVIDIA GeForce RTX 5060 Laptop GPU with 8 GB VRAM (measured CUDA device: capability 12.0, CUDA runtime 12.8). The fp32 model weights are roughly 0.5 GB; the Handler declares a 2 GB minimum GPU memory requirement and batches at most 8 short texts. CUDA out-of-memory returns a safe failure Result instead of crashing the Worker.

## Cloud LLM handler (Chat Completions)

`worker/handlers/cloud_llm.py` provides `CloudLlmHandler`, a real text-generation capability for the existing `TaskType.LLM_INFERENCE` (no new TaskType was added). It calls an **OpenAI-compatible Chat Completions** endpoint (`POST {base_url}/chat/completions`) configured exclusively by the Worker administrator. No LLM SDK was added: the production provider uses the Python standard library `http.client` with verified TLS, bounded reads, explicit timeouts, and no redirect following. CPU and GPU Workers are unaffected.

### API configuration (environment variables)

| Variable | Required | Default | Purpose |
|---|---|---|---|
| `TRUSTROUTE_LLM_BASE_URL` | yes | — | API root, e.g. `https://api.openai.com/v1`; remote endpoints must be HTTPS |
| `TRUSTROUTE_LLM_API_KEY` | yes | — | Bearer API key; never put it in task payloads, code, or README examples |
| `TRUSTROUTE_LLM_MODEL` | yes | — | Provider model name sent in every request |
| `TRUSTROUTE_LLM_TIMEOUT_SECONDS` | no | `30` | Read timeout for one request, `0 < t <= 300`; connect timeout is capped at 10 s |
| `TRUSTROUTE_LLM_MAX_OUTPUT_TOKENS` | no | `1024` | Local maximum `max_tokens`, `1..8192` |

Export these into the Worker process environment (the `.env.worker` identity file is not used for LLM credentials). Incomplete or invalid configuration fails closed. Example with a placeholder (never a real key):

```powershell
$env:TRUSTROUTE_LLM_BASE_URL = "https://api.example.com/v1"
$env:TRUSTROUTE_LLM_API_KEY  = "<inject-from-secret-manager>"
$env:TRUSTROUTE_LLM_MODEL    = "provider-model-name"
$env:TRUSTROUTE_LLM_TIMEOUT_SECONDS = "30"
$env:TRUSTROUTE_LLM_MAX_OUTPUT_TOKENS = "1024"
```

The endpoint is `https://api.example.com/v1/chat/completions`. Only loopback `http://127.0.0.1`/`localhost` URLs are accepted for plain HTTP local development; remote URLs must be HTTPS. TLS certificate and hostname verification stay enabled. The handler sends exactly one request per authorized task and never retries automatically, so a provider that may have accepted a request is not billed twice.

### Worker startup

```python
from backend.monitoring.resource_monitor import ResourceMonitor
from worker.agent import WorkerAgent
from worker.config import load_worker_config
from worker.handlers import (
    create_cloud_llm_capability_policy,
    create_cloud_llm_handler_registry,
)
from worker.transport import HttpTransport

registry = create_cloud_llm_handler_registry()  # reads and validates the environment
policy = create_cloud_llm_capability_policy()   # llm_generation + cloud_llm

config = load_worker_config()
transport = HttpTransport(config.controller_url, timeout=config.http_timeout)
monitor = ResourceMonitor(gpu_index=config.gpu_index)
agent = WorkerAgent(
    config.identity, config.secret, transport.post, monitor.get_all_metrics,
    interval=config.heartbeat_interval,
    handler_registry=registry,
    capability_policy=policy,
    execution_transport=transport,
)
agent.run_forever()
```

The verified signed identity declares exactly the task capability `llm_generation` and the resource capability `cloud_llm`. A Worker with missing/invalid LLM configuration advertises neither and never receives LLM tasks; existing CPU/GPU capabilities are unaffected.

### Input protocol (schema version 1)

```json
{
  "schema_version": 1,
  "prompt": "Explain how AI compute scheduling works.",
  "system_prompt": "You are a technical assistant.",
  "max_tokens": 512,
  "temperature": 0.3
}
```

- `schema_version` must be the integer `1` (`true` and `"1"` are rejected).
- `prompt` must be a non-empty string of at most 16 KiB UTF-8.
- `system_prompt` is optional; when present it must be a non-empty string of at most 8 KiB UTF-8.
- `max_tokens` is optional, must be a positive integer and may not exceed `TRUSTROUTE_LLM_MAX_OUTPUT_TOKENS` (default 1024; `1..8192` allowed locally).
- `temperature` is optional, must be a finite number in `0.0..2.0`.
- Unknown fields, invalid Unicode, and oversized inputs are rejected with the existing `invalid_task_input` failure Result before any provider call. The final request body is capped at 64 KiB.
- Task input cannot override the API key, endpoint, or model; those come only from the Worker environment.

The request sent to the provider is `{"model": <configured>, "messages": [system?, user], "max_tokens": <resolved>, "temperature": <if supplied>}`.

### Output protocol (schema version 1)

```json
{
  "schema_version": 1,
  "model": "configured-model",
  "text": "Generated response...",
  "usage": {
    "prompt_tokens": 20,
    "completion_tokens": 80,
    "total_tokens": 100
  },
  "finish_reason": "stop"
}
```

The provider response is strictly validated: non-object/malformed JSON, missing choices/message/content, missing or invalid `usage` (non-negative integers), non-string `finish_reason`, non-`stop` completion reasons, and oversized output (over 64 KiB of generated text) are rejected. `finish_reason: "length"` maps to an output-limit failure. The output never contains the API key, authentication headers, or the raw request.

### Error handling

Failures are mapped to sanitized `ExecutionError` subclasses and follow the existing Worker failure Result/Receipt path (`error_code: "execution_failed"`): configuration errors, authentication (401/403), request rejection (other 4xx), rate limiting (429), provider 5xx, connection failure, timeout, malformed/over-limit response, and output truncation. Error messages never include the key, request body, response body, or headers, and no automatic retry is performed.

### Submitting an LLM task

Until a public submission API exists, create the task through the trusted Controller-side `TaskService`:

```python
task = app.state.task_service.submit_task(TaskRequest(
    task_type=TaskType.LLM_INFERENCE,
    required_capabilities=["llm_generation", "cloud_llm"],
    payload={
        "schema_version": 1,
        "prompt": "Explain how AI compute scheduling works.",
        "max_tokens": 128,
        "temperature": 0.2,
    },
))
```

The Scheduler selects the Cloud LLM Worker; `Poll → Start → Chat Completions request → Result → Receipt` completes the task as `COMPLETED`. The complete chain (and the CPU/GPU isolation) is covered with a mock provider in `tests/test_cloud_llm_handler.py`, so automated tests never spend real API credits.

### Manual real-API smoke test

After exporting the environment variables with real credentials, run one real request:

```powershell
python -m scripts.cloud_llm_smoke --prompt "Explain AI compute scheduling in one sentence."
```

It prints only the model, finish reason, token usage, text length, and a short preview. The API key, endpoint headers, and raw request are never printed. There is no automatic retry.

### Security boundaries and limitations

- The API key is read only from `TRUSTROUTE_LLM_API_KEY`; it is not logged, returned, or accepted from task payloads.
- Endpoint and model are administrator-owned; task callers can only choose prompt/system prompt/output cap/temperature.
- Remote endpoints require HTTPS with certificate verification; redirects are never followed; responses are bounded to 1 MiB and requests to 64 KiB.
- Health/initialization validates configuration only and makes no paid API call; provider authentication is checked on the first authorized task.
- This MVP supports one non-streaming Chat Completions call per task. It does not implement tool calling, web search, multi-turn conversation, local token counting, or streaming; `usage` and `finish_reason` are taken from the validated provider response.
- The provider must be OpenAI-compatible; provider-specific response extensions are ignored/strictly rejected when outside the protocol above.

## Multi-Worker runtime and task orchestration (MVP)

This stage integrates the three real compute handlers into one distributed runtime. The Controller accepts authenticated tasks, selects Workers by **verified signed capabilities** (never hard-coded Worker IDs), and collects signed execution results and receipts.

### Architecture

```text
 Admin PowerShell (Bearer token)                 Workers (each own identity/secret)
            │                                              │
            ▼                                              ▼
+--------------------------------------------------+   signed HTTPS/HMAC HTTP
| Controller (FastAPI)                             |◄──────────────┐
|  Node Registry  •  Identity Auth  •  Trust       |               │
|  Runtime Manager  •  Task API /api/v1/tasks      |   CPU Worker  │  classification
|  TaskService/Queue → Execution Runner            |   GPU Worker  │  CUDA embedding
|  → Scheduler → Execution Dispatcher              |   LLM Worker  │  cloud chat completions
|  Worker Execution APIs (/challenge,/poll,/start, |               │
|  /result, /heartbeat)                            |───────────────┘
+--------------------------------------------------+   Poll → Start → Result
```

Workers pull authorized work; they cannot self-assign tasks. The Controller verifies the worker identity signature, pinned trust version, runtime eligibility, and the execution grant before accepting a result. Every completed or failed execution publishes a `ResultReceipt` bound to the task version and attempt.

### Worker profiles

| Profile | Node type | Handler | Verified capabilities | Interpreter |
|---|---|---|---|---|
| CPU | `edge_worker` | `CpuSentimentClassificationHandler` | `classification`, `cpu_compute` | project `.venv` |
| GPU | `local_gpu` | `GpuEmbeddingHandler` (real CUDA) | `embedding`, `gpu_compute` | CUDA-enabled Python (e.g. `D:\Coding\python.exe`) |
| Cloud LLM | `cloud_llm` | `CloudLlmHandler` (OpenAI-compatible) | `llm_generation`, `cloud_llm` | project `.venv` |

Startup examples are in `.env.worker.cpu.example`, `.env.worker.gpu.example`, and `.env.worker.cloud-llm.example`; copy each to `.env.worker.cpu`, `.env.worker.gpu`, `.env.worker.cloud-llm` and replace the empty `WORKER_NODE_SECRET`.

### Required Python environments

- **Controller, CPU Worker, Cloud LLM Worker:** project `.venv` from `requirements.txt` (no PyTorch required).
- **GPU Worker:** CUDA-enabled Python with the packages from `requirements-gpu.txt` (`torch 2.11.0+cu128` / CUDA runtime). The demo script itself runs under `.venv` and receives the GPU interpreter via `--gpu-python`.

### Environment configuration

Generate one unique secret per Worker:

```powershell
python -c "import secrets; print(secrets.token_hex(32))"
```

Set the Controller environment (in the shell that starts the Controller). The JSON keys must match the Worker Node IDs and each secret must be unique:

```powershell
$env:TRUSTROUTE_NODE_SECRETS = '{"demo-cpu-worker":"<cpu-secret>","demo-gpu-worker":"<gpu-secret>","demo-cloud-llm-worker":"<llm-secret>"}'
$env:TRUSTROUTE_ADMIN_ID = "platform-admin"
$env:TRUSTROUTE_ADMIN_TOKEN = "<at-least-32-char-random-token>"
```

Worker identity files (see the examples) contain `WORKER_NODE_ID`, `WORKER_NODE_NAME`, `WORKER_NODE_TYPE`, `WORKER_CONTROLLER_URL`, `WORKER_ENDPOINT`, `WORKER_NODE_SECRET`, heartbeat and timeout settings. For the Cloud LLM Worker, export the provider configuration in that Worker's shell — never in task payloads:

```powershell
$env:TRUSTROUTE_LLM_BASE_URL = "https://api.example.com/v1"
$env:TRUSTROUTE_LLM_API_KEY = "<provider-secret>"
$env:TRUSTROUTE_LLM_MODEL = "provider-model-name"
$env:TRUSTROUTE_LLM_TIMEOUT_SECONDS = "30"
$env:TRUSTROUTE_LLM_MAX_OUTPUT_TOKENS = "1024"
```

### Start the Controller

```powershell
.venv\Scripts\python.exe -m uvicorn backend.main:app --host 127.0.0.1 --port 8000
```

In another shell:

```powershell
Invoke-RestMethod -Uri "http://127.0.0.1:8000/health"
```

### Start the three Workers

Use three separate PowerShell windows, from the repository root:

```powershell
# CPU Worker
.venv\Scripts\python.exe -m scripts.run_worker --profile cpu --env-file .env.worker.cpu
```

```powershell
# GPU Worker (must use the CUDA-enabled interpreter)
D:\Coding\python.exe -m scripts.run_worker --profile gpu --env-file .env.worker.gpu
```

```powershell
# Cloud LLM Worker (LLM_* variables exported in this shell)
.venv\Scripts\python.exe -m scripts.run_worker --profile cloud-llm --env-file .env.worker.cloud-llm
```

Each Worker registers and heartbeats independently. A Worker whose Handler cannot initialize (missing CUDA/PyTorch, missing Cloud LLM configuration) **exits with code 2 and advertises no capability**; it never silently downgrades to CPU or a fake result.

### Approve trust through the existing administrative API

Workers start with pending trust and cannot receive tasks until approved:

```powershell
$adminHeaders = @{ Authorization = "Bearer $env:TRUSTROUTE_ADMIN_TOKEN" }

Invoke-RestMethod -Uri "http://127.0.0.1:8000/api/v1/nodes" |
  Select-Object @{n="node_id";e={$_.identity.node_id}},
                @{n="trust";e={$_.trust.status}},
                @{n="runtime";e={$_.runtime.status}} |
  Format-Table

$approval = @{
  expected_version = 0
  allowed_data_classes = @("public", "internal")
  expires_at = (Get-Date).ToUniversalTime().AddHours(1).ToString("o")
  reason = "MVP deployment approval"
} | ConvertTo-Json

Invoke-RestMethod -Method Post -Headers $adminHeaders -ContentType "application/json" `
  -Uri "http://127.0.0.1:8000/api/trust/nodes/demo-cpu-worker/approve" -Body $approval
Invoke-RestMethod -Method Post -Headers $adminHeaders -ContentType "application/json" `
  -Uri "http://127.0.0.1:8000/api/trust/nodes/demo-gpu-worker/approve" -Body $approval
Invoke-RestMethod -Method Post -Headers $adminHeaders -ContentType "application/json" `
  -Uri "http://127.0.0.1:8000/api/trust/nodes/demo-cloud-llm-worker/approve" -Body $approval
```

`expected_version` is the current `trust.version` shown by the node list (0 for a new node). Trust approval does not bypass Runtime checks: the Worker must also be heartbeat-online.

### Submit tasks (authenticated Task API)

```powershell
$headers = @{ Authorization = "Bearer $env:TRUSTROUTE_ADMIN_TOKEN" }

$classificationBody = @{
  task_type = "classification"
  payload = @{ schema_version = 1; text = "The service is excellent and reliable." }
} | ConvertTo-Json -Depth 6

$task = Invoke-RestMethod -Method Post -Headers $headers -ContentType "application/json" `
  -Uri "http://127.0.0.1:8000/api/v1/tasks" -Body $classificationBody
$task | Select-Object task_id, status, required_capabilities
```

```powershell
# Embedding task → GPU Worker
$embeddingBody = @{
  task_type = "embedding"
  payload = @{
    schema_version = 1
    texts = @(
      "TrustRoute AI distributes trusted computing tasks.",
      "可信计算节点负责执行 AI 推理任务。"
    )
  }
} | ConvertTo-Json -Depth 6

# LLM inference task → Cloud LLM Worker
$llmBody = @{
  task_type = "llm_inference"
  payload = @{
    schema_version = 1
    prompt = "Explain how AI compute scheduling works in one sentence."
    max_tokens = 128
    temperature = 0.2
  }
} | ConvertTo-Json -Depth 6
```

Poll status, assignment, result, and receipt:

```powershell
Invoke-RestMethod -Uri "http://127.0.0.1:8000/api/v1/tasks/$($task.task_id)" -Headers $headers |
  Select-Object task_id, status, selected_node_id, error_code

Invoke-RestMethod -Uri "http://127.0.0.1:8000/api/v1/tasks/$($task.task_id)/attempt" -Headers $headers
Invoke-RestMethod -Uri "http://127.0.0.1:8000/api/v1/tasks/$($task.task_id)/result" -Headers $headers
```

### Task API contract

| Method | Path | Purpose | Key status codes |
|---|---|---|---|
| POST | `/api/v1/tasks` | Submit classification / embedding / LLM task | 201 created, 401 admin, 413 oversized, 422 invalid, 503 unavailable |
| GET | `/api/v1/tasks/{task_id}` | Status, versions, selected Worker, error code | 200, 401, 404 |
| GET | `/api/v1/tasks/{task_id}/result` | Output plus `ResultReceipt` (terminal tasks) | 200, 401, 404, 409 not terminal |
| GET | `/api/v1/tasks/{task_id}/attempt` | Attempt, assigned Worker, pinned trust version, receipt | 200, 401, 404 no attempt |

Submission rules:

- `task_type` must be `classification`, `embedding`, or `llm_inference` (`agent_tool` is rejected in this MVP).
- `payload` must be a JSON object, at most 64 KiB; the whole request body is limited to 256 KiB; malformed or duplicate-key JSON is rejected.
- `required_capabilities` is optional. When omitted the mandatory set for the type is applied; when supplied it must include the mandatory set: `classification`; `embedding` + `gpu_compute`; `llm_generation` + `cloud_llm`.
- **Embedding submissions are always GPU tasks:** the Task API forces `requires_gpu=True` and applies a **2 GiB `min_gpu_memory_gb` floor** (the deployed CUDA embedding Handler's declared minimum). A caller may request more GPU memory, but cannot lower the floor below 2 GiB. This makes every embedding submission participate in the Secure Scheduler's VRAM capacity reservation.
- Responses never echo the payload or expose Worker secrets, signed grants, or admin credentials.

### Automatic routing

| Task type | Mandatory capabilities | Eligible Worker |
|---|---|---|
| `classification` | `classification` | CPU |
| `embedding` | `embedding`, `gpu_compute` | GPU |
| `llm_inference` | `llm_generation`, `cloud_llm` | Cloud LLM |

Routing uses the Worker's **verified signed capabilities** from its `HandlerRegistry`/`CapabilityPolicy`, not hard-coded IDs. A CPU Worker lacks the embedding and LLM labels, so it can never be selected for those tasks. The GPU and Cloud LLM Workers only publish their capabilities when their Handlers initialize successfully (CUDA/PyTorch available; LLM configuration valid). Workers whose trust is pending/revoked or whose heartbeat is stale are filtered by the existing Trust and Runtime rules and cannot receive new assignments. The integrated test `tests/test_multi_worker_integration.py` demonstrates verified-capability routing, untrusted rejection, offline rejection, and the full HTTP execution chain.

### Expected execution results

- Classification: `label="positive"`, scores with positive/negative term counts.
- Embedding: `dimensions=384`, one normalized vector per input text, model `paraphrase-multilingual-MiniLM-L12-v2`.
- LLM inference: provider response `text`, `usage`, and `finish_reason="stop"`; no API key in the output.
- Every terminal task exposes a `ResultReceipt` such as `status="completed"`, `worker_id`, `attempt_id`, and `task_version=4`.

### One-command integrated demo

The demo starts a real Controller and real Worker subprocesses, registers them, approves trust through the admin Trust API, verifies Runtime ONLINE, submits tasks, and prints selection, progress, results, and receipts. It uses no mocks: without real `TRUSTROUTE_LLM_*` credentials it reports the Cloud LLM profile as skipped instead of faking a completion.

```powershell
.venv\Scripts\python.exe -m scripts.demo_multi_worker --gpu-python D:\Coding\python.exe
```

Verified output on the development machine (RTX 5060 Laptop, real CUDA embedding; Cloud LLM skipped because no real provider credentials were configured):

```text
[TRUST] approved demo-cpu-worker
[TRUST] approved demo-gpu-worker
[RUNTIME] demo-cpu-worker: trust=trusted runtime=online capabilities=['classification', 'cpu_compute']
[RUNTIME] demo-gpu-worker: trust=trusted runtime=online capabilities=['embedding', 'gpu_compute']
[TASK] submitted classification: ... (required=['classification'])
[TASK] submitted embedding: ... (required=['embedding', 'gpu_compute'])
  [classification] selected worker: demo-cpu-worker
  [classification] result: label=positive scores={'negative': 0, 'positive': 2}
  [embedding] selected worker: demo-gpu-worker
  [embedding] result: dimensions=384 vectors=2 model=paraphrase-multilingual-MiniLM-L12-v2
  [embedding] receipt: status=completed worker=demo-gpu-worker attempt=... task_version=4
Demo complete: all scheduled tasks reached a terminal state.
```

Export the real `TRUSTROUTE_LLM_*` variables before running to include the third Cloud LLM task (a real API call).

### Common deployment errors

| Symptom | Likely cause / fix |
|---|---|
| 401 on task or trust API | `TRUSTROUTE_ADMIN_ID`/`TRUSTROUTE_ADMIN_TOKEN` are missing or do not match the Controller process environment |
| Worker registration 401 | Worker Node ID/secret is missing from the Controller `TRUSTROUTE_NODE_SECRETS` JSON. Secrets must be unique 64-hex values. |
| Task `rejected` with `no_candidates` | No Worker is eligible: trust not approved, trust revoked/expired, stale heartbeat (offline), or missing required capabilities |
| GPU Worker exits with code 2 | Wrong interpreter or no CUDA: run it with the CUDA-enabled Python and install `requirements-gpu.txt`; `torch.cuda.is_available()` must be true |
| GPU Worker runtime `degraded` | GPU metrics unavailable (e.g. `nvidia-smi` missing); a `local_gpu` Worker must report GPU utilization and VRAM |
| First GPU task slow | Embedding model downloads to the Hugging Face cache on first initialization; use `TRUSTROUTE_GPU_MODEL_CACHE` to pre-seed it |
| Cloud LLM Worker exits with code 2 | `TRUSTROUTE_LLM_BASE_URL`/`API_KEY`/`MODEL` missing or invalid; the Worker fails closed and advertises no LLM capability |
| LLM task failed (`execution_failed`) | Provider auth/rate-limit/5xx/timeout/malformed response; check the Worker log (no secrets are logged) and provider status |
| 413/422 on submission | Request body over 256 KiB, payload over 64 KiB, unknown fields, malformed JSON, invalid capability labels, or missing mandatory capabilities |
| Embedding task stays queued / rejected | GPU Worker not approved/online, or its CUDA capability was not verified because the Handler failed to initialize |
| Worker repeatedly goes offline | Heartbeat interval/timeout or Controller clock issues; keep `WORKER_HEARTBEAT_INTERVAL` between 1 and 10 and `WORKER_HTTP_TIMEOUT` positive |
| Port already in use | Start uvicorn on another port and update `WORKER_CONTROLLER_URL` in every Worker identity file |

Remaining MVP limitations: no public end-user submission portal/dashboard, Cloud LLM requests are single-shot (no retries/streaming/tools), and a Worker identity change requires a Controller restart because registered identities are fixed for the Controller process lifetime. Administrator-authenticated task cancellation is available through `POST /api/v1/tasks/{task_id}/cancel`; broader cancellation UX remains out of scope. Other production GPU/CUDA providers and LLM agent/tool features remain outside this stage. The Worker continues to require HTTPS for remote Controllers.

## Data classification and data permissions (Stage 4.3)

Task data sensitivity and Worker data authorization are separate responsibilities:

- **Classification** determines the sensitivity level of a task's data.
- **Authorization** determines which levels a trusted Worker may access (`NodeTrust.allowed_data_classes`).
- Runtime availability can neither grant nor revoke data authorization, and a permission check never modifies Trust or Runtime state.

### Four classification levels

The canonical enum is `DataClassification` in `backend/models/trust_state.py`, already used by `TaskRequest.data_class` and `NodeTrust.allowed_data_classes`. API values are lowercase and unknown values are rejected:

| Level | API value | Meaning |
|---|---|---|
| PUBLIC | `public` | Shareable with any approved Worker; default for a submission without `data_class` |
| INTERNAL | `internal` | Organization-internal data; still requires explicit Worker authorization |
| CONFIDENTIAL | `confidential` | Sensitive business or personal data |
| RESTRICTED | `restricted` | Highest sensitivity (credentials, high-impact PII, regulated data) |

There is no implicit inheritance: a Worker authorized for `restricted` is **not** automatically authorized for `confidential`, `internal`, or `public`; every level must be listed explicitly in `allowed_data_classes`. Unknown classifications are rejected with 422 by the Task API, by Trust approval, and by the underlying models; they are never silently converted to `public`. Classification is persisted on the task and returned by the status/result APIs.

### Deterministic task classifier

`backend/security/classifier.py` applies transparent, reproducible rules when a task is created (`TaskService.submit_task`):

```text
effective_data_class = max(declared_data_class, structured_metadata_class)
```

- Only **structured field names** are inspected (JSON object keys, recursively, bounded to depth 8 and 10,000 visited containers). Field values, free text, model outputs, and external services are never inspected.
- **Scanning is fail-closed.** A classification is produced only after the payload has been scanned completely within both limits:
  - maximum container depth: **8** (the payload root is depth 0);
  - maximum visited containers: **10,000**.
  - Exceeding either limit (or encountering a non-empty container below the depth limit) raises `ClassificationLimitExceeded`: the task submission is rejected with HTTP 422 and stable code `classification_scan_limit_exceeded`. No TaskRecord is created, no task is enqueued/registered, and no scheduler/dispatcher work is triggered.
  - A sensitive field found earlier in the scan never produces a partial result: if a later boundary is exceeded, classification is still refused. Empty containers beyond the depth limit contain nothing to scan and are safely skipped, so empty objects/lists do not falsely trigger rejection.
  - The error message and API response contain only the fixed limit/reason code, never payload values, field values, credentials, or the payload itself.
- Field-name rules raise the minimum classification:
  - `restricted`: `password`, `passwd`, `passphrase`, `secret`, `ssn`, `api_key`/`apiKey`, `access_token`, `private_key`, `credit_card`, `cvv`, `bank_account`, `medical_record`, and similar credential/high-impact PII names.
  - `confidential`: `email`, `phone`, `mobile`, `address`, `date_of_birth`, `user_id`, `customer_id`, and similar personal/contact identifiers.
  - `internal`: `internal`, `proprietary`, `payroll`, `invoice`, `contract`, `budget`, and similar organizational names.
- A declared higher class is preserved; a declared lower class can never downgrade a match. Example: declaring `public` for a payload containing a `password` field stores the task as `restricted`.
- Classification results expose only the resulting level and matched **field paths** (for example `records[0].contact.email`); payload values are never included. `ClassificationResult.metadata_only` is always `true`.
- **Limitation:** this is a field-name heuristic, not a content inspection. A payload whose field name is harmless but whose value contains secrets (for example `{"text": "password=hunter2"}`) remains `public`. Rules are deterministic and conservative; review them for your own data model before relying on them for compliance.

Example: a public-classified classification task with a sensitive structured field:

```powershell
$body = @{
  task_type = "classification"
  data_class = "public"
  payload = @{ schema_version = 1; text = "hello"; password = "sensitive" }
} | ConvertTo-Json -Depth 6
# The stored task reports data_class = "restricted"; the field value is never echoed.
```

### NodeTrust data authorization

`NodeTrust.allowed_data_classes` (existing field) lists the exact authorized levels. The existing approval/version workflow (`POST /api/trust/nodes/{node_id}/approve`) validates the list:

- At least one valid `DataClassification` value is required; unknown values are rejected.
- Duplicates are removed; values are stored as their lowercase enum values.
- Trust version increments on approval/revocation and is preserved in scheduling decisions and execution grants.
- Pending, untrusted, revoked, expired, or missing-expiry trust denies access. Approving a node never grants all four levels implicitly.

Example approval authorizing public and internal data only:

```powershell
$approval = @{
  expected_version = 0
  allowed_data_classes = @("public", "internal")
  expires_at = (Get-Date).ToUniversalTime().AddHours(1).ToString("o")
  reason = "Data-scope approval"
} | ConvertTo-Json
Invoke-RestMethod -Method Post -Headers $adminHeaders -ContentType "application/json" `
  -Uri "http://127.0.0.1:8000/api/trust/nodes/demo-cpu-worker/approve" -Body $approval
```

### Permission policy

`backend/security/policy.py` provides the side-effect-free decision interface:

```python
from backend.security.policy import can_access_data

decision = can_access_data(node.trust, task.data_class)  # optional now=...
if not decision.allowed:
    print(decision.reason.value)  # stable machine-readable reason
```

`PolicyDecision` contains `allowed`, `reason` (stable code), `task_data_class`, `trust_status`, `trust_version`, `allowed_data_classes`, and `expires_at`. Checks run in this fixed order; the first failure wins:

| Check | Denied reason code |
|---|---|
| Unknown/invalid task classification | `unknown_data_class` |
| Invalid trust object | `trust_state_invalid` |
| Trust status not `trusted` (pending/untrusted/revoked) | `trust_status_not_trusted` |
| Trust has no expiration | `trust_expiration_missing` |
| Trust expiration is naive/invalid | `trust_expiration_invalid` |
| Trust expired (`expires_at <= now`) | `trust_expired` |
| Authorization list malformed | `authorization_invalid` |
| Task class not explicitly authorized | `data_class_not_authorized` |
| All checks pass | `allowed` |

Examples:

```python
# Trusted, expires in 1 hour, authorized for public + internal.
decision = can_access_data(trust, DataClassification.INTERNAL)  # allowed=True, reason="allowed"
decision = can_access_data(trust, DataClassification.RESTRICTED)  # allowed=False, reason="data_class_not_authorized"
# Revoked/expired/pending trust: allowed=False, reason="trust_status_not_trusted"/"trust_expired"/...
# Unknown level such as "top-secret": allowed=False, reason="unknown_data_class"
# Runtime status is not an input: offline/busy/degraded cannot grant data access.
```

### Integration with assignment and execution

- `TaskService.submit_task` applies the classifier before storing/queueing, so ordinary Task API submissions cannot bypass classification. The effective class is then part of the scheduler's `TaskRequest`.
- `backend/scheduler/trust_filter.py` now delegates Trust + data authorization to `can_access_data`, preserving the existing reason codes used by the scheduler, offer publication (`get_offer_for_worker`), and execution-grant authorization (`_authorize_start`). No second scheduler, API, or database was added.
- A Worker without matching authorization is rejected during scheduling (visible as `data_class_not_authorized` in the scheduler decision and a rejected task if no Worker is eligible), gets no offer, and receives no new execution grant. Existing in-flight execution/result handling keeps its existing lifecycle rules.
- Trust and Runtime remain independent: a runtime heartbeat change does not modify `allowed_data_classes`, and `can_access_data` reads only Trust state.

Focused coverage lives in `tests/test_data_classification.py` and the data-classification cases in `tests/test_task_api.py`.

## Unified Policy Engine (Stage 4.4)

`backend/security/policy_engine.py` provides one deterministic, side-effect-free evaluation of whether a Worker may receive a task. It composes the existing Trust, data-authorization, Runtime, and capability rules instead of introducing a second permission or scheduling system.

### Architecture

```text
TaskRequest metadata + ComputeNode snapshots
        │
        ▼
PolicyContext (immutable, detached copies; no payload/secrets)
        │
        ▼
PolicyEngine.evaluate(context) -> PolicyEvaluation
        │  ALLOW / DENY + reason_code + policy_version + evaluated_at + checks
        ├── SchedulerEngine: candidate filtering (denied nodes are not scored/routed)
        └── ExecutionDispatcher: offer publication + Start grant authorization
```

- `PolicyContext.from_task_and_node(task, node, evaluated_at=...)` snapshots task type, required capabilities, effective data class, GPU/latency requirements, Worker identity/capabilities, NodeTrust, NodeRuntime, and one timezone-aware evaluation timestamp.
- The context intentionally excludes raw task payloads, secrets, API keys, HMAC material, and credentials.
- `PolicyEngine` is stateless and never mutates Trust, Runtime, task, attempt, or registry state.

### Decision structure

`PolicyEvaluation` is immutable and machine-readable:

| Field | Meaning |
|---|---|
| `allowed` | `True` only when every evaluated dimension allows the assignment |
| `reason_code` | Stable result code: `policy_allowed` or the first denial code |
| `policy_version` | `"4.4"` for this engine revision |
| `evaluated_at` | The single timezone-aware timestamp used for all checks |
| `checks` | Ordered `PolicyCheckResult(check, allowed, reason_code)` tuples |

Evaluation order is fixed: **context → data-class validity → trust → data authorization → runtime → capability**. The first denial stops evaluation and becomes the overall reason. ALLOW only occurs when all dimensions pass; there is no fallback ALLOW.

Individual checks and common reason codes:

| Check | ALLOW code | Example DENY codes (existing codes reused) |
|---|---|---|
| context | `context_valid` | `policy_context_invalid` |
| trust | `eligible` | `trust_status_not_trusted`, `trust_expired`, `trust_expiration_missing`, `trust_expiration_invalid`, `trust_state_invalid` |
| data | `data_class_authorized` | `unknown_data_class`, `data_class_not_authorized`, `authorization_invalid` |
| runtime | `eligible` / `eligible_busy` | `runtime_status_offline`, `runtime_status_degraded`, `gpu_metrics_unavailable`, `insufficient_gpu_memory`, `latency_requirement_not_met`, ... |
| capability | `capability_satisfied` | `required_capability_missing`, `invalid_required_capability` |

Stage 4.4 uses the existing Runtime/Trust/data reason codes rather than inventing parallel ones: the conceptual `capability_missing` / `runtime_not_eligible` outcomes are reported as `required_capability_missing` / the concrete `runtime_status_*` code respectively. Invalid capability declarations are also denied (`invalid_required_capability`), never inferred from Node ID or NodeType.

### ALLOW / DENY semantics

- **ALLOW** (`policy_allowed`): context valid, Trust `trusted` with valid future expiry, task data class explicitly authorized, Runtime `online`/`busy` with any GPU/latency requirements satisfied, and the Worker's verified identity capabilities contain every required capability.
- **DENY**: any missing/invalid input or failed dimension. Revoked/pending/untrusted/expired Trust, unauthorized data classes, offline/degraded Runtime, unknown data classes, missing capabilities, malformed context, and malformed snapshots all fail closed.
- Trust and Runtime remain independent; Runtime availability never grants data authorization, and a Trust change never rewrites Runtime state.

### Scheduler integration

`SchedulerEngine` builds one `PolicyContext` per node and calls the engine; only ALLOW candidates are scored and routed. Existing `NodeSchedulingDecision` fields and reason codes are preserved (`trust_reason_code="eligible"` plus the concrete Runtime/capability code when that dimension denies; Trust/data denials remain in the trust reason). One timestamp is used for the whole scheduling pass. The engine still rejects duplicate Node IDs and still requires a timezone-aware `now`.

### Dispatcher integration

`ExecutionDispatcher` re-evaluates the unified policy at both existing authorization boundaries:

1. **Offer publication** (`get_offer_for_worker`): a Worker whose current Trust/data/Runtime/capability state no longer allows the task receives no offer. Trust version must still match the selected attempt.
2. **Start grant** (`_authorize_start`): a fresh evaluation runs under the Worker's authorization lock before the `RUNNING` transition. A Worker that no longer satisfies policy gets no new execution grant (including changed data authorization, revoked/expired Trust, offline Runtime, or changed capabilities). The existing trust-version check remains (`trust_version_changed`).

Already-authorized computations are not interrupted by later policy changes: the policy is evaluated only for new offers/grants, while the existing attempt ownership, epoch, cancellation, deadline, result and receipt rules are unchanged.

### Security boundaries and limitations

- The engine is fail-closed, deterministic, side-effect free, and contains no DSL or LLM-based decisions.
- Contexts contain no payloads or secrets; evaluations are safe to log in a future audit stage, but this stage adds no persistence or audit subsystem.
- Data authorization keeps the Stage 4.3 exact-set semantics (no implicit hierarchy).
- Policy decisions are currently per-evaluation and in-memory; no policy history, admin UI, distributed synchronization, or resource optimization (Stage 4.5) is implemented.
- No new HTTP endpoints, dependencies, database, authentication mechanisms, or Worker HTTP protocol changes were introduced.

Focused coverage lives in `tests/test_policy_engine.py`; existing scheduler/dispatcher tests remain the regression contract for reason codes, attempt lifecycle, and result handling.

## Secure Scheduler & resource-aware assignment (Stage 4.5)

The Scheduler now separates **eligibility** from **ranking** and makes assignment capacity-safe:

```text
TaskRequest
   ↓
PolicyEngine (trust, data, runtime, capability)      # Stage 4.4, unchanged
   ↓
Resource Eligibility (actual Runtime metrics + Controller GPU reservations)
   ↓
SchedulerScorer (resource-aware ranking)
   ↓
SchedulerRouter (deterministic selection)
   ↓
ExecutionDispatcher (atomic reservation + attempt creation, dynamic revalidation)
   ↓
Worker
```

No second scheduler, Worker protocol, HMAC scheme, database, or external dependency was added.

### Resource eligibility rules

Applied only to candidates already ALLOWed by the PolicyEngine; a resource check can never override a policy DENY.

- Runtime status must remain `online`/`busy`; degraded/offline/maintenance retain the existing PolicyEngine/RuntimeFilter reason codes.
- Tasks that need GPU resources (`requires_gpu=True` or `min_gpu_memory_gb` set) require actual valid GPU metrics (`gpu_metrics_available`, total/used memory) from the Worker heartbeat. Missing metrics fail closed (`gpu_metrics_unavailable`); inconsistent metrics fail closed (`gpu_metrics_invalid`). Task API embedding submissions automatically satisfy this by forcing `requires_gpu=True` and a 2 GiB memory floor.
- Available GPU memory is computed from measured total/used MiB: `available_gib = max(0, (total_mib - used_mib) / 1024)`.
- Only the **unreserved** remainder is schedulable: a task with `min_gpu_memory_gb = X` is eligible only when `available_gib - reserved_gpu_memory_gb ≥ X`. Rejection uses the new stable code `gpu_memory_reserved`.
- Invalid reservation values fail closed (`invalid_resource_reservation`). A GPU attempt that somehow has no Controller reservation is denied at Offer and Start (`resource_reservation_missing`) and cannot obtain an execution grant; non-GPU internal attempts without reservations remain compatible because they reserve no capacity.
- Existing maximum-latency checks (`latency_requirement_not_met`, `latency_metrics_*`) and GPU memory checks from Stage 4.4 remain in force.
- Stale resource snapshots are handled by the existing heartbeat timeout: the NodeRegistry marks the Worker Runtime offline, and the PolicyEngine denies it before resources are considered.
- Resource checks use measurements and Controller reservations only; Worker ID and NodeType are never used to infer GPU capability.

### Scoring formula (existing SchedulerScorer, extended)

Two profiles are selected from the task requirements:

- **GPU profile** (task needs GPU): weights `gpu_memory 0.35`, `gpu_utilization 0.30`, `latency 0.20`, `queue_depth 0.15`.
- **CPU profile**: weights `cpu_headroom 0.35`, `memory_headroom 0.25`, `latency 0.25`, `queue_depth 0.15`.

Normalized components are on a 0–100 scale:

| Component | Formula |
|---|---|
| `gpu_memory` | available GPU GiB **after reservations**; `min(available / (2 × required), 1) × 100`, or `available / total × 100` when no memory requirement |
| `gpu_utilization` | `100 - gpu_usage` |
| `cpu_headroom` | `100 - cpu_usage` |
| `memory_headroom` | `100 - memory_usage` |
| `latency` | `100 / (1 + latency_ms / reference_ms)`; reference is `max_latency_ms` when set, otherwise `latency_reference_ms` (100 ms) |
| `queue_depth` | `100 / (1 + queue_depth)` |

Missing or invalid metrics are removed and the remaining weights are renormalized; if no usable metric remains the candidate is unscored (`reason_code="insufficient_metrics"`) and cannot be selected. If **all** candidates are unscored, the task is rejected (`no_scoreable_candidates`).

Deterministic adjustments:

- High-priority tasks (`priority > 5`) apply a bounded boost to the latency/queue weights: `1 + min(max_priority_boost, priority_latency_boost × (priority - 5))`; default priority 5 leaves the base weights unchanged.
- BUSY Workers remain eligible but receive a configurable health factor (`busy_health_factor = 0.9`) on the final score.
- Final scores are rounded to 4 decimals; the Router ranks deterministically by `(-score, latency, queue_depth, node_id)`. Equal scores therefore pick the lexicographically smallest node ID (stable tie-break).

Weights, latency reference, priority boost, and BUSY health factor are simple `ScorerConfig` values; there is no machine learning or predictive scheduling.

### Secure assignment and reservation lifecycle

`backend/services/resource_reservations.py` provides an in-memory, thread-safe `ResourceReservationRegistry`. Each reservation binds one execution attempt to a Worker and a GPU-memory quantity:

```text
ResourceReservation(attempt_id, task_id, worker_id, gpu_memory_gb, created_at)
```

Lifecycle and synchronization:

1. **Created atomically** with the execution attempt: after PolicyEngine/resource filtering and scoring, the Dispatcher enters the existing `AttemptRegistry` coordination lock, re-checks capacity against the current reservation totals, commits the reservation, and creates the attempt. Concurrent `schedule_next` calls are serialized here, so they cannot overcommit a Worker.
2. **Associated** with the exact task and attempt; reservations are never shared or transferred.
3. **Released** on attempt expiration (`execution_timeout`), task cancellation, successful result acceptance, or failed result acceptance. Release is idempotent.
4. **Never released while an attempt is RUNNING** (except its own terminal transition), so an active authorized execution cannot be invalidated by reservation cleanup.
5. **GPU attempts without a reservation fail closed:** Offer publication skips them and Start authorization raises `resource_reservation_missing`; no new execution grant is issued. All production attempts are created with reservations by `schedule_next`.
6. **No persistence:** reservations, attempts, and tasks are Controller-process memory, consistent with the existing architecture.

If a concurrent scheduling race exhausts capacity after scoring, the Dispatcher tries the next ranked candidate under the lock; if none remains, the task is rejected with `gpu_memory_reserved` instead of being assigned.

### Dynamic revalidation

The Dispatcher revalidates at the existing authorization boundaries:

- **Offer publication** (`get_offer_for_worker`): fresh PolicyEngine evaluation plus capacity revalidation against current reservations; a degraded/offline/unauthorized Worker receives no offer.
- **Start authorization** (`_authorize_start`): under the Worker authorization lock, the PolicyEngine re-evaluates Trust/data/Runtime/capability, the trust version must still match, and capacity is revalidated before the RUNNING transition and grant. Failure yields `ExecutionDenied` with the concrete reason and no execution grant.
- **Already RUNNING tasks are not interrupted or reassigned**: a later resource change does not cancel the attempt; the existing result/receipt lifecycle completes normally. Reservations remain until the terminal transition.

### Failure and rejection reason codes

Preserved from Stage 4.4 / RuntimeFilter: `trust_status_not_trusted`, `trust_expired`, `trust_expiration_missing`, `trust_expiration_invalid`, `trust_state_invalid`, `data_class_not_authorized`, `unknown_data_class`, `authorization_invalid`, `runtime_status_*`, `gpu_metrics_unavailable`, `gpu_metrics_incomplete`, `gpu_metrics_invalid`, `insufficient_gpu_memory`, `invalid_gpu_memory_requirement`, `latency_requirement_not_met`, `latency_metrics_unavailable`, `latency_metrics_invalid`, `invalid_latency_requirement`, `required_capability_missing`, `invalid_required_capability`, `no_candidates`, `no_scoreable_candidates`.

New Stage 4.5 codes:

| Code | Meaning |
|---|---|
| `gpu_memory_reserved` | Unreserved GPU memory is insufficient for a new assignment (also used as the task rejection error code when capacity is exhausted) |
| `invalid_resource_reservation` | Missing/invalid reservation total or reservation input; fail closed |
| `resource_reservation_missing` | A GPU task attempt has no Controller reservation; Offer is withheld and Start is denied |

### Example routing

- **CPU task** (`classification`, required capabilities `classification`): PolicyEngine allows a trusted CPU Worker with matching data authorization; CPU-profile scoring picks the least loaded candidate; no GPU reservations are required.
- **GPU task** (`embedding`, required capabilities `embedding` + `gpu_compute`): only trusted/online Workers with verified capabilities and measured GPU metrics pass policy. Task API submissions default to `requires_gpu=True` with a 2 GiB `min_gpu_memory_gb` floor; a caller may request more (for example 4 GiB), and at least that much unreserved GPU memory is required. The GPU profile ranks remaining capacity, utilization, latency, and queue depth.
- **Cloud LLM task** (`llm_inference`, `llm_generation` + `cloud_llm`): routed to a configured Cloud LLM Worker via the same PolicyEngine and scoring path; trust/data/runtime/capability checks are unchanged and no GPU reservation is needed.

### Known limitations

- Reservations cover GPU memory only. Task API embedding submissions always reserve at least 2 GiB; other caller-declared GPU tasks reserve their `min_gpu_memory_gb` (0 GiB when omitted). CPU/system-memory/network resources are not reserved, and internal callers that bypass the Task API can still submit GPU tasks without a memory amount (they must then go through the normal Dispatcher reservation path, which records 0 GiB).
- No preemption, migration, or reassignment of RUNNING tasks; no reservation of network/disk resources.
- Scoring is deterministic heuristic ranking, not an optimizer; all state is in-memory per Controller process (no distributed synchronization).
- Reservation/capacity checks depend on heartbeat freshness; stale Workers are excluded by Runtime status rather than by a separate snapshot-age field.
- No policy administration, quota API, or resource-request fields beyond the existing task model were added; no real Cloud LLM API calls are part of the automated tests.

Focused coverage lives in `tests/test_secure_scheduler.py`; existing scheduler, execution, Worker API, and integration suites remain the regression contract.

## SQLite database foundation (Stage 4.6.1)

`backend/database/` now contains the infrastructure for persistence. **Business-state persistence is not wired in yet** (Trust, Tasks, Attempts, Receipts, and recovery are later Stage 4.6 steps); importing the database modules has no side effects and never opens or creates a database file.

### DATABASE_URL configuration

Persistence is opt-in. `DATABASE_URL` is read by `load_database_url()` in `backend/core/config.py` (environment takes precedence over `.env`). If it is absent/blank, no database is configured; existing in-memory behavior is unchanged.

Supported forms:

| Form | Meaning |
|---|---|
| `sqlite:///./trustroute.db` | Relative path resolved against the project root |
| `sqlite:///data/trustroute.db` | Relative path resolved against the project root |
| `sqlite:///C:/data/trustroute.db` | Absolute Windows path |
| `sqlite:////opt/trustroute.db` | Absolute POSIX path |
| `sqlite:///:memory:` | Isolated in-memory SQLite database |

All other schemes (PostgreSQL, MySQL, `file://`, plain filesystem paths), authority components, query parameters, fragments, and empty paths are rejected with `DatabaseConfigurationError`. Relative/absolute paths are resolved without opening the database. `.env.example` already documents `DATABASE_URL=sqlite:///./trustroute.db`; `.gitignore` excludes SQLite files and WAL/SHM sidecars.

### Connection and transaction behavior

`Database` wraps one explicit SQLite connection:

- `connect()` / `initialize()` / `close()` with idempotent close and idempotent schema initialization.
- `sqlite3` only, no ORM or new dependency.
- `PRAGMA foreign_keys = ON`, configurable `busy_timeout`, and `synchronous = FULL` by default (or `NORMAL`).
- File databases run in WAL mode; `:memory:` databases are supported safely and are never replaced by fallback.
- One serialized connection lock; `transaction()` uses `BEGIN IMMEDIATE`, commits on success, rolls back on any exception, and rejects unsafe nested transactions.
- Schema initialization and migration are versioned with `PRAGMA user_version = 1`, created in a transaction; repeated startup verifies the schema and is idempotent. Unsupported versions, incomplete schemas, unreadable locations, WAL failures, and initialization failures fail closed — no silent in-memory fallback.

`SQLiteRepository` is the foundation for future typed repositories: it owns a `Database`, exposes `initialize()`, `schema_version`, `is_initialized`, context-managed lifecycle, and safe transactional statement helpers. It currently implements no business-state methods.

### Schema version 1

The initial base schema (JSON payloads stored as TEXT, UTC ISO-8601 timestamp strings) covers:

| Table | Purpose |
|---|---|
| `controller_state` | Single-row current Controller epoch and restart history hint |
| `nodes` | Node identity, Trust, Runtime snapshot/status, Trust version |
| `tasks` | Task request JSON, status, task version, priority, selection, result/error |
| `queue_entries` | Persisted queue priority + FIFO sequence (ordered by priority DESC, sequence ASC) |
| `attempts` | Execution attempts, epoch binding, statuses, expiry, result digest |
| `receipts` | One accepted receipt per attempt (PK/unique attempt constraint, digest) |
| `audit_events` | Append-only Trust/admin/recovery/task security audit rows (no credentials/headers) |

Useful indexes cover task status/order, queue order, attempt task/status/epoch, receipt task, and audit timestamp/action/node. Foreign keys connect tasks/attempts/receipts/queue entries to nodes and tasks; audit events remain standalone security evidence. Audit event IDs are primary keys. No API keys, node secrets, admin tokens, HMAC material, or raw authentication headers belong in any database column.

### Current limitations

- This section describes the Stage 4.6.1 infrastructure only. Later Stage 4.6 steps added Trust/Runtime/Task/Attempt/Receipt persistence, startup hydration, restart recovery, and SQLite audit writing as documented below.
- The application does not yet consume `DATABASE_URL`; there is no automatic database creation during ordinary tests or app imports.
- The current concurrency model is one Controller process with one serialized SQLite writer; multi-controller/DB synchronization is not supported.
- SQL values that will be inserted by later repository methods must be derived from the existing Pydantic models; the schema follows those model fields but does not yet provide JSON validation for every column.

Focused coverage lives in `tests/test_database.py`.

## Node, Trust & Runtime persistence (Stage 4.6.2)

`backend/database/repository.py` now implements typed node persistence, and `NodeRegistry` accepts an optional `SQLiteRepository`. Persistence remains opt-in: without a configured `DATABASE_URL`, the Controller creates no database and keeps the previous in-memory behavior.

### Repository methods

- `save_node(node)` — inserts one complete non-secret `ComputeNode` snapshot (identity, Trust, Runtime) before it is published in memory.
- `get_node(node_id)` / `list_nodes()` / `load_nodes()` — validate persisted JSON back into the existing `NodeIdentity`, `NodeTrust`, `NodeRuntime`, and `ComputeNode` models.
- `save_trust(node_id, trust, expected_version=...)` — conditional optimistic update of the Trust JSON and `trust_version`; a mismatch raises `RepositoryVersionConflict`.
- `save_runtime(node_id, runtime, last_heartbeat_at=...)` — updates only Runtime JSON/status and diagnostics; Trust and Trust version are untouched.

Persisted records are rejected as `RepositoryDataError` if JSON is corrupt, the identity key does not match, the Trust version mirror disagrees, or the Runtime status mirror disagrees. Database failures are propagated; they are never treated as success.

### Startup hydration and restart behavior

When a Controller starts with a configured database:

1. All persisted nodes are loaded and validated.
2. Identity metadata and Trust state (status, version, allowed data classes, expiry, approval metadata) are restored exactly.
3. Runtime diagnostics (metrics, last heartbeat) are retained, but **Runtime status is forced to `OFFLINE`** with reason `Controller restart; awaiting heartbeat`.
4. Heartbeat timers are reset. Recovered nodes cannot receive offers until a fresh authenticated heartbeat and the normal PolicyEngine/runtime checks pass.
5. No node is auto-approved, no Trust version is changed by restart, and Trust/Runtime remain independent.

Recovered Runtime is also written back to SQLite as OFFLINE so persisted state cannot remain executable-looking after a restart.

### Re-registration after Controller restart

A recovered node may re-register once with the same signed registration digest (all identity fields except the Controller-owned `created_at`). This preserves the existing Worker challenge/HMAC reconnection model without storing secrets. Trust and Trust version are preserved. A second duplicate registration in the same Controller lifetime is still rejected, matching the previous contract; changed identity material is rejected.

### Application lifecycle

`create_app()` accepts optional `database_url=`/`repository=` arguments and otherwise reads `DATABASE_URL`. When configured:

- the database and schema are initialized before serving; initialization failure aborts startup (no in-memory fallback);
- the NodeRegistry is hydrated and exposed through `app.state.node_registry`, with `app.state.repository`/`app.state.database` for lifecycle diagnostics;
- the execution lifespan reopens the database and re-hydrates nodes on re-entry;
- database resources are closed cleanly during shutdown.

Without `DATABASE_URL`, `app.state.repository` is `None`, existing isolated test lifespans are unchanged, and no file is created.

### Security boundaries

- Node secrets, HMAC material, API keys, and admin tokens are never passed to or stored in the repository. Worker authentication continues to use the existing environment-backed secret configuration and signed challenge/HMAC flow.
- Runtime persistence never modifies Trust; Trust updates never modify Runtime. All writes are short SQLite transactions.
- Optimistic Trust-version conflicts map to the existing `VersionConflict` behavior used by the Trust API.

### Current limitations

- Task, Attempt, Receipt, Audit, and controller-epoch persistence are later Stage 4.6 steps; active tasks are not recovered in this stage. (Stage 4.6.3 subsequently added Task/Queue persistence and encrypted task content; Attempt/Receipt/Audit/epoch persistence remain future work.)
- Runtime metrics restored after restart are diagnostic only and are always OFFLINE until a new heartbeat.
- Node removal/retention, schema migrations beyond version 1, multi-controller synchronization, and database-wide encryption for non-task data remain future work. Task payload/result encryption was added in Stage 4.6.3.
- A Controller process created but never entered through its lifespan holds an open database connection until the process exits.

Focused coverage lives in `tests/test_persistence_nodes.py`; the database foundation suite remains `tests/test_database.py`.

## Task & Queue persistence + encrypted payloads (Stage 4.6.3)

When `DATABASE_URL` is configured, queued task submissions and their queue entries are now durable. This uses the existing `tasks` and `queue_entries` schema version 1; no table recreation or schema migration was required. Task and Queue persistence is wired only when `DATABASE_URL` is present; without it the Controller keeps the original in-memory behavior and does not require an encryption key.

### Persistence dependency

Task payload encryption uses **AES-256-GCM** from the `cryptography` package:

```powershell
.venv\Scripts\python.exe -m pip install -r requirements.txt
```

`requirements.txt` pins `cryptography==46.0.3` (plus `cffi`/`pycparser`). The encryption import is lazy, so an in-memory Controller/Worker still starts if the optional dependency is not installed; database-backed task persistence fails closed.

### Required encryption key

Set exactly one Base64-encoded 32-byte key in the Controller environment:

```text
TRUSTROUTE_TASK_ENCRYPTION_KEY=<base64 32-byte key>
```

Generate a key once (do not reuse the example value, and never commit it):

```powershell
python -c "import base64, secrets; print(base64.b64encode(secrets.token_bytes(32)).decode())"
```

Key rules:

- Strict standard Base64 (`validate=True`), exactly 32 decoded bytes.
- No default, hardcoded, generated-at-runtime, or SQLite-stored key; no weak derivation.
- The key is never logged, returned by the API, or written to the database.
- If `DATABASE_URL` is configured and the key is missing or invalid, application startup fails closed. When persistence is disabled, no key is required.
- Preserve the same key across Controller restarts; persisted task payloads and results cannot be decrypted without it. Losing the key makes persisted tasks unreadable (recovery fails closed); it does not expose plaintext.
- The envelope is versioned and the AAD includes the envelope version, purpose, task ID, and task type, which leaves room for a future key-rotation/re-encryption step. This stage does **not** implement key rotation; rotate only with an explicit offline migration.

### Encrypted envelope and AAD

Each task request and task result is serialized from the canonical Pydantic models, then encrypted before SQLite sees it. The existing `request_json` / `result_json` TEXT columns hold a JSON envelope:

```json
{
  "version": 1,
  "algorithm": "AES-256-GCM",
  "purpose": "request",
  "task_id": "...",
  "task_type": "classification",
  "nonce": "<base64 12-byte random nonce>",
  "ciphertext": "<base64>"
}
```

- Nonce: `os.urandom(12)`, fresh for every write; ciphertexts of identical payloads differ.
- AAD binds version, purpose (`request`/`result`), task ID, and task type. Envelopes cannot be transplanted between tasks, purposes, or task types.
- Reading parses and validates the envelope, authenticates/decrypts with the configured key, validates the canonical `TaskRequest`/`TaskResult`, and checks row identity before returning data. Corrupt ciphertext, wrong keys, invalid nonces, invalid JSON, and AAD mismatches fail closed as persisted-record errors.
- No plaintext fallback exists: task persist/load methods require a configured cipher. User/model content (prompts, payloads, result output, error messages) is encrypted for every data class, including PUBLIC. Task ID, task type, status, priority, timestamps, selected node, and stable error codes remain non-sensitive lifecycle metadata.

### Repository boundary

Typed methods in `SQLiteRepository`:

- `save_task(record)` / `save_task_with_queue_entry(record, sequence=..., enqueued_at=...)`
- `get_task(task_id)` / `list_tasks(status=None)` / `load_tasks()`
- `update_task(record, expected_version=..., remove_queue_entry=...)`
- `update_task_and_queue(...)` / `delete_task_queue_entry(task_id)` / `delete_task(task_id)`
- `enqueue_task(...)` / `dequeue_task()` / `list_queue_entries()` / `load_pending_queue()` / `restore_queue(...)`
- `has_attempt_evidence(task_id)` (read-only recovery guard; Stage 4.6.4 now persists Attempt/Receipt rows, while restart rehydration remains Stage 4.6.5 work)

`request_json` and `result_json` are encrypted envelopes; queue entries store only task ID, priority, sequence, and enqueue time. Task and queue creation commit in one transaction; status changes and queue-entry removal happen in the same transaction as the optimistic task-version update.

### Queue ordering and atomicity

- Ordering remains **priority DESC, sequence ASC** in both memory and SQLite.
- `TaskQueue` supports explicit sequence reservation and `restore(entries)` for startup; restored sequence values preserve FIFO order, and new submissions continue after the highest restored sequence.
- Queue sequence has a database `UNIQUE` constraint; concurrent submissions through one Controller reserve distinct sequences.
- A queued task and its queue entry are inserted atomically. A queue insertion failure rolls back the task row.
- Claim/status changes are conditional on `task_version`; the task update and queue-entry deletion share one transaction.

### TaskService behavior

- Submission classifies the payload exactly as before, builds the canonical `TaskRecord` (QUEUED), atomically persists task + queue entry, commits, then publishes to the in-memory TaskRegistry and TaskQueue. Database failure prevents enqueue/registration/scheduling.
- Lifecycle transitions (FILTERING, SCHEDULED, RUNNING, COMPLETED, FAILED, REJECTED, CANCELLED, plus cancellation) persist before the in-memory record is replaced. Persistence version conflicts map to the existing `TaskVersionConflict`; database failures are never ignored.
- Task IDs, priorities, task type, classification, required capabilities, GPU requirements, and duplicate-submission protection are unchanged.
- The scheduling algorithm, PolicyEngine, Secure Scheduler, and resource-reservation semantics are unchanged.

### Restart recovery

Before the ExecutionRunner starts, the Controller loads and validates all persisted tasks and queue entries:

- Safe pending tasks: `QUEUED` with a matching queue entry, matching priority, no started/result/selected/error evidence, and no persisted attempt evidence are restored to the queue with their original sequence and priority.
- Unsafe interrupted tasks: `FILTERING`, `SCHEDULED`, `RUNNING`, or a QUEUED task with execution evidence are **not requeued**. They are marked `FAILED` with `error_code = controller_restart_execution_state_unknown`, receive a finished timestamp/version bump, and their queue entries are removed.
- `COMPLETED`, `FAILED`, `CANCELLED`, and `REJECTED` tasks keep their terminal state/error information. Completed results remain queryable through the existing Task API.
- Integrity failures abort startup before scheduling: missing task for a queue entry, invalid encrypted/JSON data, queue priority mismatch, duplicate queue sequence, non-pending terminal task in the active queue, queued task missing its queue entry, or invalid persisted task relationships.
- No automatic retry of potentially started work is performed.

### Lifecycle and API compatibility

- `create_app()` configures `TaskCipher` when persistence is enabled; missing/invalid key aborts startup. The execution lifespan initializes the database/repository, hydrates nodes, recovers/validates tasks and queue entries, and only then constructs the dispatcher and starts the runner.
- Shutdown stops the runner, completes application-managed scheduling work, and closes SQLite resources. Repeated lifespan entry reloads the same persisted state without duplicating tasks or queue entries.
- Existing Task API endpoints and authentication are unchanged: POST submission, GET status, GET result, GET attempt. Status responses expose no payload or key; historical statuses/results remain queryable after restart. Attempt/receipt data itself is not persisted in this stage.

### Current limitations

- Attempt, Receipt, execution-history and restart recovery were added by later Stage 4.6 steps; SQLite Audit persistence was added by Stage 4.6.6. In this stage, interrupted tasks cannot be resumed and are failed closed.
- No automatic retry, task migration between Controllers, or multi-controller sequence coordination.
- Key rotation and re-encryption tooling are not implemented; losing the key makes persisted task content unrecoverable.
- Cancellation API redesign, new scheduler algorithms, Worker protocol changes, and distributed controllers are out of scope.
- Queue sequence uniqueness is enforced per database; multiple Controllers sharing one SQLite file are not a supported deployment.

Focused coverage lives in `tests/test_persistence_tasks.py`; database and node suites remain `tests/test_database.py` and `tests/test_persistence_nodes.py`.

## Attempt & Receipt persistence (Stage 4.6.4)

Stage 4.6.4 persists the complete execution-attempt and result-receipt lifecycle using the existing schema version 1 `attempts` and `receipts` tables. No schema migration or second execution system was introduced. Persistence remains optional: without a configured `DATABASE_URL`, the in-memory AttemptRegistry/ExecutionDispatcher behavior is unchanged.

### Attempt persistence architecture

`SQLiteRepository` now provides typed Attempt operations:

- `save_attempt(attempt)` / `get_attempt(attempt_id)` / `list_attempts(status=..., task_id=...)` / `update_attempt(attempt, expected_status=...)` / `load_attempts()`

Persisted fields are the canonical `ExecutionAttempt` fields: `attempt_id`, `task_id`, `worker_id`, `controller_epoch`, `selected_trust_version`, status, creation/start/finish/expiry timestamps, and `result_digest`. Records are validated back through the existing Pydantic model; corrupt or illegal records raise typed repository errors. Attempt and receipt rows contain no Worker secret, HMAC material, API key, token, or authentication header.

Lifecycle updates use conditional status predicates. Only legal transitions are accepted: OFFERED → RUNNING/CANCELLED/EXPIRED, RUNNING → COMPLETED/FAILED/CANCELLED/EXPIRED; terminal attempts never return to RUNNING. Repeated repository close with the same terminal state is idempotent.

### Receipt persistence architecture

`SQLiteRepository` provides:

- `save_receipt(receipt)` / `get_receipt(attempt_id)` / `get_receipt_by_attempt(attempt_id)` / `list_receipts(task_id=...)`

The `receipts.attempt_id` primary key remains the single-acceptance guard. A receipt must bind to the persisted attempt's `task_id`, `worker_id`, and `controller_epoch`. A second independent receipt insertion is rejected; matching result retries return the original accepted receipt. Receipts also contain no credential material.

### Transaction boundaries

- **Attempt scheduling**: one SQLite transaction inserts the OFFERED Attempt, updates the Task to SCHEDULED with its expected `task_version`, and removes any active queue entry. Attempt insertion and task/queue state cannot partially commit.
- **Attempt start**: one transaction conditionally updates OFFERED → RUNNING and Task SCHEDULED → RUNNING with the expected task version. A database failure prevents RUNNING publication and prevents issuing the execution grant.
- **Result acceptance**: one transaction checks for an existing accepted Receipt, inserts the Receipt, moves the Attempt to its terminal state, moves the Task to COMPLETED/FAILED, and persists the `TaskResult` through the existing Stage 4.6.3 `TaskCipher` encryption. There is no plaintext fallback.
- **Cancellation and expiry**: one transaction conditionally closes the Attempt and applies the corresponding terminal Task transition where applicable. Repeated close is idempotent. A failed write leaves both memory state and the reservation unchanged.
- Task updates use the existing optimistic `task_version` predicate; attempt updates use status predicates. Stale versions cannot overwrite newer state.

### Dispatcher integration

`ExecutionDispatcher` accepts an optional repository (also taken from the AttemptRegistry when present) and uses persistence-aware callbacks at:

- `schedule_next()`
- Start authorization (`_authorize_start`)
- `submit_result()`
- `cancel()`
- `expire_attempts()` / expiry during start/result authorization

`get_offer_for_worker()` remains a read-only authorization view because it performs no mutation. PolicyEngine, Trust/data checks, Runtime checks, secure scheduling, GPU-memory reservations, Worker authentication, offer/start/result semantics, attempt ownership, epoch checks, and existing error codes are unchanged. The repository is never consulted to bypass an authorization boundary.

Start holds the selected node's trust lock from authorization through the SQLite write and publication of RUNNING. A revocation that acquires the lock first prevents the grant. The lock order for Start is AttemptRegistry coordination → per-node trust lock → TaskService → per-task lock → SQLite. Node trust writes take the per-node trust lock before SQLite. Heartbeats take the NodeRegistry lock and do not wait for the trust lock or execution coordination. SQLite repository operations do not acquire these application locks. SQLite writer contention is subject to the configured busy timeout. Grant encoding, network calls, scoring and Worker model execution stay outside the trust lock.

In a repository-backed AttemptRegistry, lifecycle mutations require the Dispatcher persistence callback. The callback writes the associated attempt, task and receipt where applicable in a single transaction. A result retry returns the original receipt after checking its durable attempt and task, while a conflicting digest is rejected. Repeated cancellation returns the already-cancelled Task snapshot without issuing a transition or releasing the reservation again.

The Controller validates transitions and prepares snapshots before writing SQLite. After commit, it publishes the Task, Attempt and indexes under execution coordination. If publication fails or a write exception leaves the commit outcome uncertain, the Dispatcher blocks further coordinated execution and retains the reservations. To reconcile, take this Controller out of service and inspect the durable Task, Attempt and Receipt before any redistribution of the work or reuse of its GPU capacity. SQLite remains authoritative. This stage provides no automatic reconciliation or redispatch on restart.

### Idempotency guarantees

- Duplicate Attempt IDs are rejected by the primary key and repository check.
- Duplicate Receipt insertion for one Attempt is rejected by the primary key; one Attempt never has two independently accepted Receipts.
- A matching duplicate result submission returns the original accepted Receipt and does not create a second receipt or task transition.
- A conflicting digest returns the existing `ResultConflict` behavior.
- Concurrent result submissions serialize under the AttemptRegistry coordination lock and SQLite transaction; exactly one receipt is accepted.
- A terminal Attempt cannot become RUNNING again; cancelled/expired attempts reject late results.
- A stale Task version cannot overwrite newer state.
- Matching duplicate results do not re-release an already released GPU reservation.

### Failure behavior and resource reservations

- Database failures during scheduling/start/result/cancel/expiry fail closed: no new RUNNING publication, no execution grant, no accepted receipt, and no in-memory success claim unless the transaction committed first.
- A scheduling persistence failure releases the just-created reservation; an active execution's reservation is not released by a failed terminal write.
- Reservations remain in-memory (`ResourceReservationRegistry`) and are never persisted.
- Reservation lifecycle is preserved: reserve for a scheduled attempt; keep while RUNNING; release after successful terminal persistence; release on successful cancellation/expiry; release remains idempotent.
- `attempts`/`receipts` reading methods (`load_attempts`, `list_receipts`) are prepared for Stage 4.6.5 recovery.

### Scope and known limitations

- No Controller restart recovery orchestration, Controller epoch rotation, full active-Attempt invalidation, startup recovery transaction, or automatic retry/redispatch of uncertain work in this stage. Those belong to Stage 4.6.5.
- After a Controller restart, persisted Attempt/Receipt rows are readable through repository methods but are not yet rehydrated into the AttemptRegistry/Worker API; existing Task/Queue recovery rules still apply.
- This stage does **not** provide exactly-once execution across Controller restarts. That requires Stage 4.6.5 recovery integration and Worker-side deduplication; do not claim exactly-once execution.
- Attempts and receipts are metadata-only (IDs, status, timestamps, digests); no payload encryption is needed for them. Persisted TaskResult content uses the Stage 4.6.3 encrypted TaskCipher path.
- Single Controller and one SQLite writer are still assumed; no distributed controllers or multi-writer coordination.
- Attempt history retention/deletion and receipt reclaim remain future work; SQLite Audit persistence was added by Stage 4.6.6.

Focused coverage lives in `tests/test_persistence_execution.py`; prior suites remain `tests/test_persistence_tasks.py`, `tests/test_persistence_nodes.py`, and `tests/test_database.py`.

## Atomic Controller recovery & state reconciliation (Stage 4.6.5.2)

Stage 4.6.5.2 adds **repository-level atomic recovery** on top of the existing schema version 1
tables. It does not migrate or recreate the schema, does not change the TaskCipher, Trust,
Policy, Scheduler or Worker contracts, and does not add a second execution system.

**This section describes the repository-level recovery primitive.** It was not activated in the
production FastAPI lifespan in Stage 4.6.5.2; Stage 4.6.5.3 (below) now calls it exactly once
inside the authorized application lifespan before publishing recovered services. The older
Task/Queue-only startup path is no longer used by the application lifespan.

### Recovery entry point and snapshot

`SQLiteRepository.recover_controller_state()` performs one read/validate/reconcile/epoch-rotate
sequence inside a single `Database.transaction()` and returns a detached
`ControllerRecoverySnapshot`. The snapshot contains:

- the new `controller_epoch`, `previous_controller_epoch` and `recovered_at`;
- canonical recovered `TaskRecord` values, valid restorable queue entries, historical
  `ExecutionAttempt` values and valid historical `ResultReceipt` values;
- `recovered_queued_task_count`, `failed_interrupted_task_count`,
  `closed_active_attempt_count`, `preserved_terminal_task_count`,
  `preserved_receipt_count`, and the sorted `interrupted_worker_ids` that require drain or
  reconciliation before capacity is reused.

The snapshot holds internal task payload/result models, so its `repr` intentionally exposes only
counts and identities. Do not serialize the whole object into diagnostics, logs or audit rows.

### Atomic read and validation

All of the following are read and validated inside the same transaction before any recovery
mutation:

- the singleton `controller_state`, encoded Task requests/results (no plaintext fallback),
  Task lifecycle metadata, queue entries, Attempt records and Receipt records;
- Task/queue priority and sequence consistency, safe-queue identity, unique queue entries and
  no active queue entry for a terminal Task;
- Task/Attempt/Worker relationships, the selected node and trust version, Attempt timestamps and
  controller epoch, at most one active Attempt per Task, and legal status transitions;
- Receipt-to-Attempt and Receipt-to-Task bindings, result digest equality, terminal statuses,
  Task version, accepted-at/finished-at consistency, encrypted result authentication, and the
  existing Stage 4.6.4.1 integrity helpers.

Known historical terminal Tasks that have no persisted Attempt or Receipt remain readable;
recovery never creates synthetic Attempts, Receipts or result digests. Any unexplained terminal
Task/Attempt state, orphan Receipt, result-bearing Attempt without a valid Receipt, duplicate
active Attempt, corrupt encrypted data, malformed UUID/timestamp or unknown relationship fails
closed before the epoch is rotated. Validation failures are reported through the existing typed
repository errors; the transaction is rolled back.

### Reconciliation state matrix

- **Safe QUEUED Task**: matching queue entry, no attempt/selection/start/finish/result/error
  evidence. It is restored unchanged, including identity, task version, priority, queue sequence
  and timestamps.
- **QUEUED with execution evidence**: the Task becomes `FAILED` with
  `controller_restart_execution_state_unknown`, its queue entry is removed, and a related active
  Attempt is closed `CANCELLED`.
- **FILTERING**: the Task becomes `FAILED` with the restart error code, obsolete queue entries are
  removed, and related active Attempts are closed.
- **SCHEDULED + OFFERED Attempt**: the Attempt becomes `CANCELLED`, the Task becomes `FAILED`
  with the restart error code, no Receipt or result is fabricated, and identity/Worker/selection
  metadata is preserved.
- **RUNNING + active Attempt**: the Attempt becomes `CANCELLED` (never `EXPIRED` here), the Task
  becomes `FAILED` with the restart error code, and the Worker ID is exposed for reconciliation.
- **Terminal Task + valid Receipt**: already committed terminal Tasks, Attempts and Receipts are
  preserved exactly, including versions, digests, acceptance timestamps and original epochs.
- **Legacy restart-failed Task**: a Task already `FAILED` with
  `controller_restart_execution_state_unknown` is preserved; a remaining active Attempt is closed
  `CANCELLED` without rewriting the Task version, finish time, error code or result.

Recovery timestamps are UTC-aware and monotonic with respect to the current epoch and existing
Task/Attempt timestamps, so a clock rollback cannot move `finished_at` or the new epoch backwards.
A second successful recovery may rotate the epoch again but leaves already reconciled terminal
Task/Attempt/Receipt records unchanged.

### Failure behavior and commit uncertainty

- Checkpoints exist at recovery transaction boundaries so failures can be injected after reading,
  after the first active-Attempt close, after the first Task transition, after queue removal,
  before epoch rotation and after epoch rotation. Any failure rolls back all Task, Attempt, Queue
  and epoch changes.
- Recovery does not open nested transactions; calling it inside an existing transaction raises
  `DatabaseTransactionError` before mutation.
- If the transaction body completes but the commit outcome cannot be proven,
  `ControllerRecoveryCommitUncertain` is raised instead of claiming a successful rollback. These
  flags mark commit uncertainty and require database reopen/validation:
  `commit_uncertain = True`, `requires_database_reopen = True`. Keep the Controller unavailable
  until the durable Task, Attempt, Receipt, Queue and `controller_state` rows have been inspected.
- A successful recovery call rotates the Controller epoch exactly once. The first recovery with
  no `controller_state` initializes it with `previous_epoch = None`; later calls preserve the
  immediately previous epoch. Historical Attempt/Receipt epochs are not rewritten.

### Security and scope

- Recovery performs no network/model I/O and does not log, serialize or expose payloads, keys,
  HMAC material, tokens or authentication headers. Task request/result writes continue to use the
  encrypted `TaskCipher` path only.
- Recovery does not prove that a remote Worker has stopped. There is no exactly-once execution
  guarantee across Controller restarts, no automatic retry of uncertain work, no reservation
  restoration, and no Worker drain/reconnect in this stage. SQLite Audit persistence was added
  later by Stage 4.6.6.
- Single-Controller, one-serialized-SQLite-writer operation is still assumed; multi-controller
  synchronization and schema migrations beyond version 1 remain out of scope.

Focused coverage lives in `tests/test_controller_recovery.py`; epoch tests remain
`tests/test_controller_epoch.py`, and the persistence/database suites are
`tests/test_persistence_tasks.py`, `tests/test_persistence_execution.py` and
`tests/test_database.py`.

## Recovered Controller startup & execution admission (Stage 4.6.5.3)

Stage 4.6.5.3 activates the Stage 4.6.5.2 atomic recovery transaction inside the
FastAPI lifespan. SQLite remains the source of truth. The old per-task restart
mutation path (`TaskService.recover_from_repository`) is no longer called by the
application lifespan; it remains available for direct repository/unit tests.

### Unified startup sequence

`create_app()` performs configuration validation only: it resolves the SQLite
location, probes the database connection and validates/loads the Task
encryption key. It does **not** rotate the Controller epoch, recover Tasks,
close Attempts, mutate persisted Node Runtime state, hydrate recovered state or
construct the execution stack.

For each successful lifespan startup:

1. the application-level lifecycle state claims startup ownership and rejects
   overlapping/concurrent startup or startup during shutdown;
2. for a file-backed database, an OS-exclusive single-Controller ownership lock
   is acquired on a sibling `.controller.lock` file;
3. the repository is opened and schema-initialized under that ownership;
4. `SQLiteRepository.recover_controller_state()` runs **exactly once**;
5. the committed `ControllerRecoverySnapshot` is retained;
6. persisted Nodes are hydrated with Trust preserved and Runtime forced
   `OFFLINE`;
7. all recovered Tasks are hydrated into a fresh `TaskRegistry`, and only the
   snapshot's safe QUEUED entries are restored into `TaskQueue` in their
   original priority/sequence order;
8. a new `AttemptRegistry` is created with the snapshot's committed epoch, and
   all snapshot Attempts/Receipts are placed in separate historical indexes;
9. a new empty `ResourceReservationRegistry` and the `ExecutionDispatcher` are
   constructed;
10. the recovered stack is validated and published together;
11. per-Worker recovery admission state is installed and the `ExecutionRunner`
   is started.

There is no separate epoch rotation and no second AttemptRegistry construction
for one startup. The runtime Dispatcher epoch equals the persisted epoch.

### Node, Task, Queue and history hydration

- Node identity, Trust status/version/allowed data classes/expiry and
  diagnostic Runtime metadata are restored. Runtime is always OFFLINE until a
  fresh authenticated heartbeat; stale monotonic heartbeat timers are cleared.
  Recovered Runtime state is never treated as execution authorization.
- Task records are reconstructed without lifecycle transitions, classification,
  scheduling or Task-version increments. Historical encrypted results are
  available only after successful TaskCipher authentication.
- Interrupted Tasks returned by recovery are already terminal FAILED with
  `controller_restart_execution_state_unknown`; they are never requeued or
  retried automatically.
- Historical Attempt and Receipt records preserve IDs, Task/Worker IDs,
  original `controller_epoch`, terminal status, timestamps, result digests and
  Receipt acceptance timestamps. They are never synthesized for legacy Tasks.

### Current-epoch and historical execution indexes

`AttemptRegistry` now has two deliberately separate scopes:

- the current execution index, used by Worker offers, Start, Result, expiry and
  reservations. It starts empty after recovery and contains only Attempts
  eligible for the new Controller epoch;
- a historical index, used only by explicit historical lookup methods and the
  administrator task query path.

Historical records never become Worker offers, Start/Result targets, expiry
candidates or reservation owners. Old-epoch Start/Result requests therefore
fail as unknown attempts instead of receiving a grant or mutating a historical
Task. HMAC authentication and nonce handling are unchanged.

### Administrator historical queries

The existing administrator endpoints remain the only query surface:

- `GET /api/v1/tasks/{task_id}` reads the recovered Task from `TaskService`;
- `GET /api/v1/tasks/{task_id}/attempt` reads the current Attempt first and, for
  an idle historical Task, the separate historical Attempt/Receipt index;
- `GET /api/v1/tasks/{task_id}/result` returns the committed encrypted TaskResult
  after decryption and the historical Receipt when one exists.

Historical identifiers, result digests and acceptance timestamps are preserved.
Legacy terminal Tasks with no Attempt or Receipt continue to return their
compatible responses; execution history is not fabricated. Administrator
authentication and response schemas are unchanged. No new HTTP endpoint was
added.

### Execution-admission gate (Stage 4.6.5.3 history)

Stage 4.6.5.3 originally paused all recovered scheduling globally. Stage 4.6.5.5
below replaces that temporary global pause with conservative per-Worker
recovery admission and starts the normal Runner after publication. The global
Dispatcher gate is retained only for shutdown and integrity protection.

`ControllerRecoverySnapshot.interrupted_worker_ids` only lists Workers whose
Attempts were closed by the **current** recovery call. On a later restart those
Attempts are already CANCELLED, so the snapshot's list is empty, but the
persisted Task restart error, selected Worker, and historical Attempt Worker ID
are retained. The application exposes these as
`recovery_status.suspected_interrupted_worker_ids` and keeps the historical
Attempt/Receipt index available for Stage 4.6.5.5. This is evidence for drain
admission, not proof that remote computation stopped.

### Startup failure behavior and shutdown

- A recovery validation failure or `ControllerRecoveryCommitUncertain` is never
  published. The connection is closed, ownership is released, no execution
  services are started, and the next startup must reopen and validate the
  database. An uncertain commit is not reported as a confirmed rollback.
- If Node, Task, Queue or historical-index hydration, Dispatcher construction,
  service publication or Runner startup fails after the recovery commit, the
  committed database state is retained but the incomplete in-memory stack is
  discarded, the Runner is stopped if it started, the connection is closed and
  ownership is released. A later startup reconciles the committed database
  again; no compensation deletes committed history.
- Startup while shutdown is in progress is rejected, as is concurrent startup
  on the same application.
- Shutdown pauses new scheduling/grants, lets already-admitted lifecycle work
  drain through the existing Runner task group, stops the Runner, removes
  `task_service`, `attempt_registry`, `execution_dispatcher`, `execution_runner`,
  reservation/recovery references, closes SQLite, releases ownership and then
  permits a later startup.

### Single-Controller ownership

The supported deployment remains one Controller process and one SQLite writer.
For file-backed databases an OS-exclusive lock is held for the active lifespan;
lock-file existence alone is not treated as ownership. The guard is not a
distributed lock, consensus protocol or multi-Controller feature, and
multi-Controller operation must not be advertised.

### Remaining limitations

- Controller-side recovery safety is **not** exactly-once distributed
  execution. A new Controller epoch does not stop remote computation, a fresh
  heartbeat does not prove an old execution stopped, and an empty reservation
  registry does not prove physical GPU capacity is free.
- There is no Worker drain confirmation/reconnection protocol, durable Worker
  deduplication, automatic interrupted-Task retry/redispatch, reservation
  restoration, dashboard, scheduler redesign or new Worker protocol field in
  this stage. SQLite Audit write integration was subsequently added by Stage
  4.6.6.
- The same-process `IdentityAuthenticator` nonce store survived application
  lifespan re-entry before Stage 4.6.5.4; that gap is now closed by a fresh
  challenge store per authorized startup. Complete Worker drain/reconnection
  confirmation remains future work.

Focused coverage lives in `tests/test_recovery_lifespan.py`; the existing
lifecycle suite remains `tests/test_execution_lifespan.py`, and recovery/epoch
tests remain `tests/test_controller_recovery.py` and
`tests/test_controller_epoch.py`.

## Worker execution isolation (Stage 4.6.5.4)

Stage 4.6.5.4 closes the same-application lifespan nonce gap and enforces the
current Controller epoch at the Worker execution authorization and mutation
boundaries. It does not change the Worker HTTP protocol, HMAC canonicalization,
Worker credentials, Trust state, TaskCipher, or SQLite schema version 1.

### Nonce lifecycle isolation

`IdentityAuthenticator` remains the owner of the in-memory challenge store, but
the application installs a **fresh authentication service instance for every
authorized lifespan**:

- at startup preparation, the previous instance is invalidated and a new store
  is created in the inactive state;
- it stays inactive while ownership, recovery, hydration and service
  construction are in progress, so challenges cannot be issued against a
  partially initialized stack;
- it is activated only during the synchronous automatic service publication
  step, after the recovered stack has been validated;
- at shutdown the old/current store is invalidated before admitted lifecycle
  work drains, and it is invalidated again during teardown;
- startup failure leaves the store inactive and no service stack published.

Registration, heartbeat and all Worker execution purposes share this lifecycle
store. Old nonces/challenges fail after restart or repeated lifespan entry.
Consumed nonces remain rejected. Fresh current-lifecycle challenges use the
existing TTL, purpose binding, identity binding, capacity limits and HMAC
verification without modification. Challenge/nonce material is never persisted.

### Current-epoch execution isolation

Worker execution authorization now requires all of the following at the
Dispatcher boundary:

```text
request.controller_epoch == attempt.controller_epoch
                        == active AttemptRegistry.controller_epoch
```

The active epoch is the committed epoch injected from the recovery snapshot.
The check is applied in addition to current-index Attempt lookup, authenticated
Worker identity, Task binding, selected trust version, status, deadline and
reservation checks. It does not rely only on comparing a request epoch with an
arbitrarily retrieved historical Attempt.

AttemptRegistry retains separate current and historical indexes:

- Worker Offer, Start, Result, expiry and reservation paths use the current
  index only;
- historical Attempts/Receipts are administrator-readable only and never become
  active offers, Start targets, Result targets, expiry candidates or reservation
  owners;
- historical records are not inserted into current execution indexes merely to
  make administrator queries work.

### Start and Result rejection rules

- An old proof/nonce fails authentication (HTTP 401) because the previous
  challenge store was invalidated.
- A fresh valid proof targeting a historical Attempt fails execution lookup
  (HTTP 404), so a new authentication proof cannot re-authorize old work.
- An incorrect request epoch on a known current Attempt is rejected with the
  existing 409 semantics.
- A Worker attempting another Worker's current Attempt is rejected without
  business-state mutation, payload release, Receipt exposure or reservation
  change.
- Unknown historical Attempt IDs may continue returning 404.
- Matching current-epoch duplicate Results return the original Receipt;
  conflicting digests are rejected; cancelled/expired Attempts cannot accept a
  first late Result. Historical Receipts are never returned to a Worker request
  merely because the digest matches.

### Administrator historical access

The existing administrator task, attempt and result endpoints continue to serve
historical state from the separate historical indexes. Historical Task results
are available only after authenticated TaskCipher decryption. Original Attempt
IDs, Worker IDs, controller epochs, result digests and Receipt acceptance
timestamps remain unchanged. Administrator authentication remains required.

### Temporary gate and lifecycle replacement

Historical Attempts/Receipts remain available to administrators. The temporary
global pause described for the earlier stages was replaced in Stage 4.6.5.5 by
per-Worker recovery admission.

Shutdown continues to use the existing admitted-operation drain mechanism. Old
service references cannot mutate the newly published lifecycle; the new
lifecycle receives a new authentication store and new epoch-scoped execution
stack. Concurrent lifespan startup remains rejected, and startup during
shutdown remains rejected.

### Worker behavior after a definitive Result rejection

The current Worker execution loop treats a definitive rejection of a pending
Result as a terminal local stop reason and retains the pending snapshot in
memory. A Worker that receives a 401/404/409 for an old pending Result may
therefore stop its existing execution loop according to current Worker
implementation; this stage does not change Worker retry behavior or
automatically discard pending results.

Safe operator handling:

1. Keep the affected Worker process and its logs/pending-result state available.
2. Do not replay an old Result as if it belonged to the new Controller epoch.
3. Inspect the Controller historical Task, Attempt and Receipt state, and
   determine whether the remote computation may still be running.
4. Drain or terminate the old Worker/computation through the operator process;
   a rejected Result does **not** itself stop remote computation.
5. Start a fresh Worker lifecycle only after old execution and pending-result
   ambiguity have been handled.

This is Controller-side execution isolation, not exactly-once distributed
execution and not proof that remote computation has stopped.

### Remaining limitations

- No Worker drain confirmation protocol, automatic reconnection orchestration,
  durable Worker-side deduplication, automatic Task retry/redispatch, GPU
  reservation recovery, dashboard or distributed Controller support. SQLite
  Audit write integration was added by Stage 4.6.6.
- No new Worker protocol fields or credentials and no schema migration.
- Per-Worker recovery admission is intentionally conservative and manual for
  this stage; no permanent drain allowlist or cryptographic drain proof exists.

Focused coverage lives in `tests/test_worker_epoch_isolation.py`; authentication
and Worker API suites remain `tests/test_identity.py`,
`tests/test_worker_challenge_api.py`, `tests/test_worker_poll_api.py`,
`tests/test_worker_start_api.py`, `tests/test_worker_result_api.py` and
`tests/test_worker_http_e2e.py`.

## Per-Worker recovery admission & resource recovery (Stage 4.6.5.5)

Stage 4.6.5.5 removes the temporary global recovery scheduling pause and
replaces it with a conservative **per-Worker recovery admission** layer. The
normal `ExecutionRunner` starts after a successful recovery. SQLite schema v1,
the Worker HTTP/HMAC protocol, TaskCipher, Trust/Runtime enums and the existing
Scheduler, TaskQueue, Dispatcher and ResourceReservationRegistry are reused
without parallel implementations.

### Recovery admission architecture

`backend/services/recovery_admission.py` owns a lifecycle-scoped admission
state per Worker:

- `WAITING_FOR_HEARTBEAT` — no fresh authenticated heartbeat has been observed
  in this Controller lifecycle, or a drain confirmation still requires a
  heartbeat received after the confirmation;
- `WAITING_FOR_DRAIN_CONFIRMATION` — retained historical evidence indicates the
  Worker may still be running work from an earlier Controller lifecycle;
- `ELIGIBLE` — recovery admission permits the Worker to be evaluated by the
  existing security and resource policy.

`ELIGIBLE` is **not** Trust, Runtime, policy, capability or resource
authorization. Recovery admission is independent of `TrustStatus`,
`RuntimeStatus`, `TaskStatus` and `AttemptStatus`, and it never overrides an
existing denial. A Worker can execute only when recovery admission, Trust,
Runtime, data classification, capability, GPU/resource and Worker authentication
checks all pass.

### Historical interruption evidence

Isolation is derived conservatively from the committed recovery snapshot rather
than only from `ControllerRecoverySnapshot.interrupted_worker_ids`:

- Workers whose active Attempts were closed by the current recovery call;
- selected Workers and Attempt Workers for persisted Tasks carrying
  `controller_restart_execution_state_unknown`;
- retained historical Attempts associated with those interrupted Tasks;
- any historical Attempt with a start timestamp and no committed Receipt,
  because it may represent remote execution that was never conclusively
  completed, cancelled or expired at the Worker;
- legacy interrupted Tasks with no complete Attempt record, where the selected
  Worker is isolated because the evidence cannot establish that execution never
  started.

A Worker with only valid completed historical Tasks is not isolated. Historical
Task, Attempt and Receipt records are never mutated to store admission state.
Because the interruption evidence stays in the committed Task/Attempt history,
a second restart still identifies the same unresolved Worker even though the
previous Attempt is already `CANCELLED`.

### Worker reconnection and fresh heartbeat

Recovered Nodes keep identity and Trust, but Runtime is restored `OFFLINE` and
old monotonic heartbeat timers are discarded. A recovered Worker must:

1. reconnect using its existing identity and credentials;
2. authenticate successfully in the new Controller lifecycle;
3. send a valid current-lifecycle heartbeat;

The existing runtime heartbeat route records the Controller-observed heartbeat
generation in recovery admission after HMAC verification and Runtime update.
Historical heartbeat timestamps and old ONLINENESS are diagnostic only.
Re-registration, Trust approval, GPU utilization, available memory, old Attempt
expiry, Controller restart or a new Controller epoch cannot clear unresolved
drain isolation.

For a non-isolated Worker, the first fresh heartbeat makes recovery admission
eligible. For an isolated Worker, a fresh heartbeat before drain confirmation
still leaves it in `WAITING_FOR_DRAIN_CONFIRMATION`; a heartbeat after
confirmation is required.

### Administrator drain confirmation

The narrow authenticated endpoints are:

```text
GET  /api/v1/recovery/status
POST /api/v1/recovery/workers/{worker_id}/confirm-drained
```

`GET /api/v1/recovery/status` returns the active epoch, execution health,
queue waiting reason, recovered queued Task count, aggregate admission counts
and per-Worker admission states (never Task payloads or secrets). The
confirmation request is:

```text
POST /api/v1/recovery/workers/{worker_id}/confirm-drained
Authorization: Bearer <administrator-token>
Content-Type: application/json

{
  "controller_epoch": "<current-controller-epoch-uuid>",
  "confirmed": true,
  "reason": "old worker process stopped by operator"
}
```

`confirm_drained: true` or `drain_confirmed: true` is accepted as an alternative
explicit confirmation field. The operation:

- requires administrator authentication (Worker HMAC credentials cannot
  confirm themselves);
- validates the Worker exists;
- validates the request Controller epoch equals the active epoch;
- requires the Worker to be under recovery isolation;
- rejects a Worker with conflicting active current-epoch execution;
- records an in-memory, current-lifecycle confirmation;
- returns `waiting_for_heartbeat` and requires a new authenticated heartbeat
  received after the confirmation;
- is idempotent for repeated confirmations in the same epoch and does not reset
  a heartbeat requirement already satisfied.

The Controller relies on the operator's attestation. This is not cryptographic
proof that remote computation stopped, and it does not change Trust. A revoked
or expired Worker remains unauthorized by the existing policy layer even if
recovery admission becomes eligible.

Confirmations are **not persisted** and are scoped to the current Controller
lifecycle. SQLite schema v1 is unchanged and no permanent drain allowlist
exists. After a restart, unresolved historical evidence is derived again and a
new administrator confirmation plus new heartbeat are required.

Example diagnostic check using placeholder credentials:

```text
curl -H "Authorization: Bearer $TRUSTROUTE_ADMIN_TOKEN" \
  http://127.0.0.1:8000/health
```

Health returns aggregate counts only, never Worker payloads, Task payloads,
secrets, HMAC material or administrator tokens.

### Recovery queue admission and head-of-line waiting

When recovered history exists, `ExecutionDispatcher.schedule_next()` uses a
pre-claim admission check for the actual queue head:

1. read the highest-priority pending Task without consuming it;
2. identify currently recovery-eligible Workers;
3. exclude isolated Workers before Scheduler policy/scoring;
4. apply existing Trust, Runtime, data classification, capability and GPU
   resource checks through the existing Scheduler/resource helpers;
5. if no Worker can currently schedule the Task, leave it QUEUED with its
   original queue entry, version and FIFO sequence;
6. otherwise claim that exact Task ID and version under the existing
   AttemptRegistry coordination boundary.

If the queue head or Task version changes between preview and claim, the claim
returns without consuming a different Task. The original atomic
`QUEUED -> FILTERING` transition and priority DESC/sequence ASC ordering are
preserved. No Attempt or reservation is created while recovery admission is
waiting.

For this MVP, strict head-of-line ordering is preserved: an unavailable or
permanently incompatible queue-head Task may temporarily delay later Tasks.
Administrators can cancel a blocked Task through the admin-authenticated
`POST /api/v1/tasks/{task_id}/cancel` endpoint added in Stage 4.6.5.6, using the
existing optimistic-version cancellation semantics. Permanent policy versus
temporary recovery unavailability is not
always distinguishable safely, so recovered-mode admission remains
conservative and leaves the Task queued instead of converting a temporary
condition into a REJECTED Task. Fresh empty databases and non-persistent mode
retain the previous claim/rejection behavior.

### Scheduler, Offers, Start, GPU and reservations

- Recovery-isolated Workers are excluded from Scheduler candidate evaluation
  before scoring, not merely down-scored.
- Offers are suppressed for non-admission-eligible Workers, and Start
  authorization rechecks recovery admission as defense in depth.
- Isolated Workers cannot receive current-epoch reservations, Offers or Start
  grants.
- A safe admitted Worker receives a new current-epoch `ResourceReservation`
  using its fresh Runtime metrics and the existing GPU-memory checks.
- Old reservations are not restored; the new lifecycle starts with an empty
  current reservation registry.
- Old Results cannot release or create current reservations, and Stage 4.4/4.5
  and Stage 4.6.4.1 reservation/Receipt guarantees are unchanged.
- Empty logical reservations still do not prove remote GPU capacity is free.

### Runner, diagnostics and failure behavior

The normal ExecutionRunner starts after successful recovery and service
publication. If no Worker is currently eligible, scheduling returns without
consuming the queue and the Runner waits using its existing tick interval; no
busy loop or new background daemon is introduced. Heartbeats and confirmations
do not reopen a Dispatcher disabled by a publication/integrity fault.

`app.state.recovery_status` and authenticated administrator responses expose
safe recovery diagnostics. `/health` exposes only aggregate, non-detailed
fields:

- `execution_state`: `available`, `waiting_for_workers`, `shutting_down`,
  `integrity_blocked` or `unavailable`;
- `execution_paused`: true only for shutdown/integrity global admission, not
  normal per-Worker recovery waiting;
- `recovered_queued_task_count`;
- `recovery_admission`: active flag, controller epoch, total Workers, awaiting
  heartbeat, awaiting drain confirmation, recovery-eligible and isolated
  counts;
- `queue_waiting_reason`: safe reason such as
  `recovery_waiting_for_drain_confirmation`,
  `recovery_waiting_for_worker_heartbeat`,
  `waiting_for_eligible_worker` or `waiting_for_scheduler_capacity`.

No detailed Worker/Task execution history, raw payload, prompt, key, secret,
signature or admin token is exposed through unauthenticated health.

The existing startup ownership guard, commit-uncertainty handling, shutdown
admission gate, authentication lifecycle isolation, Worker epoch isolation and
resource publication safety remain intact. Shutdown invalidates recovery
admission and confirmation state after admitted work drains, before database
close and ownership release.

### Worker reconnection / recovery procedure

1. Identify the Controller-interrupted Worker from historical Tasks/Attempts
   and recovery diagnostics.
2. Inspect Controller historical Task, Attempt and Receipt state for the
   interrupted execution.
3. Stop the previous Worker process or verify through the deployment's
   process-management tooling that all relevant work has drained. Do not
   terminate unrelated processes.
4. Ensure the old Worker process cannot resume the interrupted execution.
5. Submit the administrator drain confirmation bound to the current epoch.
6. Reconnect the Worker through its existing registration identity.
7. Wait for a new authenticated heartbeat in the current lifecycle.
8. Verify recovery admission reports eligible. Recovery-eligible is not
   automatically schedulable; Trust/Runtime/policy/resource checks still apply.
9. Allow only new current-epoch Tasks. Old pending Results are not replayed and
   old interrupted Tasks are not automatically retried.

The exact process-management commands are deployment-specific; the Controller
does not discover or terminate arbitrary Worker processes.

### Remaining limitations

- No automatic interrupted Task retry/resumption, Worker-side durable
  deduplication, Worker drain protocol, distributed exactly-once execution,
  persistent GPU reservations, hardware GPU isolation, permanent drain
  allowlist, dashboard or distributed Controller support. SQLite audit
  persistence was implemented by Stage 4.6.6.
- Administrator drain confirmation is an operator attestation, not proof that
  remote computation stopped.
- Confirmations are lifecycle-scoped; a later restart requires fresh isolation
  derivation, a new confirmation and a new heartbeat.
- Strict head-of-line queue admission may delay later Tasks while the head Task
  is temporarily or permanently unschedulable.
- If historical interruption evidence contains no recoverable Worker identity
  at all, recovery admission cannot attribute the risk to a specific Worker;
  such evidence remains visible in recovery diagnostics but is not converted
  into an arbitrary global pause.
- A Worker receiving a definitive rejection for an old pending Result may stop
  its existing execution loop and retains the pending snapshot in memory, as
  documented above. Rejecting that Result does not itself stop remote
  computation.

Focused coverage lives in `tests/test_recovery_admission.py`; adjacent coverage
is in `tests/test_recovery_lifespan.py`, `tests/test_worker_epoch_isolation.py`,
`tests/test_controller_recovery.py`, `tests/test_persistence_execution.py` and
`tests/test_execution_lifespan.py`.

## Process-level crash recovery validation (Stage 4.6.5.6)

Stage 4.6.5.6 validates the complete Controller restart recovery architecture
with independent Controller processes and temporary file-backed SQLite
databases. It adds no new recovery architecture; the tests drive the existing
production lifespan, repository transactions, recovery transaction, Task and
Attempt registries, Scheduler, Dispatcher, ownership guard, Worker HTTP APIs and
per-Worker recovery admission.

### Real process harness

- `tests/test_controller_crash_recovery.py` is the integration suite.
- `tests/crash_recovery_child.py` is test-only infrastructure. It runs the real
  `create_app()` lifespan under Uvicorn with a temporary SQLite URL, test
  credentials and test task-encryption key.
- The child writes an atomic readiness file only after the production lifespan
  has completed startup and the ASGI server accepts connections. The parent
  waits on that file and a `/health` response; it does not use fixed sleeps for
  readiness.
- Uvicorn binds `127.0.0.1` port 0, so each child uses an isolated ephemeral
  port. Every child is killed in a `finally` cleanup path and waited for.
- Test-only wrappers intercept existing persistence/publication boundaries.
  Abrupt failure uses `os._exit` or the parent's `Popen.kill()`; normal Python
  `finally` blocks, repository close, FastAPI shutdown, Runner cleanup and
  ownership release do not run in those processes.
- No production HTTP endpoint, environment switch or debug mode was added for
  crash injection.
- Tests never use the project database, real Worker credentials, real LLM keys
  or the live project `.env` for child configuration. Temporary DB, audit and
  encryption files live under pytest's temporary directory.

### Crash mechanism and SQLite durability

The process harness covers:

- abrupt parent-initiated process termination of a live Controller;
- `os._exit` immediately after the durable `QUEUED -> FILTERING` claim;
- `os._exit` after the Task/Attempt scheduling transaction commits;
- `os._exit` after the Start transaction commits;
- `os._exit` after provisional Result transaction writes but before COMMIT;
- `os._exit` after the Result transaction commits but before in-memory
  publication and the HTTP response;
- `os._exit` at every existing recovery checkpoint: after read, after the first
  active Attempt close, after the first interrupted Task update, after queue
  cleanup, before epoch rotation, and after epoch rotation but before commit;
- `os._exit` after recovery COMMIT but before service publication;
- process startup rejection where a second Controller cannot acquire ownership;
- abrupt ownership-holder death and replacement startup.

SQLite WAL with `synchronous=FULL` is used by the production database layer. A
pre-commit process death therefore leaves no partially committed transaction:
the next reopen observes the old committed Task, Attempt, Receipt, queue and
`controller_state` rows. A post-commit death leaves the complete atomic
transaction durable. Tests do not claim proof against every possible physical
power-loss, filesystem-cache, storage-device or network-filesystem failure.

### Crash scenario matrix

- **C1 safe queued Task:** the original Task ID, version, priority, creation
  timestamp and queue row/sequence survive process death. The replacement
  Controller rotates epoch and leaves the Task `QUEUED` until an eligible
  Worker heartbeat; no duplicate Task or queue row is created.
- **C2 FILTERING Task:** death after the durable claim leaves a `FILTERING`
  Task. Recovery marks it `FAILED` with
  `controller_restart_execution_state_unknown`, removes obsolete queue state,
  creates no Attempt/Receipt, and never retries it.
- **C3 SCHEDULED Task:** the durable OFFERED Attempt is preserved as
  `CANCELLED`, the Task becomes `FAILED` with the restart code, and no old
  Offer, Start grant, reservation or automatic dispatch is restored.
- **C4 RUNNING Task:** the durable RUNNING Attempt is preserved as
  `CANCELLED`, the Task becomes `FAILED`, the affected Worker is
  recovery-isolated, and the interrupted Task is never dispatched again.
- **D1 Result before commit:** provisional Receipt, terminal Attempt and
  encrypted TaskResult writes are rolled back. Recovery conservatively closes
  the still-RUNNING historical Attempt and fails the Task; no Receipt or result
  is fabricated and no retry occurs.
- **D2 Result after commit:** the terminal Task, Attempt, encrypted TaskResult,
  Receipt, result digest, acceptance timestamp, Task version and Controller
  epoch are preserved across recovery. Administrator result retrieval returns
  the committed result. An old Worker Result retry cannot create a second
  Receipt or overwrite the saved result.
- **E recovery checkpoints:** every pre-commit checkpoint leaves the complete
  prior database unchanged. Death after recovery COMMIT leaves the committed
  recovery durable; the next startup validates it, rotates epoch again, keeps
  already-reconciled terminal versions stable, preserves receipts and does not
  redispatch interrupted work.
- **F ownership:** a second real Controller process using the same database is
  rejected before recovery mutations; epoch, Tasks, Runtime and history remain
  unchanged. After abrupt owner death, the OS lock is released and a replacement
  Controller recovers normally even though the lock file remains. Equivalent
  absolute/`..` database path spellings resolve to the same ownership identity.
- **G Worker epoch isolation:** old challenge nonces fail after replacement;
  fresh HMAC authentication succeeds but does not authorize historical Start or
  Result requests for old Attempts; wrong-Worker ownership is rejected;
  historical Attempts never enter current Offer/expiry indexes; administrator
  history remains available.
- **H recovery admission:** recovered Workers begin OFFLINE and require fresh
  heartbeats. A Worker with no unresolved execution becomes eligible; a Worker
  with an interrupted RUNNING Attempt remains drain-isolated until administrator
  confirmation plus a later heartbeat. Workers cannot confirm their own drain.
  GPU metrics do not clear isolation. A compatible Worker can receive tasks
  while another Worker remains isolated. Interrupted historical Tasks are never
  requeued.
- **I repeated restarts:** three successive Controller lifecycles generate new
  epochs, preserve completed results and Receipts byte-for-byte, keep closed
  interrupted Task/Attempt history and versions stable, create no duplicate
  queue entries or execution attempts, retain isolation evidence, and require a
  new current-epoch confirmation instead of reusing an earlier one.
- **J queue/resource recovery:** before an eligible heartbeat, recovered queue
  head versions/sequences remain unchanged and no Attempt or reservation is
  allocated. After eligibility, priority/FIFO claims occur exactly once, new
  Attempts use the current epoch, reservations are allocated for the current
  attempt, Start authorization is enforced, and successful terminal results
  release the reservation. A blocked head can be cancelled by the
  administrator and then the next Task proceeds.
- **K startup failure:** corrupt encrypted records and commit uncertainty fail
  startup without publishing services or starting a Runner; committed history
  is not deleted; ownership and database resources are released; a subsequent
  legitimate startup succeeds after the fault is corrected.

### Heartbeat / drain-confirmation ordering correction

Stage 4.6.5.6 identified and fixed a real race in the Stage 4.6.5.5 heartbeat
path. Runtime publication could complete before the admission callback, so an
administrator confirmation could land between Runtime update and admission
recording. A heartbeat accepted before confirmation could then be recorded after
confirmation and incorrectly satisfy the post-confirmation heartbeat rule.

Heartbeats now reserve a Controller-observed generation at receipt, after HMAC
authentication and before Runtime publication, and complete that generation
after Runtime update. Drain confirmation captures the latest reserved
generation. Therefore:

- a heartbeat that begins before confirmation and completes afterward does not
  satisfy the post-confirmation requirement;
- a heartbeat that begins after confirmation and completes normally does;
- scheduling sees no admission bypass while confirmation and a delayed heartbeat
  completion race.

The process test uses file markers to hold the delayed completion across an
actual administrator confirmation and verifies the queue remains blocked.

### Administrator queue cancellation

`POST /api/v1/tasks/{task_id}/cancel` is administrator-authenticated and takes
`{"expected_version": <non-negative integer>}`. It calls the existing
`ExecutionDispatcher.cancel()` semantics, returns the updated Task view with
`Cache-Control: no-store`, and maps stale versions/illegal transitions to 409.
It changes no scheduling policy, does not retry interrupted work and does not
bypass recovery admission.

### Supported guarantees and explicit non-guarantees

Supported:

- atomic Controller recovery across abrupt process death on the tested
  Windows/local-file SQLite deployment;
- no partial commit from an interrupted recovery or Result transaction;
- durable preservation of already-committed Tasks, Attempts, Receipts, results,
  queue entries and Controller epochs;
- Controller-side single-process ownership using the OS lock;
- Controller-side prevention of redispatch of interrupted Task IDs;
- current-epoch-only Attempts, Offers, Starts, Results and reservations;
- lifecycle-scoped per-Worker admission and administrator confirmation.

Not guaranteed:

- exactly-once distributed execution;
- physical power-loss/storage-device durability or network-filesystem locks;
- automatic termination of remote Worker computation;
- automatic retry/resumption of interrupted Tasks;
- Worker-side durable deduplication or an automatic drain protocol;
- persistent resource reservations or distributed Controller consensus.

An interrupted or cancelled remote computation must be assumed possibly still
running until the operator terminates/drains it. Administrator drain
confirmation is an operator attestation, not cryptographic proof.

### Stage 4.6.5.6 focused files

- `tests/test_controller_crash_recovery.py`
- `tests/crash_recovery_child.py` (test-only subprocess harness)
- `backend/api/routes_tasks.py` and `backend/models/task_api.py` for the
  administrator cancellation surface
- `backend/api/routes_runtime.py` and `backend/services/recovery_admission.py`
  for the heartbeat generation boundary correction
- `tests/test_recovery_admission.py` for the in-process generation-boundary
  regression

The Stage 4.6.5.6 suite uses the established crash-recovery subprocess matrix;
it does not create a second recovery implementation in test code.

## SQLite audit integration (Stage 4.6.6)

Stage 4.6.6 integrates durable audit storage into the existing audit framework
using the schema-v1 `audit_events` table. It does not create a second audit
model, taxonomy, logger abstraction or database connection.

### Storage architecture

- `AuditEvent` remains the canonical server-generated event model.
- `AuditLogger.write()` remains the only persistence contract used by security
  event generation.
- Non-persistent Controllers keep the existing `JSONLAuditLogger` behavior and
  configuration.
- Persistent Controllers created through `create_app()` without an explicitly
  injected logger use `SQLiteAuditLogger` as the primary durable backend. It
  holds the lifecycle-owned `SQLiteRepository`; no second database connection
  or ownership guard is created.
- An explicitly injected logger remains authoritative, including an explicit
  JSONL logger. There is no mandatory dual write and no automatic JSONL-to-
  SQLite historical import.
- JSONL mirroring is not enabled automatically. If an operator injects JSONL in
  a persistent deployment, that is a deliberate JSONL-only override rather than
  a mirror. No cross-store atomicity is claimed.
- SQLite audit writes are one short transaction per event, separate from the
  business mutation transaction. Business-state and audit-event atomicity is
  therefore **not** claimed.
- The logger is inactive at `create_app()` time, activated only when the
  lifespan publishes the complete service stack, and invalidated before the
  repository closes on shutdown or failed startup. This prevents partially
  initialized audit services from being writable and avoids stale active
  repository-backed references.

### Existing schema and repository API

The existing `audit_events` v1 columns are used unchanged:

```text
event_id, timestamp, actor_id, actor_type, action, attempted_action,
node_id, previous_status, new_status, previous_version, new_version,
reason, outcome, error_code, request_id
```

Existing indexes cover `timestamp`, `action` and `node_id`. No schema migration
was required. Actor/outcome filters may scan within the bounded result limit.

Typed repository methods:

- `save_audit_event(event)` — validates the canonical model, inserts one event
  in its own transaction, is idempotent only for a byte-for-byte equivalent
  duplicate event ID, and rejects conflicting duplicate IDs. It never uses
  `INSERT OR REPLACE`, and there are no update/delete audit methods.
- `get_audit_event(event_id)` — returns a detached event or `None`.
- `list_audit_events(event_id=..., action=..., actor_type=...,
  node_id=..., actor_id=..., outcome=..., after=..., before=...,
  limit=100, offset=0)` — bounded, parameterized, deterministic
  (`timestamp ASC, event_id ASC`) listing. The default limit is 100 and the
  maximum is 1000.

Repository exceptions are stable and generic; they do not expose SQL text,
database paths, headers, tokens or event content. Corrupt persisted audit rows
are rejected as invalid repository data. SQLite is not tamper-proof: a user
with filesystem access can modify it, and no cryptographic audit chain is
implemented.

### Security event coverage

Existing event names and semantics are preserved:

- `trust.approve`, `trust.reject`, `trust.request_review`, `trust.revoke`
- `auth.admin_success`, `auth.admin_failure`
- `trust.version_conflict`, `trust.transition_failure`
- Trust status/version transition fields remain populated by the existing Trust
  route audit generation.

Stage 4.6.5 management operations now generate events using a backward-
compatible enum extension:

- `recovery.drain_confirm`
- `task.cancel`
- `recovery.complete` (system summary)

New stable error codes cover epoch mismatch, non-isolated Worker, conflicting
active execution, inactive recovery admission, missing Task and Task
cancellation conflict.

`POST /api/v1/recovery/workers/{worker_id}/confirm-drained` records:

- verified administrator identity and `auth.admin_success`;
- target Worker in `node_id`;
- success/failure outcome and stable error code;
- request ID and the known administrative reason code;
- no Trust-version fields, no epoch column, and no raw request body.

`POST /api/v1/tasks/{task_id}/cancel` records the verified administrator,
success/failure, stable error code, request ID and administrative reason. The
v1 schema has no Task ID column; the Task identity is deliberately **not**
encoded into `node_id`, Trust version fields or free text. This is a documented
schema limitation. Task cancellation also uses the existing optimistic Task
version and terminal transition rules.

A persistent startup records one safe `recovery.complete` system event after the
recovery transaction commits, services are published and the Runner task has
started. It contains no recovery snapshot, Task history, counts, payloads or
epoch (the v1 schema has no epoch column). Failure to write this best-effort
summary does not roll back recovery or prevent service publication; it is
logged without event content.

### Authentication and authorization auditing

The new management endpoints use an audited administrator dependency:

- an unauthenticated request is still rejected with 401 and an anonymous
  `auth.admin_failure` event is attempted;
- a verified admin request writes `auth.admin_success` before the business
  operation;
- if that preflight audit write fails, the management operation does not run and
  the response is fail-closed with `audit_unavailable`;
- operation success/failure is a separate event sharing the same request ID;
- audit failure after a committed management mutation does not roll back or
  compensate the operation. It returns a safe
  `audit_write_failed_after_commit` response, and the confirmation/cancellation
  remains durable or lifecycle-scoped as applicable;
- failure-audit write errors preserve the primary business error and do not
  recursively generate more audit events.

This preserves the existing Trust behavior: authentication/authorization
preflight failures fail closed, while a committed Trust change whose outcome
audit fails reports post-commit audit failure without restoring the old Trust
version.

### Sensitive information protection

SQLite logging reuses the existing canonical validation and protected-value
checks used by JSONL:

- only canonical `AuditEvent` fields are accepted;
- configured admin tokens, Worker secrets, LLM/API keys, HMAC material and
  supplied sensitive values are rejected if found in the serialized event or
  event/request UUID formatting;
- events contain typed enum reason/error fields rather than arbitrary raw
  exception text;
- Task payloads, prompts, model outputs, Worker Result bodies, decrypted
  TaskRecords, authentication headers, nonces and full recovery snapshots are
  not audit fields;
- targeted tests verify synthetic secret and payload markers are absent from
  SQLite rows/raw database bytes, responses, JSONL behavior and diagnostic logs.

Audit records remain readable by anyone with database access and are not
automatically tamper-evident.

### Lifecycle, restart and compatibility

- The SQLite logger uses the existing lifecycle-owned repository. It does not
  reopen recovery, rotate the Controller epoch, acquire ownership or construct
  another execution stack.
- Audit history is append-only and survives Controller restart. A new epoch can
  append new events while prior rows remain unchanged.
- Shutdown drains normal request handling before invalidating the logger and
  closing the repository; no audit reference is left active over a closed
  connection.
- Failed startup closes the repository, invalidates the logger and leaves no
  published task/Runner services; a later legitimate startup reactivates the
  same logger and appends new events.
- Non-persistent mode retains JSONL behavior and the existing JSONL test suite.
- An explicitly injected JSONL logger in persistent mode remains JSONL-only;
  historical JSONL files are never imported, deleted or overwritten.
- No public audit-query API was added. Repository-level inspection is available
  for internal tests and future Dashboard work. `/health` exposes no detailed
  audit history.

### Audit limitations

- SQLite audit storage is durable application logging, not tamper-proof or
  cryptographically chained storage.
- Business-state and audit-event commits are separate; no atomicity across them
  is claimed.
- Task cancellation cannot store a structured Task ID in schema v1. Controller
  recovery completion and drain confirmation cannot store the Controller epoch.
- There is no audit retention, deletion, SIEM/Elasticsearch/Kafka export,
  Dashboard query API, distributed logging or automatic historical JSONL
  migration.
- The supported deployment remains one Controller process and one serialized
  SQLite writer.

Focused coverage lives in `tests/test_persistence_audit.py`; the JSONL writer,
model, Trust API, admin authentication, persistence and recovery suites remain
adjacent coverage.
