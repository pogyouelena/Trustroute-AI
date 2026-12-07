import re
from datetime import datetime, timedelta, timezone

import anyio
import pytest
from fastapi.testclient import TestClient

from backend.api.routes_worker import MAX_WORKER_CHALLENGE_BODY_BYTES
from backend.main import create_app
from backend.models.identity import NodeIdentity, NodeType
from backend.models.runtime_state import ResourceSnapshot, RuntimeStatus
from backend.models.task import TaskRequest, TaskStatus, TaskType
from backend.models.trust_state import DataClassification, TrustStatus
from backend.security.execution_body import execution_body_digest
from backend.security.identity import (
    ChallengeCapacityExceeded,
    IdentityAuthenticator,
    create_signature,
    generate_node_secret,
)


CHALLENGE_PATH = "/api/v1/worker/challenge"
WORKER_A = "worker-01"
WORKER_B = "worker-02"
UNREGISTERED_WORKER = "worker-03"
NO_SECRET_WORKER = "worker-04"


@pytest.fixture
def worker_secrets():
    return {worker: generate_node_secret() for worker in (WORKER_A, WORKER_B, UNREGISTERED_WORKER)}


@pytest.fixture
def app(worker_secrets):
    app = create_app(node_secrets=worker_secrets, execution_tick_interval=3600.0)
    for worker in (WORKER_A, WORKER_B, NO_SECRET_WORKER):
        app.state.node_registry.register(NodeIdentity(
            node_id=worker,
            name=worker,
            node_type=NodeType.EDGE_WORKER,
            endpoint="http://127.0.0.1:9001",
            capabilities=["classification"],
        ))
    return app


@pytest.fixture
def client(app):
    with TestClient(app) as client:
        yield client


def test_worker_route_openapi_describes_bounded_challenge(client):
    response = client.get("/openapi.json")
    assert response.status_code == 200
    schema = response.json()
    paths = schema["paths"]
    assert {path for path in paths if path.startswith("/api/v1/worker/")} == {
        CHALLENGE_PATH, "/api/v1/worker/poll", "/api/v1/worker/start", "/api/v1/worker/result",
    }
    for path in ("/api/v1/nodes", "/api/v1/nodes/challenge", "/api/v1/runtime/challenge",
                 "/api/v1/runtime/heartbeat", "/api/trust/nodes", "/health"):
        assert path in paths

    challenge = paths[CHALLENGE_PATH]["post"]
    assert challenge["tags"] == ["Worker"]
    body = challenge["requestBody"]
    assert body["required"] is True
    request_schema = body["content"]["application/json"]["schema"]
    assert request_schema["additionalProperties"] is False
    assert set(request_schema["required"]) == {"node_id", "purpose"}
    assert set(request_schema["properties"]["purpose"]["enum"]) == {
        "worker_poll", "worker_start", "worker_result",
    }
    assert set(challenge["responses"]) == {"200", "401", "413", "422", "429", "503"}
    response_ref = challenge["responses"]["200"]["content"]["application/json"]["schema"]["$ref"]
    response_schema = schema["components"]["schemas"][response_ref.rsplit("/", 1)[-1]]
    assert set(response_schema["properties"]) == {"node_id", "nonce", "purpose"}


def test_result_challenge_after_revocation_leaves_controller_state_unchanged(app, client, monkeypatch):
    nodes = app.state.node_registry
    tasks = app.state.task_service
    dispatcher = app.state.execution_dispatcher
    now = datetime.now(timezone.utc)
    heartbeat_clock = [0.0]
    monkeypatch.setattr(nodes, "_clock", lambda: heartbeat_clock[0])
    nodes.approve_node(
        WORKER_A,
        expected_version=0,
        approved_by="test-admin",
        allowed_data_classes=[DataClassification.PUBLIC],
        expires_at=now + timedelta(hours=1),
    )
    nodes.update_runtime(WORKER_A, ResourceSnapshot(
        gpu_metrics_available=False,
        cpu_usage=10,
        memory_usage=20,
        latency_ms=5,
        collected_at=now,
    ))
    task = tasks.submit_task(TaskRequest(task_type=TaskType.CLASSIFICATION, payload={"input": [1]}))
    assert dispatcher.schedule_next().status is TaskStatus.SCHEDULED
    offer = dispatcher.get_offer_for_worker(WORKER_A)
    assert offer is not None
    dispatcher.start(offer.task_id, offer.attempt_id, WORKER_A)
    nodes.revoke_node(
        WORKER_A, expected_version=offer.selected_trust_version,
        revoked_by="test-admin", reason="Revoked after grant",
    )
    queued = tasks.submit_task(TaskRequest(task_type=TaskType.CLASSIFICATION))
    heartbeat_clock[0] = 15.0
    stored_node = nodes.get(WORKER_A, refresh_runtime=False)
    assert stored_node.trust.status is TrustStatus.REVOKED
    assert stored_node.runtime.status is RuntimeStatus.ONLINE
    assert nodes.get_live_snapshot(WORKER_A).runtime.status is RuntimeStatus.OFFLINE
    task_records = tasks.list_tasks()
    queue_entries = tasks._queue.snapshot()
    snapshots = [dispatcher.get_execution_snapshot(task_id) for task_id in (task.task_id, queued.task_id)]

    def unexpected_mutation(*args, **kwargs):
        pytest.fail("Challenge issuance must not start a task or attempt operation")

    monkeypatch.setattr(tasks, "claim_next_task", unexpected_mutation)
    monkeypatch.setattr(dispatcher, "schedule_next", unexpected_mutation)
    monkeypatch.setattr(dispatcher._attempts, "create_attempt", unexpected_mutation)

    response = client.post(CHALLENGE_PATH, json={"node_id": WORKER_A, "purpose": "worker_result"})

    assert response.status_code == 200
    assert set(response.json()) == {"node_id", "nonce", "purpose"}
    assert nodes.get(WORKER_A, refresh_runtime=False) == stored_node
    assert tasks.list_tasks() == task_records
    assert tasks._queue.snapshot() == queue_entries
    assert [dispatcher.get_execution_snapshot(task_id) for task_id in (task.task_id, queued.task_id)] == snapshots


@pytest.mark.parametrize("purpose", ["worker_poll", "worker_start", "worker_result"])
def test_challenge_returns_only_public_fields(client, worker_secrets, purpose):
    payload = {"node_id": WORKER_A, "purpose": purpose}

    responses = [client.post(CHALLENGE_PATH, json=payload) for _ in range(2)]
    nonces = set()
    for response in responses:
        assert response.status_code == 200
        challenge = response.json()
        assert set(challenge) == {"node_id", "nonce", "purpose"}
        assert challenge["node_id"] == WORKER_A
        assert challenge["purpose"] == purpose
        assert re.fullmatch(r"[0-9a-f]{64}", challenge["nonce"])
        assert all(secret not in response.text for secret in worker_secrets.values())
        nonces.add(challenge["nonce"])

    assert len(nonces) == 2


@pytest.mark.parametrize(
    "payload",
    [
        pytest.param({"purpose": "worker_poll"}, id="missing-node-id"),
        pytest.param({"node_id": WORKER_A}, id="missing-purpose"),
        pytest.param({"node_id": 123, "purpose": "worker_poll"}, id="non-string-node-id"),
        pytest.param({"node_id": "-bad-worker", "purpose": "worker_poll"}, id="invalid-node-id"),
        pytest.param({"node_id": "ab", "purpose": "worker_poll"}, id="short-node-id"),
        pytest.param({"node_id": "a" * 65, "purpose": "worker_poll"}, id="long-node-id"),
        pytest.param({"node_id": WORKER_A, "purpose": "bad-purpose"}, id="invalid-purpose"),
        pytest.param({"node_id": WORKER_A, "purpose": "identity"}, id="identity-purpose"),
        pytest.param({"node_id": WORKER_A, "purpose": "register"}, id="registration-purpose"),
        pytest.param({"node_id": WORKER_A, "purpose": "heartbeat"}, id="heartbeat-purpose"),
        pytest.param(
            {"node_id": WORKER_A, "purpose": "worker_poll", "private_key": "test-confidential-value"},
            id="unexpected-field",
        ),
    ],
)
def test_challenge_rejects_invalid_payload_without_echoing_it(client, payload):
    response = client.post(CHALLENGE_PATH, json=payload)

    assert response.status_code == 422
    assert response.json() == {"detail": "Invalid Worker challenge request"}


@pytest.mark.parametrize(
    "body",
    [
        pytest.param(b"{", id="incomplete-json"),
        pytest.param(b'[{"node_id":"worker-01","purpose":"worker_poll"}]', id="array"),
        pytest.param(
            b'{"node_id":"worker-01","purpose":"worker_poll","purpose":"worker_start"}',
            id="duplicate-member",
        ),
        pytest.param(b'{"node_id":"worker-01","purpose":"\xff"}', id="invalid-utf8"),
    ],
)
def test_challenge_rejects_malformed_json(client, body):
    response = client.post(
        CHALLENGE_PATH, content=body, headers={"Content-Type": "application/json"},
    )

    assert response.status_code == 422
    assert response.json() == {"detail": "Invalid Worker challenge request"}


def test_challenge_body_limit_includes_whitespace(client):
    body = b'{"node_id":"worker-01","purpose":"worker_poll"}'
    at_limit = body.ljust(MAX_WORKER_CHALLENGE_BODY_BYTES, b" ")
    headers = {"Content-Type": "application/json"}

    assert client.post(CHALLENGE_PATH, content=at_limit, headers=headers).status_code == 200
    oversized = client.post(CHALLENGE_PATH, content=at_limit + b" ", headers=headers)

    assert oversized.status_code == 413
    assert oversized.json() == {"detail": "Worker challenge request body is too large"}


def test_chunked_body_limit_rejects_before_consuming_the_remaining_stream(app):
    chunks = [b" " * MAX_WORKER_CHALLENGE_BODY_BYTES, b" "]
    messages = []

    async def receive():
        assert chunks, "The server tried to read beyond the overflowing chunk"
        return {"type": "http.request", "body": chunks.pop(0), "more_body": True}

    async def send(message):
        messages.append(message)

    scope = {
        "type": "http",
        "asgi": {"version": "3.0"},
        "method": "POST",
        "http_version": "1.1",
        "scheme": "http",
        "path": CHALLENGE_PATH,
        "raw_path": CHALLENGE_PATH.encode("ascii"),
        "query_string": b"",
        "root_path": "",
        "headers": [(b"content-type", b"application/json"), (b"transfer-encoding", b"chunked")],
        "client": ("127.0.0.1", 40000),
        "server": ("127.0.0.1", 80),
    }

    async def request():
        await app(scope, receive, send)

    anyio.run(request)

    assert not chunks
    assert messages[0]["type"] == "http.response.start"
    assert messages[0]["status"] == 413


@pytest.mark.parametrize("worker_id", ["worker-unknown", UNREGISTERED_WORKER, NO_SECRET_WORKER])
def test_challenge_uses_the_same_error_when_identity_is_unavailable(client, worker_id):
    response = client.post(CHALLENGE_PATH, json={"node_id": worker_id, "purpose": "worker_poll"})

    assert response.status_code == 401
    assert response.json() == {"detail": "Authentication failed"}


@pytest.mark.parametrize("service", ["node_registry", "identity_authenticator"])
def test_challenge_returns_controlled_error_when_service_is_unavailable(app, client, service):
    delattr(app.state, service)

    response = client.post(CHALLENGE_PATH, json={"node_id": WORKER_A, "purpose": "worker_poll"})

    assert response.status_code == 503
    assert response.json() == {"detail": "Worker challenge service is unavailable"}


@pytest.fixture
def worker_auth_limits(app, worker_secrets):
    clock = [100.0]
    authenticator = IdentityAuthenticator(
        worker_secrets,
        challenge_ttl=10,
        clock=lambda: clock[0],
        max_pending_challenges=3,
        max_pending_per_node=2,
    )
    app.state.identity_authenticator = authenticator
    return authenticator, clock


def _issue_execution_nonce(client, worker_id, purpose):
    response = client.post(CHALLENGE_PATH, json={"node_id": worker_id, "purpose": purpose})
    assert response.status_code == 200
    return response.json()["nonce"]


def _sign_worker_body(worker_secrets, worker_id, nonce, purpose, body):
    return create_signature(
        worker_id, nonce, worker_secrets[worker_id],
        purpose=purpose, payload_digest=execution_body_digest(body),
    )


def test_per_node_challenge_capacity_is_shared_across_purposes(
    client, worker_auth_limits, worker_secrets,
):
    authenticator, _ = worker_auth_limits
    nonce = _issue_execution_nonce(client, WORKER_A, "worker_poll")
    _issue_execution_nonce(client, WORKER_A, "worker_start")
    payload = {"node_id": WORKER_A, "purpose": "worker_result"}

    response = client.post(CHALLENGE_PATH, json=payload)
    assert response.status_code == 429
    with pytest.raises(ChallengeCapacityExceeded):
        authenticator.issue_challenge(WORKER_A, purpose="worker_result")
    _issue_execution_nonce(client, WORKER_B, "worker_result")

    body = {}
    signature = _sign_worker_body(worker_secrets, WORKER_A, nonce, "worker_poll", body)
    assert authenticator.verify_execution(
        WORKER_A, nonce, signature, purpose="worker_poll", body=body,
    ) == WORKER_A
    assert client.post(CHALLENGE_PATH, json=payload).status_code == 200


def test_global_challenge_capacity_includes_pending_heartbeat_challenges(
    client, worker_auth_limits, worker_secrets,
):
    authenticator, _ = worker_auth_limits
    nonce = _issue_execution_nonce(client, WORKER_A, "worker_poll")
    _issue_execution_nonce(client, WORKER_A, "worker_start")
    heartbeat = client.post("/api/v1/runtime/challenge", json={"node_id": WORKER_B})
    assert heartbeat.status_code == 200
    payload = {"node_id": WORKER_B, "purpose": "worker_result"}
    assert client.post(CHALLENGE_PATH, json=payload).status_code == 429

    body = {}
    signature = _sign_worker_body(worker_secrets, WORKER_A, nonce, "worker_poll", body)
    assert authenticator.verify_execution(
        WORKER_A, nonce, signature, purpose="worker_poll", body=body,
    ) == WORKER_A
    assert client.post(CHALLENGE_PATH, json=payload).status_code == 200


def test_http_challenge_proof_is_bound_to_worker_and_purpose_and_consumed_once(
    client, worker_auth_limits, worker_secrets,
):
    authenticator, _ = worker_auth_limits
    purpose = "worker_start"
    nonce = _issue_execution_nonce(client, WORKER_A, purpose)
    body = {"task_id": "test-task", "attempt_id": "test-attempt"}
    signature = _sign_worker_body(worker_secrets, WORKER_A, nonce, purpose, body)

    assert authenticator.verify_execution(
        WORKER_A, nonce, signature, purpose="worker_result", body=body,
    ) is None
    assert authenticator.verify_execution(
        WORKER_B, nonce, signature, purpose=purpose, body=body,
    ) is None
    assert authenticator.verify_execution(
        WORKER_A, nonce, signature, purpose=purpose, body=body,
    ) == WORKER_A
    assert authenticator.verify_execution(
        WORKER_A, nonce, signature, purpose=purpose, body=body,
    ) is None


def test_exact_expiry_reclaims_pending_capacity_and_rejects_old_http_proof(
    client, worker_auth_limits, worker_secrets,
):
    authenticator, clock = worker_auth_limits
    purpose = "worker_poll"
    nonce = _issue_execution_nonce(client, WORKER_A, purpose)
    _issue_execution_nonce(client, WORKER_A, "worker_start")
    payload = {"node_id": WORKER_A, "purpose": purpose}
    assert client.post(CHALLENGE_PATH, json=payload).status_code == 429

    clock[0] += 10
    replacement = _issue_execution_nonce(client, WORKER_A, purpose)
    assert replacement != nonce
    body = {}
    expired = _sign_worker_body(worker_secrets, WORKER_A, nonce, purpose, body)
    current = _sign_worker_body(worker_secrets, WORKER_A, replacement, purpose, body)
    assert authenticator.verify_execution(
        WORKER_A, nonce, expired, purpose=purpose, body=body,
    ) is None
    assert authenticator.verify_execution(
        WORKER_A, replacement, current, purpose=purpose, body=body,
    ) == WORKER_A
