import json
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import pytest

from backend.models.execution import AttemptStatus
from backend.models.runtime_state import ResourceSnapshot, RuntimeStatus
from backend.models.task import TaskRequest, TaskStatus, TaskType
from backend.models.trust_state import DataClassification
from backend.security.execution_body import execution_body_digest
from backend.security.identity import create_signature
from tests.test_execution import CONCURRENCY_TIMEOUT, ordered_execution_race
from tests.test_worker_challenge_api import (
    CHALLENGE_PATH,
    NO_SECRET_WORKER,
    UNREGISTERED_WORKER,
    WORKER_A,
    WORKER_B,
    app,
    client,
    worker_secrets,
)


POLL_PATH = "/api/v1/worker/poll"
AUTH_FAILURE = {"detail": "Authentication failed"}
TASK_INPUT = {"text": "private test task input"}


@dataclass
class PollClock:
    wall: datetime
    heartbeat: float = 0.0
    nonce: float = 0.0


@pytest.fixture
def poll_clock(app, client, monkeypatch):
    clock = PollClock(datetime.now(timezone.utc))
    monkeypatch.setattr(app.state.execution_dispatcher, "_clock", lambda: clock.wall)
    monkeypatch.setattr(app.state.node_registry, "_clock", lambda: clock.heartbeat)
    monkeypatch.setattr(app.state.identity_authenticator, "_clock", lambda: clock.nonce)
    return clock


def _activate_worker(
    app, clock, worker_id, data_class=DataClassification.PUBLIC, *, trust_minutes=2,
):
    nodes = app.state.node_registry
    nodes.approve_node(
        worker_id,
        expected_version=0,
        approved_by="test-admin",
        allowed_data_classes=[data_class],
        expires_at=clock.wall + timedelta(minutes=trust_minutes),
    )
    nodes.update_runtime(worker_id, ResourceSnapshot(
        gpu_metrics_available=False,
        cpu_usage=10,
        memory_usage=20,
        latency_ms=5,
        collected_at=clock.wall,
    ))


def _schedule_offer(app, worker_id, data_class=DataClassification.PUBLIC):
    dispatcher = app.state.execution_dispatcher
    submitted = app.state.task_service.submit_task(TaskRequest(
        task_type=TaskType.CLASSIFICATION,
        data_class=data_class,
        required_capabilities=["classification"],
        payload=TASK_INPUT,
    ))
    scheduled = dispatcher.schedule_next()
    assert scheduled is not None and scheduled.task_id == submitted.task_id
    assert scheduled.status is TaskStatus.SCHEDULED
    offer = dispatcher.get_offer_for_worker(worker_id)
    assert offer is not None and offer.task_id == submitted.task_id
    return offer


@pytest.fixture
def offer(app, poll_clock):
    _activate_worker(app, poll_clock, WORKER_A)
    return _schedule_offer(app, WORKER_A)


def _make_proof(worker_id, nonce, secret, *, purpose="worker_poll", signed_body=None):
    body = {"node_id": worker_id, "nonce": nonce}
    signature = create_signature(
        worker_id,
        nonce,
        secret,
        purpose=purpose,
        payload_digest=execution_body_digest(body if signed_body is None else signed_body),
    )
    return {**body, "signature": signature}


@pytest.fixture
def poll_proof(client, worker_secrets):
    def issue(worker_id=WORKER_A, *, purpose="worker_poll"):
        response = client.post(CHALLENGE_PATH, json={"node_id": worker_id, "purpose": purpose})
        assert response.status_code == 200
        return _make_proof(
            worker_id, response.json()["nonce"], worker_secrets[worker_id],
            purpose=purpose,
        )
    return issue


def _assert_offer(response, offer):
    assert response.status_code == 200
    data = response.json()
    assert set(data) == {"task_id", "attempt_id", "controller_epoch", "expires_at"}
    assert data["task_id"] == offer.task_id
    assert data["attempt_id"] == str(offer.attempt_id)
    assert data["controller_epoch"] == str(offer.controller_epoch)
    assert datetime.fromisoformat(data["expires_at"]) == offer.expires_at


def _assert_empty(response):
    assert response.status_code == 204
    assert response.content == b""


def test_poll_openapi_describes_strict_request_and_minimal_offer(client):
    schema = client.get("/openapi.json").json()
    operation = schema["paths"][POLL_PATH]["post"]
    assert operation["tags"] == ["Worker"]
    body = operation["requestBody"]
    assert body["required"] is True
    request_schema = body["content"]["application/json"]["schema"]
    assert request_schema["additionalProperties"] is False
    assert set(request_schema["required"]) == {"node_id", "nonce", "signature"}
    assert set(operation["responses"]) == {"200", "204", "401", "413", "422", "500", "503"}
    assert "content" not in operation["responses"]["204"]
    response = operation["responses"]["200"]["content"]["application/json"]["schema"]
    response_schema = schema["components"]["schemas"][response["$ref"].rsplit("/", 1)[-1]]
    assert set(response_schema["properties"]) == {"task_id", "attempt_id", "controller_epoch", "expires_at"}


def test_poll_returns_only_its_offer_metadata_using_the_exact_wire_body(
    app, client, offer, poll_proof, worker_secrets, monkeypatch,
):
    credentials = poll_proof()
    body = json.dumps(credentials, sort_keys=True, indent=2).replace(
        '"node_id"', '"node\\u005fid"'
    ).encode("utf-8")
    authenticator = app.state.identity_authenticator
    real_verify = authenticator.verify_execution
    verification_bodies = []

    def capture_verification(*args, **kwargs):
        verification_bodies.append(kwargs["body"])
        return real_verify(*args, **kwargs)

    monkeypatch.setattr(authenticator, "verify_execution", capture_verification)
    response = client.post(POLL_PATH, content=body, headers={"Content-Type": "application/json"})

    _assert_offer(response, offer)
    assert verification_bodies == [body]
    assert TASK_INPUT["text"] not in response.text
    assert credentials["signature"] not in response.text
    assert all(secret not in response.text for secret in worker_secrets.values())


def test_each_worker_can_only_see_its_own_offer(app, client, offer, poll_clock, poll_proof):
    _assert_empty(client.post(POLL_PATH, json=poll_proof(WORKER_B)))

    _activate_worker(app, poll_clock, WORKER_B, DataClassification.INTERNAL)
    other = _schedule_offer(app, WORKER_B, DataClassification.INTERNAL)
    assert other.attempt_id != offer.attempt_id

    _assert_offer(client.post(POLL_PATH, json=poll_proof(WORKER_A)), offer)
    _assert_offer(client.post(POLL_PATH, json=poll_proof(WORKER_B)), other)


def test_poll_without_an_offer_returns_an_empty_204(client, poll_proof):
    _assert_empty(client.post(POLL_PATH, json=poll_proof()))


def test_repeated_poll_is_read_only_and_does_not_schedule(app, client, offer, poll_proof, monkeypatch):
    dispatcher = app.state.execution_dispatcher
    tasks = app.state.task_service
    nodes = app.state.node_registry
    queued = tasks.submit_task(TaskRequest(task_type=TaskType.CLASSIFICATION))
    before_offer = dispatcher.get_execution_snapshot(offer.task_id)
    before_queue = tasks._queue.snapshot()
    before_node = nodes.get(WORKER_A, refresh_runtime=False)
    assert before_queue[0].task_id == queued.task_id
    assert before_offer.attempt.status is AttemptStatus.OFFERED

    def unexpected_operation(*args, **kwargs):
        pytest.fail("Poll must not claim, schedule, or mutate tasks")

    monkeypatch.setattr(dispatcher, "schedule_next", unexpected_operation)
    monkeypatch.setattr(tasks, "claim_next_task", unexpected_operation)
    monkeypatch.setattr(tasks._registry, "update_task", unexpected_operation)
    monkeypatch.setattr(tasks._queue, "dequeue", unexpected_operation)

    first = client.post(POLL_PATH, json=poll_proof())
    second = client.post(POLL_PATH, json=poll_proof())

    _assert_offer(first, offer)
    assert second.status_code == 200 and second.json() == first.json()
    assert dispatcher.get_execution_snapshot(offer.task_id) == before_offer
    assert tasks.get_task(queued.task_id) == queued
    assert tasks._queue.snapshot() == before_queue
    assert nodes.get(WORKER_A, refresh_runtime=False) == before_node


@pytest.mark.parametrize("failure", ["wrong-hmac", "modified-body", "cross-purpose", "expired"])
def test_poll_rejects_invalid_proofs_without_looking_up_an_offer(
    app, client, poll_clock, poll_proof, worker_secrets, monkeypatch, failure,
):
    def unexpected_lookup(worker_id):
        pytest.fail("An invalid proof must not reach the dispatcher")

    monkeypatch.setattr(app.state.execution_dispatcher, "get_offer_for_worker", unexpected_lookup)

    if failure == "cross-purpose":
        credentials = poll_proof(purpose="worker_start")
    elif failure == "modified-body":
        nonce = poll_proof()["nonce"]
        credentials = _make_proof(
            WORKER_A,
            nonce,
            worker_secrets[WORKER_A],
            signed_body={"node_id": WORKER_B, "nonce": nonce},
        )
    else:
        credentials = poll_proof()
        if failure == "wrong-hmac":
            first = credentials["signature"][0]
            credentials["signature"] = ("1" if first == "0" else "0") + credentials["signature"][1:]
        else:
            poll_clock.nonce += 30.0

    response = client.post(POLL_PATH, json=credentials)
    assert response.status_code == 401
    assert response.json() == AUTH_FAILURE


def test_poll_nonce_cannot_be_replayed_even_when_the_offer_is_still_eligible(client, offer, poll_proof):
    proof = poll_proof()
    _assert_offer(client.post(POLL_PATH, json=proof), offer)

    replay = client.post(POLL_PATH, json=proof)
    assert replay.status_code == 401
    assert replay.json() == AUTH_FAILURE
    _assert_offer(client.post(POLL_PATH, json=poll_proof()), offer)


def test_poll_rejects_a_worker_spoof_using_another_workers_nonce(
    client, offer, poll_proof, worker_secrets,
):
    original = poll_proof(WORKER_A)
    spoof = _make_proof(WORKER_B, original["nonce"], worker_secrets[WORKER_B])

    response = client.post(POLL_PATH, json=spoof)
    assert response.status_code == 401
    assert response.json() == AUTH_FAILURE
    _assert_offer(client.post(POLL_PATH, json=original), offer)


@pytest.mark.parametrize("worker_id", ["worker-unknown", NO_SECRET_WORKER, UNREGISTERED_WORKER])
def test_poll_rejects_unknown_unconfigured_or_unregistered_identity(
    app, client, poll_proof, worker_secrets, worker_id,
):
    if worker_id == UNREGISTERED_WORKER:
        # The public challenge endpoint won't issue this nonce. The verifier
        # still authenticates the configured key if called directly internally.
        issued = app.state.identity_authenticator.issue_challenge(worker_id, purpose="worker_poll")
        proof = _make_proof(worker_id, issued.nonce, worker_secrets[worker_id])
    else:
        proof = {**poll_proof(), "node_id": worker_id}

    response = client.post(POLL_PATH, json=proof)
    assert response.status_code == 401
    assert response.json() == AUTH_FAILURE


@pytest.mark.parametrize("gate", ["revoked", "trust-expired", "attempt-expired", "heartbeat-timeout"])
def test_poll_hides_ineligible_offers_without_changing_stored_state(
    app, client, poll_clock, poll_proof, gate,
):
    nodes = app.state.node_registry
    dispatcher = app.state.execution_dispatcher
    trust_minutes = 10 if gate == "attempt-expired" else 2
    _activate_worker(app, poll_clock, WORKER_A, trust_minutes=trust_minutes)
    offer = _schedule_offer(app, WORKER_A)
    if gate == "revoked":
        nodes.revoke_node(
            WORKER_A,
            expected_version=offer.selected_trust_version,
            revoked_by="test-admin",
            reason="Authorization withdrawn",
        )
    elif gate == "trust-expired":
        poll_clock.wall = nodes.get(WORKER_A, refresh_runtime=False).trust.expires_at
        assert poll_clock.wall < offer.expires_at
    elif gate == "attempt-expired":
        poll_clock.wall = offer.expires_at
        assert poll_clock.wall < nodes.get(WORKER_A, refresh_runtime=False).trust.expires_at
    else:
        poll_clock.heartbeat += 60.0
        assert nodes.get_live_snapshot(WORKER_A).runtime.status is RuntimeStatus.OFFLINE

    before_node = nodes.get(WORKER_A, refresh_runtime=False)
    before_offer = dispatcher.get_execution_snapshot(offer.task_id)
    assert before_node.runtime.status is RuntimeStatus.ONLINE
    assert before_offer.task.status is TaskStatus.SCHEDULED
    assert before_offer.attempt.status is AttemptStatus.OFFERED

    _assert_empty(client.post(POLL_PATH, json=poll_proof()))

    assert nodes.get(WORKER_A, refresh_runtime=False) == before_node
    assert dispatcher.get_execution_snapshot(offer.task_id) == before_offer


def test_concurrent_poll_waits_for_start_publication(app, client, offer, poll_proof, monkeypatch):
    dispatcher = app.state.execution_dispatcher
    tasks = app.state.task_service
    scheduled = dispatcher.get_execution_snapshot(offer.task_id)
    proof = poll_proof()
    harness = SimpleNamespace(tasks=tasks, attempts=dispatcher._attempts)

    started, polled = ordered_execution_race(
        harness,
        monkeypatch,
        TaskStatus.RUNNING,
        lambda: dispatcher.start(offer.task_id, offer.attempt_id, WORKER_A),
        lambda: client.post(POLL_PATH, json=proof),
    )

    assert started.result(timeout=CONCURRENCY_TIMEOUT).request.payload == TASK_INPUT
    _assert_empty(polled.result(timeout=CONCURRENCY_TIMEOUT))
    running = dispatcher.get_execution_snapshot(offer.task_id)
    assert running.task.status is TaskStatus.RUNNING
    assert running.task.task_version == scheduled.task.task_version + 1
    assert running.attempt.status is AttemptStatus.RUNNING


def test_poll_redacts_unexpected_dispatcher_errors(app, client, poll_proof, monkeypatch):
    internal_message = "private internal test diagnostic"

    def fail(worker_id):
        raise RuntimeError(internal_message)

    monkeypatch.setattr(app.state.execution_dispatcher, "get_offer_for_worker", fail)

    response = client.post(POLL_PATH, json=poll_proof())
    assert response.status_code == 500
    assert response.json() == {"detail": "Unable to look up Worker offer"}
    assert internal_message not in response.text


@pytest.mark.parametrize(
    "changes",
    [
        pytest.param({"node_id": 1}, id="node-id-not-a-string"),
        pytest.param({"node_id": "-worker"}, id="node-id-pattern"),
        pytest.param({"nonce": 11}, id="nonce-not-a-string"),
        pytest.param({"nonce": "a" * 63}, id="nonce-length"),
        pytest.param({"signature": "A" * 64}, id="signature-lowercase"),
        pytest.param({"signature": "g" * 64}, id="signature-hex"),
        pytest.param({"worker_id": WORKER_B}, id="unexpected-worker-id"),
        pytest.param({"debug": "private test field"}, id="unexpected-field"),
    ],
)
def test_poll_strictly_validates_and_redacts_fields(client, poll_proof, changes):
    proof = poll_proof()
    response = client.post(POLL_PATH, json={**proof, **changes})
    assert response.status_code == 422
    assert proof["signature"] not in response.text
    assert "private test field" not in response.text


@pytest.mark.parametrize("key", ["node_id", "nonce", "signature"])
def test_poll_requires_all_proof_fields(client, poll_proof, key):
    proof = poll_proof()
    del proof[key]
    assert client.post(POLL_PATH, json=proof).status_code == 422


def test_poll_rejects_duplicate_json_keys_without_echoing_credentials(client, poll_proof):
    proof = poll_proof()
    body = json.dumps(proof)[:-1] + ', "signature": "private duplicate value"}'
    response = client.post(POLL_PATH, content=body, headers={"Content-Type": "application/json"})
    assert response.status_code == 422
    assert "private duplicate value" not in response.text
    assert proof["signature"] not in response.text


def test_poll_rejects_oversized_requests(client, poll_proof):
    proof = json.dumps(poll_proof()).encode("utf-8")
    response = client.post(
        POLL_PATH,
        content=proof + b" " * 4096,
        headers={"Content-Type": "application/json"},
    )
    assert response.status_code == 413


@pytest.mark.parametrize("service", ["identity_authenticator", "execution_dispatcher"])
def test_poll_reports_missing_services_as_unavailable(app, client, poll_proof, service):
    proof = poll_proof()
    original_service = getattr(app.state, service)
    setattr(app.state, service, None)
    try:
        assert client.post(POLL_PATH, json=proof).status_code == 503
    finally:
        setattr(app.state, service, original_service)
