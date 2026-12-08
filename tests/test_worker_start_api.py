import json
from concurrent.futures import ThreadPoolExecutor
from threading import Event
from types import SimpleNamespace
from uuid import uuid4

import anyio
import pytest

from backend.models.execution import AttemptStatus, ExecutionRequest, ExecutionResponse
from backend.models.runtime_state import ResourceSnapshot
from backend.models.task import TaskRequest, TaskStatus, TaskType
from backend.models.trust_state import DataClassification, TrustStatus
from backend.security.execution_body import execution_body_digest
from backend.security.identity import create_signature
from backend.services import execution
from backend.tasks.registry import TaskVersionConflict
from tests.test_execution import (
    CONCURRENCY_TIMEOUT,
    ObservedLock,
    ordered_execution_race,
    pause_after_task_commit,
)
from tests.test_worker_challenge_api import (
    CHALLENGE_PATH,
    WORKER_A,
    WORKER_B,
    app,
    client,
    worker_secrets,
)
from tests.test_worker_poll_api import (
    POLL_PATH,
    _activate_worker,
    poll_clock,
    poll_proof,
)


START_PATH = "/api/v1/worker/start"
START_PAYLOAD = {"input": ["start-private-payload", {"labels": ["one", "two"]}]}


@pytest.fixture
def make_start_offer(app, poll_clock):
    def schedule(
        payload=START_PAYLOAD, *, worker_id=WORKER_A, trust_minutes=10,
        data_class=DataClassification.PUBLIC, **task_fields,
    ):
        _activate_worker(app, poll_clock, worker_id, data_class, trust_minutes=trust_minutes)
        tasks = app.state.task_service
        dispatcher = app.state.execution_dispatcher
        task = tasks.submit_task(TaskRequest(
            task_type=TaskType.CLASSIFICATION,
            required_capabilities=["classification"],
            data_class=data_class,
            payload=payload,
            **task_fields,
        ))
        scheduled = dispatcher.schedule_next()
        assert scheduled is not None and scheduled.status is TaskStatus.SCHEDULED
        assert scheduled.task_id == task.task_id
        offer = dispatcher.get_offer_for_worker(worker_id)
        assert offer is not None and offer.task_id == task.task_id
        return offer

    return schedule


@pytest.fixture
def start_offer(make_start_offer):
    return make_start_offer()


@pytest.fixture
def start_proof(client, worker_secrets):
    def issue(offer_or_poll_dict, *, worker_id=WORKER_A, purpose="worker_start", changes=None):
        challenge = client.post(CHALLENGE_PATH, json={"node_id": worker_id, "purpose": purpose})
        assert challenge.status_code == 200
        nonce = challenge.json()["nonce"]
        offer = (
            offer_or_poll_dict if isinstance(offer_or_poll_dict, dict)
            else offer_or_poll_dict.model_dump(mode="json")
        )
        body = {"node_id": worker_id, "nonce": nonce}
        body.update({field: offer[field] for field in ("task_id", "attempt_id", "controller_epoch")})
        if changes is not None:
            body.update(changes)
        signature = create_signature(
            worker_id, nonce, worker_secrets[worker_id],
            purpose=purpose, payload_digest=execution_body_digest(body),
        )
        return {**body, "signature": signature}

    return issue


def _assert_start_denied(response, status, *redacted_strings):
    assert response.status_code == status
    assert response.headers["Cache-Control"] == "no-store"
    data = response.json()
    assert "offer" not in data and "request" not in data and "payload" not in data
    assert "start-private-payload" not in response.text
    assert all(value not in response.text for value in redacted_strings)


def _assert_poll_assignment(client, poll_proof, offer):
    response = client.post(POLL_PATH, json=poll_proof())
    assert response.status_code == 200
    result = response.json()
    assert set(result) == {"task_id", "attempt_id", "controller_epoch", "expires_at"}
    assert result["task_id"] == offer.task_id
    assert result["attempt_id"] == str(offer.attempt_id)
    assert result["controller_epoch"] == str(offer.controller_epoch)
    return result


def test_start_returns_only_the_authorized_execution_request_and_commits_once(
    app, client, poll_proof, start_offer, start_proof, monkeypatch,
):
    dispatcher = app.state.execution_dispatcher
    before = dispatcher.get_execution_snapshot(start_offer.task_id)
    polled = _assert_poll_assignment(client, poll_proof, start_offer)
    proof = start_proof(polled)
    wire_body = json.dumps(proof, indent=2).replace('"task_id"', '"task\\u005fid"').encode("utf-8")
    authenticator = app.state.identity_authenticator
    verify_execution = authenticator.verify_execution
    verified_bodies = []

    def record_wire_body(*args, **kwargs):
        verified_bodies.append(kwargs["body"])
        return verify_execution(*args, **kwargs)

    monkeypatch.setattr(authenticator, "verify_execution", record_wire_body)
    response = client.post(START_PATH, content=wire_body, headers={"Content-Type": "application/json"})

    assert response.status_code == 200
    assert response.headers["Cache-Control"] == "no-store"
    assert verified_bodies == [wire_body]
    data = response.json()
    assert set(data) == {"offer", "request"}
    assert set(data["request"]) == set(TaskRequest.model_fields)
    assert proof["signature"] not in response.text and proof["nonce"] not in response.text
    execution = ExecutionRequest.model_validate(data)
    assert execution.offer == start_offer
    assert execution.request == before.task.request
    assert execution.request.payload == START_PAYLOAD
    assert execution.offer.task_id == execution.request.task_id
    running = dispatcher.get_execution_snapshot(start_offer.task_id)
    assert running.task.status is TaskStatus.RUNNING
    assert running.attempt.status is AttemptStatus.RUNNING
    assert running.task.task_version == before.task.task_version + 1
    assert running.task.started_at is not None
    assert running.attempt.started_at is not None


@pytest.mark.parametrize(
    "failure",
    ["signature", "nonce", "expired", "poll", "result", "task_id", "attempt_id", "controller_epoch", "worker"],
)
def test_start_requires_a_matching_fresh_proof_for_the_whole_request(
    app, client, start_offer, start_proof, poll_clock, worker_secrets, failure,
):
    dispatcher = app.state.execution_dispatcher
    before = dispatcher.get_execution_snapshot(start_offer.task_id)
    purpose = f"worker_{failure}" if failure in {"poll", "result"} else "worker_start"
    proof = start_proof(start_offer, purpose=purpose)
    changed = dict(proof)
    if failure in {"signature", "nonce"}:
        value = proof[failure]
        changed[failure] = ("0" if value[0] != "0" else "1") + value[1:]
    elif failure == "expired":
        poll_clock.nonce += 30.0
    elif failure in {"task_id", "attempt_id", "controller_epoch"}:
        changed[failure] = str(uuid4())
    elif failure == "worker":
        changed["node_id"] = WORKER_B
        changed.pop("signature")
        changed["signature"] = create_signature(
            WORKER_B, changed["nonce"], worker_secrets[WORKER_B],
            purpose="worker_start", payload_digest=execution_body_digest(changed),
        )

    response = client.post(START_PATH, json=changed)

    _assert_start_denied(response, 401, proof["nonce"], proof["signature"])
    assert dispatcher.get_execution_snapshot(start_offer.task_id) == before
    if failure in {"signature", "task_id", "attempt_id", "controller_epoch"}:
        # A matching nonce is consumed even when the body digest or HMAC fails.
        _assert_start_denied(client.post(START_PATH, json=proof), 401)
        assert dispatcher.get_execution_snapshot(start_offer.task_id) == before


def test_start_replay_is_unauthenticated_and_fresh_duplicate_cannot_grant_payload(
    app, client, start_offer, start_proof,
):
    dispatcher = app.state.execution_dispatcher
    proof = start_proof(start_offer)
    assert client.post(START_PATH, json=proof).status_code == 200
    started = dispatcher.get_execution_snapshot(start_offer.task_id)

    _assert_start_denied(client.post(START_PATH, json=proof), 401)
    fresh_proof = start_proof(start_offer)
    _assert_start_denied(client.post(START_PATH, json=fresh_proof), 409)
    assert dispatcher.get_execution_snapshot(start_offer.task_id) == started


@pytest.mark.parametrize(
    "changes",
    [
        pytest.param({"task_id": ""}, id="empty-task"),
        pytest.param({"task_id": "t" * 512}, id="oversized-task-string"),
        pytest.param({"task_id": 15}, id="non-string-task"),
        pytest.param({"attempt_id": "not-a-uuid"}, id="invalid-attempt-uuid"),
        pytest.param({"controller_epoch": 123}, id="non-string-epoch"),
        pytest.param({"nonce": "A" * 64}, id="uppercase-nonce"),
        pytest.param({"signature": "a" * 63}, id="short-signature"),
        pytest.param({"payload": {"input": "client-private-payload"}}, id="no-client-payload"),
        pytest.param({"selected_trust_version": 500}, id="no-client-trust-version"),
        pytest.param({"runtime": "online"}, id="no-client-runtime"),
        pytest.param({"purpose": "worker_start"}, id="no-client-purpose"),
    ],
)
def test_start_rejects_invalid_request_fields(client, start_offer, start_proof, changes):
    proof = start_proof(start_offer)
    response = client.post(START_PATH, json={**proof, **changes})
    _assert_start_denied(response, 422, "client-private-payload", proof["nonce"], proof["signature"])


@pytest.mark.parametrize(
    "key", ["node_id", "nonce", "signature", "task_id", "attempt_id", "controller_epoch"],
)
def test_start_requires_every_field(client, start_offer, start_proof, key):
    proof = start_proof(start_offer)
    del proof[key]
    _assert_start_denied(client.post(START_PATH, json=proof), 422)


@pytest.mark.parametrize(
    "suffix",
    [
        pytest.param(b",", id="truncated-json"),
        pytest.param(b',"task\\u005fid":"duplicate-private-value"}', id="duplicate-key"),
        pytest.param(b',"nonfinite":NaN}', id="nonfinite-json"),
        pytest.param(b',"bad":"\xff"}', id="invalid-utf8"),
        pytest.param(b',"bad":"\\ud800"}', id="invalid-unicode-codepoint"),
    ],
)
def test_start_rejects_invalid_json_without_echoing_submitted_values(client, start_offer, start_proof, suffix):
    proof = start_proof(start_offer)
    wire_body = json.dumps(proof).encode("utf-8")[:-1] + suffix
    response = client.post(START_PATH, content=wire_body, headers={"Content-Type": "application/json"})
    _assert_start_denied(response, 422, "duplicate-private-value", proof["signature"])


def test_start_applies_a_byte_limit_even_to_oversized_json_whitespace(client, start_offer, start_proof):
    proof = start_proof(start_offer)
    wire_body = json.dumps(proof).encode("utf-8") + b" " * (1024 * 1024)
    response = client.post(START_PATH, content=wire_body, headers={"Content-Type": "application/json"})
    _assert_start_denied(response, 413, proof["signature"])


def test_start_rejects_a_chunked_overflow_without_reading_to_the_end(app):
    chunks = [b" " * 4096, b" "]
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
        "path": START_PATH,
        "raw_path": START_PATH.encode("ascii"),
        "query_string": b"",
        "root_path": "",
        "headers": [(b"content-type", b"application/json"), (b"transfer-encoding", b"chunked")],
        "client": ("127.0.0.1", 40000),
        "server": ("127.0.0.1", 80),
    }

    anyio.run(app, scope, receive, send)

    assert not chunks
    assert messages[0]["type"] == "http.response.start"
    assert messages[0]["status"] == 413
    assert (b"cache-control", b"no-store") in messages[0]["headers"]


def test_start_uses_indistinguishable_errors_for_unknown_and_foreign_attempts(
    app, client, start_offer, start_proof,
):
    dispatcher = app.state.execution_dispatcher
    before = dispatcher.get_execution_snapshot(start_offer.task_id)
    unknown = start_proof(start_offer, changes={"attempt_id": str(uuid4())})
    wrong_task = start_proof(start_offer, changes={"task_id": "unrelated-task"})
    foreign = start_proof(start_offer, worker_id=WORKER_B, changes={"controller_epoch": str(uuid4())})
    requests = [unknown, wrong_task, foreign]
    responses = [client.post(START_PATH, json=proof) for proof in requests]

    for response, proof in zip(responses, requests, strict=True):
        _assert_start_denied(response, 404, proof["signature"])
    assert responses[0].json() == responses[1].json() == responses[2].json()
    assert dispatcher.get_execution_snapshot(start_offer.task_id) == before


@pytest.mark.parametrize(
    "change", ["revoked", "trust-expired", "trust-version", "data-class", "runtime", "heartbeat-timeout"],
)
def test_start_rechecks_live_eligibility_after_poll(
    app, client, make_start_offer, start_proof, poll_clock, poll_proof, monkeypatch, change,
):
    offer = make_start_offer(
        trust_minutes=1 if change == "trust-expired" else 10,
        max_latency_ms=10 if change == "runtime" else None,
    )
    polled = _assert_poll_assignment(client, poll_proof, offer)
    nodes = app.state.node_registry
    tasks = app.state.task_service
    dispatcher = app.state.execution_dispatcher
    queued = tasks.submit_task(TaskRequest(task_type=TaskType.CLASSIFICATION))

    if change == "revoked":
        nodes.revoke_node(
            WORKER_A, expected_version=offer.selected_trust_version,
            revoked_by="test-admin", reason="revocation-private-diagnostic",
        )
    elif change == "trust-expired":
        poll_clock.wall = nodes.get(WORKER_A, refresh_runtime=False).trust.expires_at
        assert poll_clock.wall < offer.expires_at
    elif change in {"trust-version", "data-class"}:
        authorize_execution = nodes.authorize_execution

        def override_authorized_snapshot(worker_id, authorize, **kwargs):
            def check_changed_snapshot(node):
                # The public state machine has no in-place reapproval or policy edit.
                if change == "trust-version":
                    node.trust.version += 1
                else:
                    node.trust.allowed_data_classes = [DataClassification.INTERNAL]
                return authorize(node)

            return authorize_execution(worker_id, check_changed_snapshot, **kwargs)

        monkeypatch.setattr(nodes, "authorize_execution", override_authorized_snapshot)
    elif change == "runtime":
        nodes.update_runtime(WORKER_A, ResourceSnapshot(
            gpu_metrics_available=False, latency_ms=20, collected_at=poll_clock.wall,
        ))
    else:
        poll_clock.heartbeat += 60.0

    before_node = nodes.get(WORKER_A, refresh_runtime=False)
    before = dispatcher.get_execution_snapshot(offer.task_id)
    before_queue = tasks._queue.snapshot()
    before_offer_index = dispatcher._attempts.list_offers_for_worker(WORKER_A)
    response = client.post(START_PATH, json=start_proof(polled))

    _assert_start_denied(response, 403, "revocation-private-diagnostic", "trust_version_changed")
    assert nodes.get(WORKER_A, refresh_runtime=False) == before_node
    assert dispatcher.get_execution_snapshot(offer.task_id) == before
    assert dispatcher._attempts.list_offers_for_worker(WORKER_A) == before_offer_index
    assert tasks.get_task(queued.task_id) == queued
    assert tasks._queue.snapshot() == before_queue


def test_start_rejects_a_stale_bound_epoch_before_committing(
    app, client, start_offer, start_proof,
):
    dispatcher = app.state.execution_dispatcher
    before = dispatcher.get_execution_snapshot(start_offer.task_id)
    stale = start_proof(start_offer, changes={"controller_epoch": str(uuid4())})

    _assert_start_denied(client.post(START_PATH, json=stale), 409)
    assert dispatcher.get_execution_snapshot(start_offer.task_id) == before


def test_start_rejects_an_expired_owned_attempt_with_its_existing_timeout_transition(
    app, client, start_offer, start_proof, poll_clock, poll_proof,
):
    dispatcher = app.state.execution_dispatcher
    tasks = app.state.task_service
    queued = tasks.submit_task(TaskRequest(task_type=TaskType.CLASSIFICATION))
    before_queue = tasks._queue.snapshot()
    before = dispatcher.get_execution_snapshot(start_offer.task_id)
    polled = _assert_poll_assignment(client, poll_proof, start_offer)
    poll_clock.wall = start_offer.expires_at

    _assert_start_denied(client.post(START_PATH, json=start_proof(polled)), 410)
    expired = dispatcher.get_execution_snapshot(start_offer.task_id)
    assert expired.task.status is TaskStatus.FAILED
    assert expired.task.error_code == "execution_timeout"
    assert expired.task.task_version == before.task.task_version + 1
    assert expired.attempt.status is AttemptStatus.EXPIRED
    assert expired.attempt.started_at is None
    assert expired.receipt is None
    assert tasks.get_task(queued.task_id) == queued
    assert tasks._queue.snapshot() == before_queue

    _assert_start_denied(client.post(START_PATH, json=start_proof(polled)), 410)
    assert dispatcher.get_execution_snapshot(start_offer.task_id) == expired


@pytest.mark.parametrize("status", [TaskStatus.CANCELLED, TaskStatus.COMPLETED])
def test_start_cannot_reopen_a_cancelled_or_completed_attempt(
    app, client, start_offer, start_proof, status,
):
    dispatcher = app.state.execution_dispatcher
    if status is TaskStatus.CANCELLED:
        task = dispatcher.get_execution_snapshot(start_offer.task_id).task
        dispatcher.cancel(start_offer.task_id, task.task_version)
    else:
        assert client.post(START_PATH, json=start_proof(start_offer)).status_code == 200
        dispatcher.submit_result(WORKER_A, ExecutionResponse(
            task_id=start_offer.task_id,
            attempt_id=start_offer.attempt_id,
            controller_epoch=start_offer.controller_epoch,
            success=True,
        ))
    terminal = dispatcher.get_execution_snapshot(start_offer.task_id)
    assert terminal.task.status is status

    _assert_start_denied(client.post(START_PATH, json=start_proof(start_offer)), 409)
    assert dispatcher.get_execution_snapshot(start_offer.task_id) == terminal


def test_start_without_a_dispatcher_fails_closed(app, start_offer, start_proof, client):
    proof = start_proof(start_offer)
    dispatcher = app.state.execution_dispatcher
    app.state.execution_dispatcher = None
    try:
        _assert_start_denied(client.post(START_PATH, json=proof), 503, proof["signature"])
    finally:
        app.state.execution_dispatcher = dispatcher


def test_start_sanitizes_unexpected_execution_errors(app, client, start_offer, start_proof, monkeypatch):
    attempts = app.state.execution_dispatcher._attempts

    def fail(attempt_id):
        raise RuntimeError("unexpected-private-execution-diagnostic")

    monkeypatch.setattr(attempts, "get_attempt", fail)
    proof = start_proof(start_offer)
    response = client.post(START_PATH, json=proof)

    _assert_start_denied(response, 500, proof["signature"], "unexpected-private-execution-diagnostic")


_WIRE_MARKER = "private Start task input"


def _too_deep_payload():
    private_value = _WIRE_MARKER
    for _ in range(40):
        private_value = [private_value]
    # Neutral field name: this fixture tests wire-depth rejection, and the
    # Stage 4.3 classifier would otherwise raise a "secret" field to RESTRICTED.
    return {"nested": private_value}


@pytest.mark.parametrize(
    "payload",
    [
        pytest.param(
            {"items": [{"name": "one", "flags": [True, None, False]}, [1, 1.25, -9, 0]]},
            id="nested-json",
        ),
        pytest.param({"省份": "四川", "symbols": ["café", "🚀"]}, id="unicode"),
    ],
)
def test_start_wire_preserves_valid_json_payload(client, make_start_offer, start_proof, payload):
    offer = make_start_offer(payload=payload)

    response = client.post(START_PATH, json=start_proof(offer))

    assert response.status_code == 200
    assert response.headers["cache-control"] == "no-store"
    assert response.headers["content-type"] == "application/json"
    assert response.json()["request"]["payload"] == payload


@pytest.mark.parametrize(
    ("payload", "bypass_classification"),
    [
        pytest.param(
            {"private": _WIRE_MARKER, "object": object()},
            False, id="unsupported-object",
        ),
        pytest.param(
            {"private": _WIRE_MARKER, "tuple": (1, 2)},
            False, id="tuple-must-not-be-coerced",
        ),
        pytest.param(
            {"private": _WIRE_MARKER, 1: True},
            False, id="non-string-object-key",
        ),
        pytest.param(
            {"private": _WIRE_MARKER, "invalid": float("nan")},
            False, id="nan",
        ),
        pytest.param(
            {"private": _WIRE_MARKER, "invalid": float("inf")},
            False, id="infinity",
        ),
        pytest.param(
            {"private": _WIRE_MARKER, "text": "\ud800"},
            False, id="unpaired-surrogate",
        ),
        pytest.param(_too_deep_payload(), True, id="excessive-depth"),
        pytest.param(
            {"private": _WIRE_MARKER, "text": "🚀" * (1024 * 1024 // 4 + 1)},
            False, id="serialized-utf8-size",
        ),
    ],
)
def test_start_wire_failure_cannot_publish_running_or_leak_payload(
    app, client, make_start_offer, start_proof, payload,
    bypass_classification, monkeypatch,
):
    if bypass_classification:
        # This case tests the wire depth defense, not classification. The
        # fail-closed classifier would reject this internal deep payload at
        # TaskService submission, so bypass it only here to keep the wire
        # encoding defense covered. External submissions cannot use this path.
        monkeypatch.setattr(
            "backend.tasks.service.classify_task_data",
            lambda payload, declared: SimpleNamespace(data_class=declared),
        )

    offer = make_start_offer(payload=payload)
    dispatcher = app.state.execution_dispatcher
    before = dispatcher.get_execution_snapshot(offer.task_id)

    response = client.post(START_PATH, json=start_proof(offer))

    _assert_start_denied(response, 500, _WIRE_MARKER)
    after = dispatcher.get_execution_snapshot(offer.task_id)
    assert after.task.status is TaskStatus.SCHEDULED
    assert after.task.task_version == before.task.task_version
    assert after.attempt == before.attempt
    assert after.attempt.status is AttemptStatus.OFFERED
    assert after.receipt is None


@pytest.mark.parametrize("due", [False, True], ids=["wire-rejection", "attempt-expiry"])
def test_start_does_not_copy_unsupported_payload_object(
    app, client, make_start_offer, start_proof, poll_clock, due,
):
    copy_calls = 0
    armed = False

    class CopyProbe:
        def __deepcopy__(self, memo):
            nonlocal copy_calls
            copy_calls += 1
            if armed:
                raise RuntimeError(_WIRE_MARKER)
            return type(self)()

    offer = make_start_offer(payload={"object": CopyProbe()})
    dispatcher = app.state.execution_dispatcher
    before = dispatcher.get_execution_snapshot(offer.task_id)
    proof = start_proof(offer)
    copies_before_request = copy_calls
    if due:
        poll_clock.wall = offer.expires_at

    armed = True
    try:
        response = client.post(START_PATH, json=proof)
    finally:
        armed = False

    _assert_start_denied(response, 410 if due else 500, _WIRE_MARKER)
    assert copy_calls == copies_before_request
    after = dispatcher.get_execution_snapshot(offer.task_id)
    assert after.task.status is (TaskStatus.FAILED if due else TaskStatus.SCHEDULED)
    assert after.task.task_version == before.task.task_version + int(due)
    assert after.attempt.status is (AttemptStatus.EXPIRED if due else AttemptStatus.OFFERED)


def test_start_checks_deadline_after_response_preparation(
    app, client, start_offer, start_proof, poll_clock, monkeypatch,
):
    encode_grant = execution.encode_execution_grant

    def advance_to_deadline(offer, request):
        body = encode_grant(offer, request)
        poll_clock.wall = offer.expires_at
        return body

    monkeypatch.setattr(execution, "encode_execution_grant", advance_to_deadline)
    dispatcher = app.state.execution_dispatcher
    before = dispatcher.get_execution_snapshot(start_offer.task_id)

    _assert_start_denied(client.post(START_PATH, json=start_proof(start_offer)), 410)
    after = dispatcher.get_execution_snapshot(start_offer.task_id)
    assert after.task.status is TaskStatus.FAILED
    assert after.task.task_version == before.task.task_version + 1
    assert after.attempt.status is AttemptStatus.EXPIRED


def _start_race_harness(app):
    return SimpleNamespace(
        tasks=app.state.task_service,
        attempts=app.state.execution_dispatcher._attempts,
    )


def test_concurrent_http_start_publishes_exactly_one_grant(
    app, client, start_offer, start_proof, poll_proof, monkeypatch,
):
    dispatcher = app.state.execution_dispatcher
    before = dispatcher.get_execution_snapshot(start_offer.task_id)
    first_proof, second_proof = start_proof(start_offer), start_proof(start_offer)
    assert first_proof["nonce"] != second_proof["nonce"]

    first, second = ordered_execution_race(
        _start_race_harness(app), monkeypatch, TaskStatus.RUNNING,
        lambda: client.post(START_PATH, json=first_proof),
        lambda: client.post(START_PATH, json=second_proof),
    )

    granted = first.result(timeout=CONCURRENCY_TIMEOUT)
    assert granted.status_code == 200
    assert granted.json()["request"]["payload"] == before.task.request.payload
    _assert_start_denied(second.result(timeout=CONCURRENCY_TIMEOUT), 409)
    after = dispatcher.get_execution_snapshot(start_offer.task_id)
    assert after.task.status is TaskStatus.RUNNING
    assert after.attempt.status is AttemptStatus.RUNNING
    assert after.task.task_version == before.task.task_version + 1
    polled = client.post(POLL_PATH, json=poll_proof())
    assert polled.status_code == 204
    assert polled.content == b""


@pytest.mark.parametrize("start_wins", [True, False], ids=["start-first", "revocation-first"])
def test_http_start_and_trust_revocation_respect_existing_authorization_order(
    app, client, start_offer, start_proof, monkeypatch, start_wins,
):
    dispatcher = app.state.execution_dispatcher
    nodes = app.state.node_registry
    before = dispatcher.get_execution_snapshot(start_offer.task_id)
    proof = start_proof(start_offer)

    def post_start():
        return client.post(START_PATH, json=proof)

    def revoke():
        return nodes.revoke_node(
            start_offer.worker_id,
            expected_version=start_offer.selected_trust_version,
            revoked_by="test-admin",
            reason="Permission withdrawn",
        )

    if start_wins:
        committing, resume = pause_after_task_commit(_start_race_harness(app), monkeypatch, TaskStatus.RUNNING)
        observed_node_lock = ObservedLock(nodes._trust_locks[start_offer.worker_id])
        monkeypatch.setitem(nodes._trust_locks, start_offer.worker_id, observed_node_lock)
        with ThreadPoolExecutor(max_workers=2) as executor:
            start_future = executor.submit(post_start)
            try:
                assert committing.wait(CONCURRENCY_TIMEOUT)
                revoke_future = executor.submit(revoke)
                assert observed_node_lock.waiting.wait(CONCURRENCY_TIMEOUT)
            finally:
                resume.set()
            start_response = start_future.result(timeout=CONCURRENCY_TIMEOUT)
            revoked = revoke_future.result(timeout=CONCURRENCY_TIMEOUT)
        assert start_response.status_code == 200
        assert start_response.json()["request"]["payload"] == before.task.request.payload
        expected_task, expected_attempt = TaskStatus.RUNNING, AttemptStatus.RUNNING
    else:
        entering_gate = Event()
        enter_gate = Event()
        authorize = nodes.authorize_execution

        def paused_authorization(*args, **kwargs):
            entering_gate.set()
            assert enter_gate.wait(CONCURRENCY_TIMEOUT)
            return authorize(*args, **kwargs)

        monkeypatch.setattr(nodes, "authorize_execution", paused_authorization)
        with ThreadPoolExecutor(max_workers=2) as executor:
            start_future = executor.submit(post_start)
            try:
                assert entering_gate.wait(CONCURRENCY_TIMEOUT)
                revoked = executor.submit(revoke).result(timeout=CONCURRENCY_TIMEOUT)
            finally:
                enter_gate.set()
            start_response = start_future.result(timeout=CONCURRENCY_TIMEOUT)
        _assert_start_denied(start_response, 403)
        expected_task, expected_attempt = TaskStatus.SCHEDULED, AttemptStatus.OFFERED

    assert revoked.trust.status is TrustStatus.REVOKED
    after = dispatcher.get_execution_snapshot(start_offer.task_id)
    assert after.task.status is expected_task
    assert after.attempt.status is expected_attempt
    assert after.task.task_version == before.task.task_version + int(start_wins)


@pytest.mark.parametrize("start_wins", [True, False], ids=["start-first", "cancellation-first"])
def test_http_start_and_cancellation_preserve_one_transition(
    app, client, start_offer, start_proof, monkeypatch, start_wins,
):
    dispatcher = app.state.execution_dispatcher
    before = dispatcher.get_execution_snapshot(start_offer.task_id)
    proof = start_proof(start_offer)

    def post_start():
        return client.post(START_PATH, json=proof)

    def cancel():
        return dispatcher.cancel(start_offer.task_id, before.task.task_version)

    if start_wins:
        started, cancelled = ordered_execution_race(
            _start_race_harness(app), monkeypatch, TaskStatus.RUNNING, post_start, cancel,
        )
        assert started.result(timeout=CONCURRENCY_TIMEOUT).status_code == 200
        with pytest.raises(TaskVersionConflict):
            cancelled.result(timeout=CONCURRENCY_TIMEOUT)
        expected_task, expected_attempt = TaskStatus.RUNNING, AttemptStatus.RUNNING
    else:
        cancelled, started = ordered_execution_race(
            _start_race_harness(app), monkeypatch, TaskStatus.CANCELLED, cancel, post_start,
        )
        assert cancelled.result(timeout=CONCURRENCY_TIMEOUT).status is TaskStatus.CANCELLED
        _assert_start_denied(started.result(timeout=CONCURRENCY_TIMEOUT), 409)
        expected_task, expected_attempt = TaskStatus.CANCELLED, AttemptStatus.CANCELLED

    after = dispatcher.get_execution_snapshot(start_offer.task_id)
    assert after.task.status is expected_task
    assert after.attempt.status is expected_attempt
    assert after.task.task_version == before.task.task_version + 1


@pytest.mark.parametrize("start_wins", [True, False], ids=["start-first", "expiration-first"])
def test_http_start_and_expiration_respect_the_attempt_deadline(
    app, client, start_offer, start_proof, poll_clock, monkeypatch, start_wins,
):
    dispatcher = app.state.execution_dispatcher
    before = dispatcher.get_execution_snapshot(start_offer.task_id)
    proof = start_proof(start_offer)

    def post_start():
        return client.post(START_PATH, json=proof)

    def expire():
        poll_clock.wall = start_offer.expires_at
        return dispatcher.expire_attempts()

    if start_wins:
        started, expired = ordered_execution_race(
            _start_race_harness(app), monkeypatch, TaskStatus.RUNNING, post_start, expire,
        )
        assert started.result(timeout=CONCURRENCY_TIMEOUT).status_code == 200
    else:
        expired, started = ordered_execution_race(
            _start_race_harness(app), monkeypatch, TaskStatus.FAILED, expire, post_start,
        )
        _assert_start_denied(started.result(timeout=CONCURRENCY_TIMEOUT), 410)

    after = dispatcher.get_execution_snapshot(start_offer.task_id)
    assert expired.result(timeout=CONCURRENCY_TIMEOUT) == [after.attempt]
    assert after.task.status is TaskStatus.FAILED
    assert after.task.error_code == "execution_timeout"
    assert after.attempt.status is AttemptStatus.EXPIRED
    assert after.task.task_version == before.task.task_version + 1 + int(start_wins)
