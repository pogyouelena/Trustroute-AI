import json
from copy import deepcopy
from datetime import timedelta
from types import SimpleNamespace
from uuid import uuid4

import anyio
import pytest

from backend.models.execution import AttemptStatus, ExecutionRequest, ExecutionResponse, ResultReceipt
from backend.models.runtime_state import RuntimeStatus
from backend.models.task import TaskRequest, TaskStatus, TaskType
from backend.models.trust_state import TrustStatus
from backend.security.execution_body import MAX_EXECUTION_BODY_BYTES, MAX_EXECUTION_JSON_DEPTH, execution_body_digest
from backend.security.identity import create_signature
from backend.tasks.registry import TaskVersionConflict
from tests.test_execution import CONCURRENCY_TIMEOUT, ordered_execution_race
from tests.test_worker_challenge_api import (
    CHALLENGE_PATH,
    WORKER_A,
    WORKER_B,
    app,
    client,
    worker_secrets,
)
from tests.test_worker_poll_api import POLL_PATH, poll_clock, poll_proof
from tests.test_worker_start_api import (
    START_PATH,
    START_PAYLOAD,
    make_start_offer,
    start_offer,
    start_proof,
)


RESULT_PATH = "/api/v1/worker/result"
RESULT_OUTPUT = {
    "prediction": "private result output",
    "nested": {"signature": "private nested signature", "score": 0.875},
}
_RESULT_FIELDS = {"task_id", "attempt_id", "controller_epoch"}
_RECEIPT_FIELDS = {
    "task_id", "attempt_id", "worker_id", "controller_epoch", "status",
    "task_version", "result_digest", "accepted_at",
}


@pytest.fixture
def running_offer(client, start_offer, start_proof):
    response = client.post(START_PATH, json=start_proof(start_offer))
    assert response.status_code == 200
    assert ExecutionRequest.model_validate(response.json()).offer == start_offer
    return start_offer


def _sign_result_body(body, secret, *, purpose="worker_result"):
    return create_signature(
        body["node_id"],
        body["nonce"],
        secret,
        purpose=purpose,
        payload_digest=execution_body_digest(body),
    )


@pytest.fixture
def make_result_proof(client, worker_secrets):
    def issue(assignment, *, worker_id=WORKER_A, purpose="worker_result", **result_changes):
        challenge = client.post(CHALLENGE_PATH, json={"node_id": worker_id, "purpose": purpose})
        assert challenge.status_code == 200
        values = assignment if isinstance(assignment, dict) else assignment.model_dump(mode="json")
        body = {name: values[name] for name in _RESULT_FIELDS}
        body.update(
            node_id=worker_id, nonce=challenge.json()["nonce"], success=True,
            output=deepcopy(RESULT_OUTPUT),
        )
        body.update(result_changes)
        return {**body, "signature": _sign_result_body(body, worker_secrets[worker_id], purpose=purpose)}

    return issue


def _assert_result_denied(response, status, *redacted_strings):
    assert response.status_code == status
    assert response.headers["Cache-Control"] == "no-store"
    assert set(response.json()) == {"detail"}
    assert "private result output" not in response.text
    assert "private nested signature" not in response.text
    assert "start-private-payload" not in response.text
    assert all(value not in response.text for value in redacted_strings)


def _parse_receipt(response):
    assert response.status_code == 200
    assert response.headers["Cache-Control"] == "no-store"
    body = response.json()
    assert set(body) == _RECEIPT_FIELDS
    return ResultReceipt.model_validate(body)


def _compact_bytes(body):
    return json.dumps(body, ensure_ascii=False, separators=(",", ":")).encode("utf-8")


def test_worker_result_documents_the_authenticated_request_and_receipt(client):
    schema = client.get("/openapi.json").json()
    operation = schema["paths"][RESULT_PATH]["post"]
    request = operation["requestBody"]["content"]["application/json"]["schema"]
    assert request["additionalProperties"] is False
    assert set(request["required"]) == _RESULT_FIELDS | {"node_id", "nonce", "signature", "success"}
    assert set(request["properties"]) == set(request["required"]) | {
        "output", "latency_ms", "error_code", "error_message",
    }
    assert request["properties"]["attempt_id"]["format"] == "uuid"
    assert request["properties"]["controller_epoch"]["format"] == "uuid"
    assert request["properties"]["success"]["type"] == "boolean"
    assert set(operation["responses"]) == {"200", "401", "404", "409", "410", "413", "422", "500", "503"}
    response_ref = operation["responses"]["200"]["content"]["application/json"]["schema"]["$ref"]
    receipt = schema["components"]["schemas"][response_ref.rsplit("/", 1)[-1]]
    assert set(receipt["properties"]) == _RECEIPT_FIELDS


def test_worker_http_workflow_poll_start_compute_result_and_receipt(
    app, client, poll_clock, start_offer, poll_proof, start_proof, make_result_proof, monkeypatch,
):
    dispatcher = app.state.execution_dispatcher
    polled = client.post(POLL_PATH, json=poll_proof())
    assert polled.status_code == 200
    assignment = polled.json()
    assert assignment["task_id"] == start_offer.task_id
    assert assignment["attempt_id"] == str(start_offer.attempt_id)
    assert assignment["controller_epoch"] == str(start_offer.controller_epoch)

    granted = client.post(START_PATH, json=start_proof(assignment))
    assert granted.status_code == 200
    grant = ExecutionRequest.model_validate(granted.json())
    assert grant.offer == start_offer
    assert grant.request.payload == START_PAYLOAD
    before = dispatcher.get_execution_snapshot(grant.offer.task_id)
    assert before.task.status is TaskStatus.RUNNING
    assert before.attempt.status is AttemptStatus.RUNNING

    computed = deepcopy(RESULT_OUTPUT)
    computed["count"] = len(grant.request.payload["input"])
    computed["label"] = "étiquette"
    proof = make_result_proof(grant.offer, output=computed, latency_ms=125.5)
    raw = json.dumps(proof, indent=2).replace('"task_id"', '"task\\u005fid"').encode()
    verifier = app.state.identity_authenticator.verify_execution
    verification_inputs = []

    def capture_body(*args, **kwargs):
        verification_inputs.append((kwargs["purpose"], kwargs["body"]))
        return verifier(*args, **kwargs)

    monkeypatch.setattr(app.state.identity_authenticator, "verify_execution", capture_body)
    response = client.post(RESULT_PATH, content=raw, headers={"Content-Type": "application/json"})
    receipt = _parse_receipt(response)
    assert verification_inputs == [("worker_result", raw)]
    assert receipt.task_id == grant.request.task_id
    assert receipt.attempt_id == grant.offer.attempt_id
    assert receipt.controller_epoch == grant.offer.controller_epoch
    assert receipt.worker_id == WORKER_A
    assert receipt.status is TaskStatus.COMPLETED
    assert receipt.task_version == before.task.task_version + 1
    assert receipt.accepted_at == poll_clock.wall
    expected = ExecutionResponse(
        task_id=grant.request.task_id, attempt_id=grant.offer.attempt_id,
        controller_epoch=grant.offer.controller_epoch, success=True, output=computed, latency_ms=125.5,
    )
    assert receipt.result_digest == expected.result_digest()

    after = dispatcher.get_execution_snapshot(grant.offer.task_id)
    assert after.task.status is TaskStatus.COMPLETED
    assert after.attempt.status is AttemptStatus.COMPLETED
    assert after.task.task_version == receipt.task_version
    assert after.task.result.output == computed
    assert after.task.result.latency_ms == 125.5
    assert after.receipt == receipt
    for private in (computed["prediction"], "start-private-payload", proof["nonce"], proof["signature"]):
        assert private not in response.text


def test_authenticated_computation_failure_preserves_controller_metadata(
    app, client, running_offer, make_result_proof, caplog,
):
    dispatcher = app.state.execution_dispatcher
    before = dispatcher.get_execution_snapshot(running_offer.task_id)
    worker_code = "private_worker_error_code"
    worker_message = "private worker diagnostic"
    proof = make_result_proof(
        running_offer, success=False, output=None, error_code=worker_code, error_message=worker_message,
    )

    response = client.post(RESULT_PATH, json=proof)
    receipt = _parse_receipt(response)
    after = dispatcher.get_execution_snapshot(running_offer.task_id)

    assert receipt.status is TaskStatus.FAILED
    assert after.task.status is TaskStatus.FAILED
    assert after.attempt.status is AttemptStatus.FAILED
    assert after.task.task_version == before.task.task_version + 1 == receipt.task_version
    assert after.task.error_code == "worker_execution_failed"
    assert after.task.result.error_code == "worker_execution_failed"
    assert after.task.result.success is False
    assert after.task.result.output is None
    assert after.task.result.error_message is None
    assert after.receipt == receipt
    for private in (worker_code, worker_message, proof["signature"]):
        assert private not in response.text
        assert private not in repr(after.task)
        assert private not in caplog.text


def test_successful_result_accepts_omitted_optional_fields(
    app, client, running_offer, make_result_proof, worker_secrets,
):
    proof = make_result_proof(running_offer)
    proof.pop("output")
    proof.pop("signature")
    proof["signature"] = _sign_result_body(proof, worker_secrets[WORKER_A])

    receipt = _parse_receipt(client.post(RESULT_PATH, json=proof))
    completed = app.state.execution_dispatcher.get_execution_snapshot(receipt.task_id).task.result
    assert receipt.status is TaskStatus.COMPLETED
    assert completed.output is None
    assert completed.latency_ms is None


@pytest.mark.parametrize(
    "change",
    [
        "signature", "nonce", "expired", "unknown-worker", "worker-spoof",
        "poll-purpose", "start-purpose", "task_id", "attempt_id", "controller_epoch",
        "output", "nested-signature", "success", "latency_ms", "error_code", "error_message",
    ],
)
def test_result_cannot_use_an_invalid_or_modified_proof(
    app, client, running_offer, make_result_proof, poll_clock, worker_secrets, change,
):
    dispatcher = app.state.execution_dispatcher
    before = dispatcher.get_execution_snapshot(running_offer.task_id)
    purpose = {"poll-purpose": "worker_poll", "start-purpose": "worker_start"}.get(change, "worker_result")
    if change in {"success", "error_code", "error_message"}:
        proof = make_result_proof(
            running_offer, purpose=purpose, success=False, output=None,
            error_code="private_old_code", error_message="private old diagnostic",
        )
    else:
        proof = make_result_proof(running_offer, purpose=purpose, latency_ms=20.5)
    changed = deepcopy(proof)
    if change in {"signature", "nonce"}:
        value = changed[change]
        changed[change] = ("0" if value[0] != "0" else "1") + value[1:]
    elif change == "expired":
        poll_clock.nonce += 30.0
    elif change == "unknown-worker":
        changed["node_id"] = "worker-unknown"
    elif change == "worker-spoof":
        changed["node_id"] = WORKER_B
        changed.pop("signature")
        changed["signature"] = _sign_result_body(changed, worker_secrets[WORKER_B])
    elif change in {"task_id", "attempt_id", "controller_epoch"}:
        changed[change] = str(uuid4())
    elif change == "output":
        changed["output"]["prediction"] = "private forged output"
    elif change == "nested-signature":
        changed["output"]["nested"]["signature"] = "private forged nested signature"
    elif change == "success":
        # Keep the submitted failure schema valid. The proof binds the opposite Boolean.
        signed = {**changed, "success": True}
        signed.pop("signature")
        changed["signature"] = _sign_result_body(signed, worker_secrets[WORKER_A])
    elif change == "latency_ms":
        changed["latency_ms"] += 1.0
    elif change in {"error_code", "error_message"}:
        changed[change] = "private forged diagnostic"

    response = client.post(RESULT_PATH, json=changed)
    _assert_result_denied(response, 401, proof["nonce"], changed["signature"], "private forged")
    assert dispatcher.get_execution_snapshot(running_offer.task_id) == before
    if change in {"signature", "output", "nested-signature", "latency_ms", "error_code", "error_message"}:
        _assert_result_denied(client.post(RESULT_PATH, json=proof), 401)


@pytest.mark.parametrize(
    "field", ["node_id", "nonce", "signature", "task_id", "attempt_id", "controller_epoch", "success"],
)
def test_result_requires_each_mandatory_field(client, start_offer, make_result_proof, field):
    proof = make_result_proof(start_offer)
    proof.pop(field)
    _assert_result_denied(client.post(RESULT_PATH, json=proof), 422)


@pytest.mark.parametrize(
    "changes",
    [
        pytest.param({"node_id": "not valid"}, id="invalid-node-id"),
        pytest.param({"nonce": "A" * 64}, id="uppercase-nonce"),
        pytest.param({"signature": "x" * 64}, id="invalid-hex-signature"),
        pytest.param({"task_id": ""}, id="empty-task"),
        pytest.param({"task_id": "t" * 257}, id="oversized-task-id"),
        pytest.param({"attempt_id": "not-a-uuid"}, id="invalid-attempt-uuid"),
        pytest.param({"controller_epoch": 100}, id="non-string-epoch"),
        pytest.param({"success": "true"}, id="non-boolean-success"),
        pytest.param({"latency_ms": -1.0}, id="negative-latency"),
        pytest.param({"latency_ms": "1"}, id="non-numeric-latency"),
        pytest.param({"error_code": "private worker diagnostic"}, id="successful-result-code"),
        pytest.param({"error_message": "private worker diagnostic"}, id="successful-result-message"),
        pytest.param({"success": False, "output": None}, id="failure-without-code"),
        pytest.param({"success": False, "error_code": "private code"}, id="failure-with-output"),
        pytest.param({"success": False, "output": None, "error_code": "x" * 101}, id="oversized-error-code"),
        pytest.param({"success": False, "output": None, "error_code": "x" + " " * 100}, id="oversized-before-trim"),
        pytest.param(
            {"success": False, "output": None, "error_code": "private code", "error_message": "x" * 1025},
            id="oversized-error-message",
        ),
        *[
            pytest.param({name: "private owned field"}, id=f"controller-owned-{name}")
            for name in (
                "status", "task_status", "attempt_status", "task_version", "selected_trust_version",
                "accepted_at", "result_digest", "receipt", "worker_id",
            )
        ],
    ],
)
def test_result_strict_validation_and_redaction(client, start_offer, make_result_proof, changes):
    proof = make_result_proof(start_offer)
    response = client.post(RESULT_PATH, json={**proof, **changes})
    _assert_result_denied(
        response, 422, "private worker diagnostic", "private owned field", proof["nonce"], proof["signature"],
    )


@pytest.mark.parametrize(
    "suffix",
    [
        pytest.param(b', "extra":', id="malformed-json"),
        pytest.param(b', "success":true}', id="duplicate-top-level-key"),
        pytest.param(b', "extra":{"nested":1,"nested":2}}', id="duplicate-nested-key"),
        pytest.param(b', "latency_ms":NaN}', id="nan-latency"),
        pytest.param(b', "latency_ms":1e999}', id="infinite-latency"),
        pytest.param(b', "extra":"\xff"}', id="invalid-utf8"),
        pytest.param(b', "extra":"\\ud800"}', id="invalid-unicode-codepoint"),
    ],
)
def test_result_sanitizes_invalid_json(client, start_offer, make_result_proof, suffix):
    proof = make_result_proof(start_offer)
    response = client.post(
        RESULT_PATH, content=_compact_bytes(proof)[:-1] + suffix, headers={"Content-Type": "application/json"},
    )
    _assert_result_denied(response, 422, proof["nonce"], proof["signature"])


def test_result_rejects_nested_output_beyond_canonical_depth(client, start_offer, make_result_proof):
    proof = make_result_proof(start_offer)
    nested = "private nested data"
    for _ in range(MAX_EXECUTION_JSON_DEPTH):
        nested = [nested]
    proof["output"] = nested

    response = client.post(RESULT_PATH, json=proof)

    _assert_result_denied(response, 422, "private nested data", proof["signature"])


def test_result_rejects_nonfinite_values_inside_output(client, start_offer, make_result_proof):
    proof = make_result_proof(start_offer)
    proof["output"] = {"private nested data": [float("inf")]}

    response = client.post(RESULT_PATH, content=_compact_bytes(proof), headers={"Content-Type": "application/json"})

    _assert_result_denied(response, 422, "private nested data", proof["signature"])


def test_result_masks_unexpected_dispatcher_errors(app, client, running_offer, make_result_proof, monkeypatch):
    dispatcher = app.state.execution_dispatcher
    before = dispatcher.get_execution_snapshot(running_offer.task_id)

    def fail(worker_id, result):
        raise RuntimeError("private dispatcher diagnostic")

    monkeypatch.setattr(dispatcher, "submit_result", fail)
    response = client.post(RESULT_PATH, json=make_result_proof(running_offer))

    _assert_result_denied(response, 500, "private dispatcher diagnostic")
    assert dispatcher.get_execution_snapshot(running_offer.task_id) == before


@pytest.mark.parametrize("name", ["identity_authenticator", "execution_dispatcher"])
def test_result_fails_closed_when_a_required_service_is_unavailable(app, client, running_offer, make_result_proof, name):
    proof = make_result_proof(running_offer)
    service = getattr(app.state, name)
    setattr(app.state, name, None)
    try:
        response = client.post(RESULT_PATH, json=proof)
    finally:
        setattr(app.state, name, service)

    _assert_result_denied(response, 503, proof["signature"])


def test_result_accepts_a_full_one_mib_request_including_the_envelope(
    app, client, running_offer, make_result_proof,
):
    base = make_result_proof(running_offer, output={"blob": ""})
    blob = "y" * (MAX_EXECUTION_BODY_BYTES - len(_compact_bytes(base)))
    proof = make_result_proof(running_offer, output={"blob": blob})
    wire = _compact_bytes(proof)
    assert len(wire) == MAX_EXECUTION_BODY_BYTES

    receipt = _parse_receipt(client.post(RESULT_PATH, content=wire, headers={"Content-Type": "application/json"}))
    result = app.state.execution_dispatcher.get_execution_snapshot(receipt.task_id).task.result
    assert result.output == {"blob": blob}


def test_result_rejects_oversized_canonical_representation(client, start_offer, make_result_proof):
    proof = make_result_proof(start_offer, output={"blob": "", "number": 0})
    compact = _compact_bytes(proof).replace(b'"number":0', b'"number":1e5')
    pad = b"p" * (MAX_EXECUTION_BODY_BYTES - len(compact))
    raw = compact.replace(b'"blob":""', b'"blob":"' + pad + b'"')
    assert len(raw) == MAX_EXECUTION_BODY_BYTES
    # The short exponent is valid input, but the canonical encoder expands it to 100000.0.
    response = client.post(RESULT_PATH, content=raw, headers={"Content-Type": "application/json"})

    _assert_result_denied(response, 413, proof["signature"])


def test_result_rejects_a_chunked_overflow_without_reading_past_it(app):
    chunks = [b" " * MAX_EXECUTION_BODY_BYTES, b" "]
    messages = []

    async def receive():
        assert chunks, "The endpoint consumed a chunk after reaching its body limit"
        return {"type": "http.request", "body": chunks.pop(0), "more_body": True}

    async def send(message):
        messages.append(message)

    scope = {
        "type": "http",
        "asgi": {"version": "3.0"},
        "method": "POST",
        "http_version": "1.1",
        "scheme": "http",
        "path": RESULT_PATH,
        "raw_path": RESULT_PATH.encode("ascii"),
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


def test_result_masks_unknown_foreign_and_mismatched_attempts(
    app, client, running_offer, make_result_proof,
):
    dispatcher = app.state.execution_dispatcher
    before = dispatcher.get_execution_snapshot(running_offer.task_id)
    # Even with a supplied stale epoch, a foreign Worker learns nothing about the attempt.
    proofs = [
        make_result_proof(running_offer, attempt_id=str(uuid4())),
        make_result_proof(running_offer, worker_id=WORKER_B, controller_epoch=str(uuid4())),
        make_result_proof(running_offer, task_id="unrelated-result-task"),
    ]

    responses = [client.post(RESULT_PATH, json=proof) for proof in proofs]

    for response, proof in zip(responses, proofs, strict=True):
        _assert_result_denied(response, 404, proof["nonce"], proof["signature"])
    assert responses[0].json() == responses[1].json() == responses[2].json()
    assert dispatcher.get_execution_snapshot(running_offer.task_id) == before


def test_result_rejects_stale_epoch_before_acceptance_or_receipt_lookup(
    app, client, running_offer, make_result_proof,
):
    dispatcher = app.state.execution_dispatcher
    before = dispatcher.get_execution_snapshot(running_offer.task_id)
    stale_epoch = str(uuid4())
    stale = make_result_proof(running_offer, controller_epoch=stale_epoch)
    _assert_result_denied(client.post(RESULT_PATH, json=stale), 409, stale_epoch)
    assert dispatcher.get_execution_snapshot(running_offer.task_id) == before

    accepted = client.post(RESULT_PATH, json=make_result_proof(running_offer))
    assert accepted.status_code == 200
    terminal = dispatcher.get_execution_snapshot(running_offer.task_id)
    stale_retry = make_result_proof(running_offer, controller_epoch=stale_epoch)
    _assert_result_denied(client.post(RESULT_PATH, json=stale_retry), 409, stale_epoch)
    assert dispatcher.get_execution_snapshot(running_offer.task_id) == terminal


def test_result_before_start_leaves_assignment_offered(app, client, start_offer, make_result_proof):
    dispatcher = app.state.execution_dispatcher
    before = dispatcher.get_execution_snapshot(start_offer.task_id)
    assert before.task.status is TaskStatus.SCHEDULED
    assert before.attempt.status is AttemptStatus.OFFERED

    _assert_result_denied(client.post(RESULT_PATH, json=make_result_proof(start_offer)), 409)

    assert dispatcher.get_execution_snapshot(start_offer.task_id) == before


def test_result_after_cancellation_cannot_reopen_task(app, client, running_offer, make_result_proof):
    dispatcher = app.state.execution_dispatcher
    version = dispatcher.get_execution_snapshot(running_offer.task_id).task.task_version
    dispatcher.cancel(running_offer.task_id, version)
    before = dispatcher.get_execution_snapshot(running_offer.task_id)
    assert before.task.status is TaskStatus.CANCELLED
    assert before.attempt.status is AttemptStatus.CANCELLED

    _assert_result_denied(client.post(RESULT_PATH, json=make_result_proof(running_offer)), 409)

    assert dispatcher.get_execution_snapshot(running_offer.task_id) == before


@pytest.mark.parametrize("already_expired", [False, True], ids=["exact-deadline", "already-expired"])
def test_first_result_past_deadline_expires_owned_attempt_once(
    app, client, running_offer, make_result_proof, poll_clock, already_expired,
):
    dispatcher = app.state.execution_dispatcher
    running = dispatcher.get_execution_snapshot(running_offer.task_id)
    poll_clock.wall = running_offer.expires_at
    if already_expired:
        poll_clock.wall += timedelta(seconds=1)
        assert len(dispatcher.expire_attempts()) == 1

    _assert_result_denied(client.post(RESULT_PATH, json=make_result_proof(running_offer)), 410)

    expired = dispatcher.get_execution_snapshot(running_offer.task_id)
    assert expired.task.status is TaskStatus.FAILED
    assert expired.task.task_version == running.task.task_version + 1
    assert expired.task.error_code == "execution_timeout"
    assert expired.task.result is None
    assert expired.attempt.status is AttemptStatus.EXPIRED
    assert expired.receipt is None

    _assert_result_denied(client.post(RESULT_PATH, json=make_result_proof(running_offer)), 410)
    assert dispatcher.get_execution_snapshot(running_offer.task_id) == expired


@pytest.mark.parametrize("restriction", ["revoked", "offline"])
def test_result_remains_eligible_after_post_start_trust_or_runtime_change(
    app, client, running_offer, make_result_proof, poll_clock, restriction,
):
    dispatcher = app.state.execution_dispatcher
    nodes = app.state.node_registry
    if restriction == "revoked":
        revoked = nodes.revoke_node(
            WORKER_A,
            expected_version=running_offer.selected_trust_version,
            revoked_by="test-admin",
            reason="Revoked after the execution grant",
        )
        assert revoked.trust.status is TrustStatus.REVOKED
    else:
        poll_clock.heartbeat += 60.0
        assert nodes.get(WORKER_A).runtime.status is RuntimeStatus.OFFLINE
    before = nodes.get(WORKER_A, refresh_runtime=False)

    response = client.post(RESULT_PATH, json=make_result_proof(running_offer))

    assert response.status_code == 200
    assert ResultReceipt.model_validate(response.json()).status is TaskStatus.COMPLETED
    assert dispatcher.get_execution_snapshot(running_offer.task_id).task.status is TaskStatus.COMPLETED
    assert nodes.get(WORKER_A, refresh_runtime=False) == before


def test_result_retry_retains_the_original_receipt_and_rejects_conflicts(
    app, client, running_offer, make_result_proof, poll_clock,
):
    dispatcher = app.state.execution_dispatcher
    before = dispatcher.get_execution_snapshot(running_offer.task_id)
    accepted_at = poll_clock.wall
    initial = make_result_proof(running_offer)
    first = client.post(RESULT_PATH, json=initial)
    assert first.status_code == 200
    receipt = ResultReceipt.model_validate(first.json())
    assert receipt.accepted_at == accepted_at
    assert receipt.task_version == before.task.task_version + 1
    accepted = dispatcher.get_execution_snapshot(running_offer.task_id)
    assert accepted.receipt == receipt
    assert accepted.task.result.output == RESULT_OUTPUT
    assert accepted.attempt.result_digest == receipt.result_digest

    reused_nonce = client.post(RESULT_PATH, json=initial)
    _assert_result_denied(reused_nonce, 401, initial["signature"])
    poll_clock.wall += timedelta(seconds=1)
    assert poll_clock.wall < running_offer.expires_at
    fresh_retry = client.post(RESULT_PATH, json=make_result_proof(running_offer))
    assert fresh_retry.status_code == 200
    assert fresh_retry.json() == first.json()

    poll_clock.wall = running_offer.expires_at + timedelta(seconds=1)
    late_retry = client.post(RESULT_PATH, json=make_result_proof(running_offer))
    assert late_retry.status_code == 200
    assert late_retry.json() == first.json()
    assert late_retry.headers["cache-control"] == "no-store"

    conflicting_output = "private conflicting computation output"
    conflict = make_result_proof(running_offer, output={"replacement": conflicting_output})
    _assert_result_denied(client.post(RESULT_PATH, json=conflict), 409, conflicting_output)
    assert dispatcher.get_execution_snapshot(running_offer.task_id) == accepted


def _result_race_harness(app):
    return SimpleNamespace(
        tasks=app.state.task_service,
        attempts=app.state.execution_dispatcher._attempts,
    )


@pytest.mark.parametrize("conflicting", [False, True], ids=["identical", "conflicting"])
def test_concurrent_result_requests_publish_one_terminal_transition(
    app, client, running_offer, make_result_proof, monkeypatch, conflicting,
):
    dispatcher = app.state.execution_dispatcher
    before = dispatcher.get_execution_snapshot(running_offer.task_id)
    first_proof = make_result_proof(running_offer)
    next_output = {"alternate": "private competing output"} if conflicting else RESULT_OUTPUT
    second_proof = make_result_proof(running_offer, output=next_output)
    assert first_proof["nonce"] != second_proof["nonce"]

    first, second = ordered_execution_race(
        _result_race_harness(app), monkeypatch, TaskStatus.COMPLETED,
        lambda: client.post(RESULT_PATH, json=first_proof),
        lambda: client.post(RESULT_PATH, json=second_proof),
    )

    winner = first.result(timeout=CONCURRENCY_TIMEOUT)
    contender = second.result(timeout=CONCURRENCY_TIMEOUT)
    assert winner.status_code == 200
    if conflicting:
        _assert_result_denied(contender, 409, "private competing output")
    else:
        assert contender.status_code == 200
        assert contender.json() == winner.json()
    after = dispatcher.get_execution_snapshot(running_offer.task_id)
    assert after.task.status is TaskStatus.COMPLETED
    assert after.attempt.status is AttemptStatus.COMPLETED
    assert after.task.result.output == RESULT_OUTPUT
    assert after.task.task_version == before.task.task_version + 1
    assert after.receipt == ResultReceipt.model_validate(winner.json())


@pytest.mark.parametrize("result_wins", [True, False], ids=["result-first", "cancellation-first"])
def test_result_and_cancellation_race_cannot_both_change_terminal_state(
    app, client, running_offer, make_result_proof, monkeypatch, result_wins,
):
    dispatcher = app.state.execution_dispatcher
    running = dispatcher.get_execution_snapshot(running_offer.task_id)
    proof = make_result_proof(running_offer)

    def submit():
        return client.post(RESULT_PATH, json=proof)

    def cancel():
        return dispatcher.cancel(running_offer.task_id, running.task.task_version)

    harness = _result_race_harness(app)
    if result_wins:
        result_future, cancel_future = ordered_execution_race(
            harness, monkeypatch, TaskStatus.COMPLETED, submit, cancel,
        )
        response = result_future.result(timeout=CONCURRENCY_TIMEOUT)
        assert response.status_code == 200
        with pytest.raises(TaskVersionConflict):
            cancel_future.result(timeout=CONCURRENCY_TIMEOUT)
        expected_task, expected_attempt = TaskStatus.COMPLETED, AttemptStatus.COMPLETED
        receipt = ResultReceipt.model_validate(response.json())
    else:
        cancel_future, result_future = ordered_execution_race(
            harness, monkeypatch, TaskStatus.CANCELLED, cancel, submit,
        )
        assert cancel_future.result(timeout=CONCURRENCY_TIMEOUT).status is TaskStatus.CANCELLED
        _assert_result_denied(result_future.result(timeout=CONCURRENCY_TIMEOUT), 409)
        expected_task, expected_attempt = TaskStatus.CANCELLED, AttemptStatus.CANCELLED
        receipt = None

    after = dispatcher.get_execution_snapshot(running_offer.task_id)
    assert after.task.status is expected_task
    assert after.attempt.status is expected_attempt
    assert after.task.task_version == running.task.task_version + 1
    assert after.receipt == receipt


@pytest.mark.parametrize("result_wins", [True, False], ids=["result-first", "expiration-first"])
def test_result_and_expiration_race_cannot_both_change_terminal_state(
    app, client, running_offer, make_result_proof, poll_clock, monkeypatch, result_wins,
):
    dispatcher = app.state.execution_dispatcher
    running = dispatcher.get_execution_snapshot(running_offer.task_id)
    proof = make_result_proof(running_offer)

    def submit():
        return client.post(RESULT_PATH, json=proof)

    def expire():
        poll_clock.wall = running_offer.expires_at
        return dispatcher.expire_attempts()

    harness = _result_race_harness(app)
    if result_wins:
        result_future, expire_future = ordered_execution_race(
            harness, monkeypatch, TaskStatus.COMPLETED, submit, expire,
        )
        response = result_future.result(timeout=CONCURRENCY_TIMEOUT)
        assert response.status_code == 200
        assert expire_future.result(timeout=CONCURRENCY_TIMEOUT) == []
        expected_task, expected_attempt = TaskStatus.COMPLETED, AttemptStatus.COMPLETED
        receipt = ResultReceipt.model_validate(response.json())
    else:
        expire_future, result_future = ordered_execution_race(
            harness, monkeypatch, TaskStatus.FAILED, expire, submit,
        )
        expired = expire_future.result(timeout=CONCURRENCY_TIMEOUT)
        assert [attempt.attempt_id for attempt in expired] == [running_offer.attempt_id]
        _assert_result_denied(result_future.result(timeout=CONCURRENCY_TIMEOUT), 410)
        expected_task, expected_attempt = TaskStatus.FAILED, AttemptStatus.EXPIRED
        receipt = None

    after = dispatcher.get_execution_snapshot(running_offer.task_id)
    assert after.task.status is expected_task
    assert after.attempt.status is expected_attempt
    assert after.task.task_version == running.task.task_version + 1
    assert after.receipt == receipt


def test_result_processing_preserves_unrelated_tasks_queue_and_node_state(
    app, client, running_offer, make_result_proof, monkeypatch,
):
    dispatcher = app.state.execution_dispatcher
    nodes = app.state.node_registry
    tasks = app.state.task_service
    queued = tasks.submit_task(TaskRequest(task_type=TaskType.CLASSIFICATION))
    before_queue = tasks._queue.snapshot()
    before_running = dispatcher.get_execution_snapshot(running_offer.task_id)
    before_unrelated = dispatcher.get_execution_snapshot(queued.task_id)
    before_nodes = nodes.list_nodes(refresh_runtime=False)

    def unexpected_call(*args, **kwargs):
        pytest.fail("Result reached a scheduling or unrelated mutation path")

    monkeypatch.setattr(dispatcher, "schedule_next", unexpected_call)
    monkeypatch.setattr(tasks, "claim_next_task", unexpected_call)
    monkeypatch.setattr(dispatcher._attempts, "create_attempt", unexpected_call)
    valid = make_result_proof(running_offer)
    tampered = {**valid, "output": "private tampered data"}
    submit = dispatcher.submit_result
    with monkeypatch.context() as invalid_auth:
        invalid_auth.setattr(dispatcher, "submit_result", unexpected_call)
        _assert_result_denied(client.post(RESULT_PATH, json=tampered), 401, tampered["output"])

    assert dispatcher.submit_result == submit
    assert dispatcher.get_execution_snapshot(running_offer.task_id) == before_running
    accepted = client.post(RESULT_PATH, json=make_result_proof(running_offer))
    assert accepted.status_code == 200
    after = dispatcher.get_execution_snapshot(running_offer.task_id)
    assert after.task.task_version == before_running.task.task_version + 1
    assert dispatcher.get_execution_snapshot(queued.task_id) == before_unrelated
    assert tasks._queue.snapshot() == before_queue
    assert nodes.list_nodes(refresh_runtime=False) == before_nodes
