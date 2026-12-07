"""Tests for the standalone Worker execution client (Stage 4.2.8.3.5.1).

The tests use a deterministic FakeTransport for protocol/security coverage and
an adapter over FastAPI TestClient for the end-to-end smoke test. No external
network service is contacted.
"""

import json
import logging
import re
import ssl
import socket

from copy import deepcopy
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from uuid import uuid4

import pytest

from fastapi.testclient import TestClient

from backend.main import create_app
from backend.models.execution import (
    ExecutionRequest,
    ExecutionResponse,
    ResultReceipt
)
from backend.models.identity import NodeIdentity, NodeType
from backend.models.runtime_state import ResourceSnapshot
from backend.models.task import TaskRequest, TaskStatus, TaskType
from backend.models.trust_state import DataClassification
from backend.security.execution_body import (
    MAX_EXECUTION_BODY_BYTES,
    execution_body_digest
)
from backend.security.identity import create_signature, generate_node_secret

from worker import transport as transport_module
from worker.errors import (
    HTTPStatusError,
    IdentityMismatch,
    ReceiptValidationError,
    ResultOutcomeUnknown,
    StartNotSent,
    StartOutcomeUnknown,
    WorkerAttemptExpired,
    WorkerAttemptNotFound,
    WorkerAuthenticationError,
    WorkerAuthorizationDenied,
    WorkerConflictError,
    WorkerConnectError,
    WorkerConnectTimeout,
    WorkerError,
    WorkerProtocolError,
    WorkerRateLimited,
    WorkerReadTimeout,
    WorkerRequestRejected,
    WorkerRequestSendError,
    WorkerServiceUnavailable,
    WorkerTransportError
)
from worker.config import WorkerConfig
from worker.execution_client import (
    CHALLENGE_PATH,
    MAX_CHALLENGE_RESPONSE_BYTES,
    MAX_POLL_RESPONSE_BYTES,
    MAX_RECEIPT_RESPONSE_BYTES,
    MAX_RESULT_RETRY_ATTEMPTS,
    MAX_START_RESPONSE_BYTES,
    POLL_PATH,
    RESULT_PATH,
    START_PATH,
    PollOffer,
    WorkerChallenge,
    WorkerExecutionClient
)
from worker.transport import (
    DEFAULT_MAX_RESPONSE_BYTES,
    HttpTransport,
    HttpResponse
)


WORKER_ID = "execution-client-01"
OTHER_WORKER_ID = "execution-client-02"
SECRET = "ab" * 32
OTHER_SECRET = "cd" * 32

PAYLOAD_MARKER = "private-client-payload-marker"
OUTPUT_MARKER = "private-client-output-marker"
NESTED_SIGNATURE_VALUE = "private-nested-signature-value"

CHALLENGE_PURPOSES = ("worker_poll", "worker_start", "worker_result")


# ======================================
# Recording Fake Transport
# ======================================


@dataclass(frozen=True)
class RecordedRequest:
    path: str
    body: bytes
    data: dict | None
    max_response_bytes: int | None

    @property
    def signature(self) -> str:
        assert self.data is not None
        return self.data["signature"]


class FakeTransport:
    """Deterministic Controller double that records every request."""

    def __init__(self):

        self.requests: list[RecordedRequest] = []
        self.handlers: dict[str, object] = {}
        self.failures: dict[str, list[BaseException | None]] = {}
        self.challenge_handler = None
        self._nonce_counter = 0

    def on(self, path: str, handler) -> None:
        self.handlers[path] = handler

    def fail(self, path: str, *errors: BaseException | None) -> None:
        self.failures.setdefault(path, []).extend(errors)

    def set_challenge_handler(self, handler) -> None:
        self.challenge_handler = handler

    def request(
        self,
        path,
        payload,
        *,
        max_response_bytes=None
    ) -> HttpResponse:

        if isinstance(payload, (bytes, bytearray)):
            body = bytes(payload)
        else:
            body = json.dumps(payload).encode("utf-8")

        try:
            data = json.loads(body)
        except ValueError:
            data = None

        self.requests.append(RecordedRequest(
            path=path,
            body=body,
            data=data,
            max_response_bytes=max_response_bytes
        ))

        failures = self.failures.get(path)

        if failures:
            scheduled = failures.pop(0)
            if isinstance(scheduled, BaseException):
                raise scheduled
            if scheduled is not None:
                return scheduled

        if path == CHALLENGE_PATH and self.challenge_handler is not None:
            return self._resolve(self.challenge_handler, data)

        if path == CHALLENGE_PATH:
            return self.default_challenge(data)

        handler = self.handlers.get(path)

        if handler is None:
            raise AssertionError(f"No fake Controller handler for {path}")

        return self._resolve(handler, data)

    @staticmethod
    def _resolve(handler, data):

        result = handler(data) if callable(handler) else handler

        if isinstance(result, BaseException):
            raise result

        return result

    def default_challenge(self, data) -> HttpResponse:

        self._nonce_counter += 1

        return challenge_response(
            node_id=data["node_id"],
            purpose=data["purpose"],
            nonce=f"{self._nonce_counter:064x}"
        )

    def requests_for(self, path: str) -> list[RecordedRequest]:
        return [request for request in self.requests if request.path == path]

    def count(self, path: str) -> int:
        return len(self.requests_for(path))

    @property
    def paths(self) -> list[str]:
        return [request.path for request in self.requests]


# ======================================
# Response Builders
# ======================================


def json_bytes(payload) -> bytes:
    return json.dumps(payload, ensure_ascii=True).encode("utf-8")


def challenge_response(
    *, node_id=WORKER_ID, purpose="worker_poll", nonce="a" * 64
) -> HttpResponse:

    return HttpResponse(200, json_bytes({
        "node_id": node_id,
        "nonce": nonce,
        "purpose": purpose
    }))


def make_offer(**changes) -> PollOffer:

    fields = {
        "task_id": "client-task-" + uuid4().hex,
        "attempt_id": uuid4(),
        "controller_epoch": uuid4(),
        "expires_at": datetime.now(timezone.utc) + timedelta(minutes=5)
    }

    fields.update(changes)

    return PollOffer(**fields)


def poll_response(offer: PollOffer, **changes) -> HttpResponse:

    data = {
        "task_id": offer.task_id,
        "attempt_id": str(offer.attempt_id),
        "controller_epoch": str(offer.controller_epoch),
        "expires_at": offer.expires_at.isoformat()
    }

    data.update(changes)

    return HttpResponse(200, json_bytes(data))


def task_request(task_id: str, *, payload=None) -> TaskRequest:

    return TaskRequest(
        task_id=task_id,
        task_type=TaskType.CLASSIFICATION,
        required_capabilities=["classification"],
        payload=payload if payload is not None else {"text": "hello"}
    )


def default_wire_offer(offer: PollOffer, **changes) -> dict:

    data = {
        "task_id": offer.task_id,
        "attempt_id": str(offer.attempt_id),
        "worker_id": WORKER_ID,
        "controller_epoch": str(offer.controller_epoch),
        "selected_trust_version": 1,
        "expires_at": offer.expires_at.isoformat()
    }

    data.update(changes)

    return data


def grant_response(
    offer: PollOffer,
    *,
    wire_offer=None,
    request=None
) -> HttpResponse:

    if request is None:
        request = task_request(offer.task_id)

    return HttpResponse(200, json_bytes({
        "offer": wire_offer or default_wire_offer(offer),
        "request": request.model_dump(mode="json")
    }))


def make_result(
    offer: PollOffer,
    *,
    success=True,
    output=None,
    latency_ms=None,
    error_code=None,
    error_message=None
) -> ExecutionResponse:

    return ExecutionResponse(
        task_id=offer.task_id,
        attempt_id=offer.attempt_id,
        controller_epoch=offer.controller_epoch,
        success=success,
        output=output,
        latency_ms=latency_ms,
        error_code=error_code,
        error_message=error_message
    )


def receipt_data(
    result: ExecutionResponse,
    *,
    worker_id=WORKER_ID,
    status=None,
    digest=None,
    accepted_at=None,
    task_version=2,
    **changes
) -> dict:

    if status is None:
        status = "completed" if result.success else "failed"

    if accepted_at is None:
        accepted_at = datetime.now(timezone.utc).isoformat()
    elif isinstance(accepted_at, datetime):
        accepted_at = accepted_at.isoformat()

    data = {
        "task_id": result.task_id,
        "attempt_id": str(result.attempt_id),
        "worker_id": worker_id,
        "controller_epoch": str(result.controller_epoch),
        "status": status,
        "task_version": task_version,
        "result_digest": digest or result.result_digest(),
        "accepted_at": accepted_at
    }

    data.update(changes)

    return data


def receipt_response(result: ExecutionResponse, **changes) -> HttpResponse:
    return HttpResponse(200, json_bytes(receipt_data(result, **changes)))


def make_client(transport, **kwargs) -> WorkerExecutionClient:
    return WorkerExecutionClient(WORKER_ID, SECRET, transport, **kwargs)


def verify_signature(
    request: RecordedRequest,
    purpose: str,
    *,
    worker_id: str = WORKER_ID,
    secret: str = SECRET
) -> dict:

    assert request.data is not None

    body = dict(request.data)

    signature = body.pop("signature")

    assert body["node_id"] == worker_id

    expected = create_signature(
        worker_id,
        body["nonce"],
        secret,
        purpose=purpose,
        payload_digest=execution_body_digest(body)
    )

    assert signature == expected

    return body


def semantic_body(request: RecordedRequest) -> dict:
    """Return a signed-operation body without the per-attempt proof fields."""

    assert request.data is not None

    body = dict(request.data)

    body.pop("signature", None)
    body.pop("nonce", None)

    return body


def fixture_offer(transport: FakeTransport) -> PollOffer:

    offer = make_offer()
    transport.on(POLL_PATH, poll_response(offer))

    return offer


# ======================================
# A. Challenge
# ======================================


def test_challenge_returns_only_a_validated_nonce_for_the_requested_purpose():

    transport = FakeTransport()
    client = make_client(transport)

    challenge = client.request_challenge("worker_poll")

    assert isinstance(challenge, WorkerChallenge)
    assert challenge.node_id == WORKER_ID
    assert challenge.purpose == "worker_poll"
    assert re.fullmatch(r"[0-9a-f]{64}", challenge.nonce)

    [request] = transport.requests

    assert request.path == CHALLENGE_PATH
    assert request.data == {
        "node_id": WORKER_ID,
        "purpose": "worker_poll"
    }
    assert request.max_response_bytes == MAX_CHALLENGE_RESPONSE_BYTES
    # A challenge response is not an execution grant and carries no authorization.
    assert not hasattr(challenge, "payload")
    assert PAYLOAD_MARKER not in request.body.decode("utf-8")


@pytest.mark.parametrize("purpose", CHALLENGE_PURPOSES)
def test_challenge_is_issued_for_each_execution_purpose(purpose):

    transport = FakeTransport()
    client = make_client(transport)

    challenge = client.request_challenge(purpose)

    assert challenge.purpose == purpose
    assert transport.requests[0].data["purpose"] == purpose


def test_challenge_rejects_a_response_for_another_worker():

    transport = FakeTransport()
    transport.set_challenge_handler(
        lambda data: challenge_response(
            node_id=OTHER_WORKER_ID,
            purpose=data["purpose"],
            nonce="b" * 64
        )
    )
    client = make_client(transport)

    with pytest.raises(WorkerProtocolError):
        client.request_challenge("worker_poll")


def test_challenge_rejects_a_response_for_another_purpose():

    transport = FakeTransport()
    transport.set_challenge_handler(
        lambda data: challenge_response(
            node_id=WORKER_ID,
            purpose="worker_result",
            nonce="b" * 64
        )
    )
    client = make_client(transport)

    with pytest.raises(WorkerProtocolError):
        client.request_challenge("worker_poll")


@pytest.mark.parametrize(
    "nonce",
    [
        pytest.param("A" * 64, id="uppercase"),
        pytest.param("a" * 63, id="short"),
        pytest.param("a" * 65, id="long"),
        pytest.param("g" * 64, id="invalid-hex"),
        pytest.param("", id="empty"),
    ],
)
def test_challenge_rejects_invalid_nonce_formats(nonce):

    transport = FakeTransport()
    transport.set_challenge_handler(
        lambda data: challenge_response(
            node_id=data["node_id"],
            purpose=data["purpose"],
            nonce=nonce
        )
    )
    client = make_client(transport)

    with pytest.raises(WorkerProtocolError):
        client.request_challenge("worker_poll")


def test_challenge_maps_authentication_failure_without_echoing_credentials():

    transport = FakeTransport()
    transport.fail(
        CHALLENGE_PATH,
        HttpResponse(401, json_bytes({"detail": "Authentication failed"}))
    )
    client = make_client(transport)

    with pytest.raises(WorkerAuthenticationError) as error:
        client.request_challenge("worker_poll")

    assert error.value.status == 401
    assert SECRET not in str(error.value)
    assert SECRET not in repr(error.value)


def test_challenge_maps_rate_limiting():

    transport = FakeTransport()
    transport.fail(CHALLENGE_PATH, HttpResponse(429, b"{}"))
    client = make_client(transport)

    with pytest.raises(WorkerRateLimited) as error:
        client.request_challenge("worker_poll")

    assert error.value.status == 429


def test_challenge_maps_service_unavailability():

    transport = FakeTransport()
    transport.fail(CHALLENGE_PATH, HttpResponse(503, b"{}"))
    client = make_client(transport)

    with pytest.raises(WorkerServiceUnavailable) as error:
        client.request_challenge("worker_poll")

    assert error.value.status == 503


@pytest.mark.parametrize(
    "failure",
    [
        pytest.param(WorkerConnectTimeout("connect timed out"), id="connect-timeout"),
        pytest.param(WorkerReadTimeout("read timed out"), id="read-timeout"),
        pytest.param(WorkerConnectError("connection refused"), id="connect-error"),
    ],
)
def test_challenge_preserves_typed_transport_failures(failure):

    transport = FakeTransport()
    transport.fail(CHALLENGE_PATH, failure)
    client = make_client(transport)

    with pytest.raises(WorkerTransportError) as error:
        client.request_challenge("worker_poll")

    assert type(error.value) is type(failure)
    assert SECRET not in str(error.value)


def test_challenge_rejects_malformed_json():

    transport = FakeTransport()
    transport.fail(CHALLENGE_PATH, HttpResponse(200, b"{not-json"))
    client = make_client(transport)

    with pytest.raises(WorkerProtocolError):
        client.request_challenge("worker_poll")


def test_challenge_rejects_missing_and_unexpected_fields():

    transport = FakeTransport()
    transport.fail(
        CHALLENGE_PATH,
        HttpResponse(200, json_bytes({
            "node_id": WORKER_ID,
            "purpose": "worker_poll"
        }))
    )
    client = make_client(transport)

    with pytest.raises(WorkerProtocolError):
        client.request_challenge("worker_poll")

    transport = FakeTransport()
    transport.fail(
        CHALLENGE_PATH,
        HttpResponse(200, json_bytes({
            "node_id": WORKER_ID,
            "purpose": "worker_poll",
            "nonce": "c" * 64,
            "extra": "unexpected"
        }))
    )

    with pytest.raises(WorkerProtocolError):
        make_client(transport).request_challenge("worker_poll")


def test_challenge_rejects_unsupported_purpose_before_any_request():

    transport = FakeTransport()
    client = make_client(transport)

    with pytest.raises(ValueError):
        client.request_challenge("register")

    assert transport.requests == []


# ======================================
# B. Poll
# ======================================


def test_poll_returns_the_validated_offer_with_a_correct_hmac():

    transport = FakeTransport()
    offer = fixture_offer(transport)
    client = make_client(transport)

    polled = client.poll()

    assert polled == offer
    assert isinstance(polled, PollOffer)
    assert transport.paths == [CHALLENGE_PATH, POLL_PATH]

    [challenge_request, poll_request] = transport.requests

    assert challenge_request.data == {
        "node_id": WORKER_ID,
        "purpose": "worker_poll"
    }

    body = verify_signature(poll_request, "worker_poll")

    assert set(body) == {"node_id", "nonce"}
    assert body["nonce"] == "0" * 63 + "1"
    assert poll_request.max_response_bytes == MAX_POLL_RESPONSE_BYTES
    assert PAYLOAD_MARKER not in poll_request.body.decode("utf-8")
    assert not hasattr(polled, "payload")
    assert not hasattr(polled, "request")


def test_poll_does_not_trigger_start():

    transport = FakeTransport()
    fixture_offer(transport)
    client = make_client(transport)

    assert client.poll() is not None
    assert client.poll() is not None

    assert transport.count(START_PATH) == 0
    assert transport.paths == [
        CHALLENGE_PATH, POLL_PATH, CHALLENGE_PATH, POLL_PATH
    ]


def test_poll_204_returns_none_without_parsing_a_body():

    transport = FakeTransport()
    transport.on(POLL_PATH, HttpResponse(204, b'{"ignored":'))
    client = make_client(transport)

    assert client.poll() is None
    assert transport.count(POLL_PATH) == 1


def test_poll_rejects_a_malformed_attempt_uuid():

    transport = FakeTransport()
    transport.on(
        POLL_PATH,
        poll_response(make_offer(), attempt_id="not-a-uuid")
    )
    client = make_client(transport)

    with pytest.raises(WorkerProtocolError):
        client.poll()


@pytest.mark.parametrize(
    "expires_at",
    [
        pytest.param("not-a-timestamp", id="garbage"),
        pytest.param("2030-01-01T00:00:00", id="naive-timestamp"),
        pytest.param(1234567890, id="numeric-timestamp"),
    ],
)
def test_poll_rejects_invalid_expiry_timestamps(expires_at):

    transport = FakeTransport()
    transport.on(
        POLL_PATH,
        poll_response(make_offer(), expires_at=expires_at)
    )
    client = make_client(transport)

    with pytest.raises(WorkerProtocolError):
        client.poll()


def test_poll_rejects_a_missing_controller_epoch():

    transport = FakeTransport()
    offer = make_offer()
    transport.on(POLL_PATH, HttpResponse(200, json_bytes({
        "task_id": offer.task_id,
        "attempt_id": str(offer.attempt_id),
        "expires_at": offer.expires_at.isoformat()
    })))
    client = make_client(transport)

    with pytest.raises(WorkerProtocolError):
        client.poll()


def test_poll_rejects_unexpected_fields_and_malformed_json():

    transport = FakeTransport()
    transport.on(
        POLL_PATH,
        poll_response(make_offer(), payload="unexpected")
    )
    client = make_client(transport)

    with pytest.raises(WorkerProtocolError):
        client.poll()

    transport = FakeTransport()
    transport.on(POLL_PATH, HttpResponse(200, b"[]"))
    client = make_client(transport)

    with pytest.raises(WorkerProtocolError):
        client.poll()

    transport = FakeTransport()
    transport.on(POLL_PATH, HttpResponse(200, b'{"task_id":"a","task_id":"b"}'))
    client = make_client(transport)

    with pytest.raises(WorkerProtocolError):
        client.poll()


def test_each_poll_uses_a_fresh_challenge_and_nonce():

    transport = FakeTransport()
    fixture_offer(transport)
    client_a = make_client(transport)

    assert client_a.poll() is not None
    assert client_a.poll() is not None

    poll_requests = transport.requests_for(POLL_PATH)
    nonces = [request.data["nonce"] for request in poll_requests]

    assert len(set(nonces)) == 2
    assert len(transport.requests_for(CHALLENGE_PATH)) == 2

    for request in poll_requests:
        verify_signature(request, "worker_poll")


def test_poll_rejects_a_response_larger_than_its_limit():

    transport = FakeTransport()
    transport.on(
        POLL_PATH,
        HttpResponse(200, b"x" * (MAX_POLL_RESPONSE_BYTES + 1))
    )
    client = make_client(transport)

    with pytest.raises(WorkerProtocolError):
        client.poll()


@pytest.mark.parametrize(
    ("status", "error_type"),
    [
        (401, WorkerAuthenticationError),
        (403, WorkerAuthorizationDenied),
        (409, WorkerConflictError),
        (429, WorkerRateLimited),
        (503, WorkerServiceUnavailable),
        (302, WorkerProtocolError),
        (201, WorkerProtocolError),
    ],
)
def test_poll_classifies_http_failures(status, error_type):

    transport = FakeTransport()
    transport.on(POLL_PATH, HttpResponse(status, b"{}"))
    client = make_client(transport)

    with pytest.raises(error_type) as error:
        client.poll()

    assert SECRET not in str(error.value)
    assert PAYLOAD_MARKER not in str(error.value)


# ======================================
# C. Start
# ======================================


def polled_offer(client, transport) -> PollOffer:

    offer = make_offer()
    transport.on(POLL_PATH, poll_response(offer))
    polled = client.poll()
    assert polled == offer

    return polled


def test_start_returns_a_fully_validated_grant_with_payload():

    transport = FakeTransport()
    client = make_client(transport)
    offer = polled_offer(client, transport)
    request = task_request(offer.task_id, payload={
        "items": ["alpha", "beta"],
        "marker": PAYLOAD_MARKER
    })
    transport.on(START_PATH, grant_response(offer, request=request))

    grant = client.start(offer)

    assert isinstance(grant, ExecutionRequest)
    assert grant.offer.task_id == offer.task_id
    assert grant.offer.attempt_id == offer.attempt_id
    assert grant.offer.controller_epoch == offer.controller_epoch
    assert grant.offer.worker_id == WORKER_ID
    assert grant.request.payload == {
        "items": ["alpha", "beta"],
        "marker": PAYLOAD_MARKER
    }
    assert transport.paths == [
        CHALLENGE_PATH, POLL_PATH, CHALLENGE_PATH, START_PATH
    ]

    [challenge_request] = transport.requests_for(CHALLENGE_PATH)[-1:]
    [start_request] = transport.requests_for(START_PATH)

    assert challenge_request.data["purpose"] == "worker_start"

    body = verify_signature(start_request, "worker_start")

    assert body["task_id"] == offer.task_id
    assert body["attempt_id"] == str(offer.attempt_id)
    assert body["controller_epoch"] == str(offer.controller_epoch)
    assert body["nonce"] == "0" * 63 + "2"
    assert start_request.max_response_bytes == MAX_START_RESPONSE_BYTES
    assert PAYLOAD_MARKER not in start_request.body.decode("utf-8")


@pytest.mark.parametrize(
    "failure",
    [
        pytest.param("task", id="task-id-mismatch"),
        pytest.param("attempt", id="attempt-id-mismatch"),
        pytest.param("worker", id="worker-id-mismatch"),
        pytest.param("epoch", id="controller-epoch-mismatch"),
        pytest.param("expires", id="expiry-mismatch"),
    ],
)
def test_start_treats_unverified_grant_bindings_as_unknown_outcome(failure):

    transport = FakeTransport()
    client = make_client(transport)
    offer = polled_offer(client, transport)
    wire_offer = default_wire_offer(offer)
    request = task_request(offer.task_id)

    if failure == "task":
        other_task = "client-task-" + uuid4().hex
        wire_offer["task_id"] = other_task
        request = task_request(other_task)
    elif failure == "attempt":
        wire_offer["attempt_id"] = str(uuid4())
    elif failure == "worker":
        wire_offer["worker_id"] = OTHER_WORKER_ID
    elif failure == "epoch":
        wire_offer["controller_epoch"] = str(uuid4())
    else:
        wire_offer["expires_at"] = (
            offer.expires_at + timedelta(seconds=30)
        ).isoformat()

    transport.on(
        START_PATH,
        grant_response(offer, wire_offer=wire_offer, request=request)
    )

    with pytest.raises(StartOutcomeUnknown) as error:
        client.start(offer)

    assert isinstance(error.value, WorkerTransportError)
    assert SECRET not in str(error.value)
    assert PAYLOAD_MARKER not in str(error.value)
    # Start was sent exactly once; it is never automatically retried.
    assert transport.count(START_PATH) == 1


@pytest.mark.parametrize(
    ("status", "error_type"),
    [
        (401, WorkerAuthenticationError),
        (403, WorkerAuthorizationDenied),
        (404, WorkerAttemptNotFound),
        (409, WorkerConflictError),
        (410, WorkerAttemptExpired),
        (413, WorkerRequestRejected),
        (422, WorkerRequestRejected),
        (429, WorkerRateLimited),
    ],
)
def test_start_classifies_definitive_http_failures(status, error_type):

    transport = FakeTransport()
    client = make_client(transport)
    offer = polled_offer(client, transport)
    transport.on(START_PATH, HttpResponse(status, b"{}"))

    with pytest.raises(error_type) as error:
        client.start(offer)

    assert error.value.status == status
    assert transport.count(START_PATH) == 1
    assert SECRET not in str(error.value)


@pytest.mark.parametrize("status", [500, 502, 503, 504])
def test_start_server_error_after_send_is_outcome_unknown_and_not_retried(status):
    transport = FakeTransport()
    client = make_client(transport)
    offer = polled_offer(client, transport)
    transport.on(START_PATH, HttpResponse(status, json_bytes({"detail": PAYLOAD_MARKER})))

    with pytest.raises(StartOutcomeUnknown) as error:
        client.start(offer)

    assert PAYLOAD_MARKER not in str(error.value)
    assert transport.paths == [CHALLENGE_PATH, POLL_PATH, CHALLENGE_PATH, START_PATH]


@pytest.mark.parametrize("status", [500, 503])
def test_start_challenge_server_error_is_a_pre_send_failure(status):
    transport = FakeTransport()
    client = make_client(transport)
    offer = polled_offer(client, transport)
    transport.fail(CHALLENGE_PATH, HttpResponse(status, b"{}"))

    with pytest.raises(WorkerServiceUnavailable) as error:
        client.start(offer)

    assert error.value.status == status
    assert transport.paths == [CHALLENGE_PATH, POLL_PATH, CHALLENGE_PATH]


def test_start_checks_local_send_guard_after_fetching_challenge():
    transport = FakeTransport()
    client = make_client(transport)
    offer = polled_offer(client, transport)
    guarded_paths = []

    def before_send():
        guarded_paths.extend(transport.paths)
        return False

    with pytest.raises(StartNotSent):
        client.start(offer, before_send=before_send)

    assert guarded_paths == [CHALLENGE_PATH, POLL_PATH, CHALLENGE_PATH]
    assert transport.paths == guarded_paths


@pytest.mark.parametrize(
    "failure",
    [
        pytest.param(WorkerReadTimeout("response lost"), id="read-timeout"),
        pytest.param(WorkerRequestSendError("send failed"), id="send-error"),
    ],
)
def test_start_after_send_failure_is_outcome_unknown_and_not_retried(failure):

    transport = FakeTransport()
    client = make_client(transport)
    offer = polled_offer(client, transport)
    transport.fail(START_PATH, failure)

    with pytest.raises(StartOutcomeUnknown):
        client.start(offer)

    assert transport.count(START_PATH) == 1
    assert transport.paths == [
        CHALLENGE_PATH, POLL_PATH, CHALLENGE_PATH, START_PATH
    ]


@pytest.mark.parametrize(
    "failure",
    [
        pytest.param(WorkerConnectTimeout("connect timeout"), id="connect-timeout"),
        pytest.param(WorkerConnectError("refused"), id="connect-error"),
    ],
)
def test_start_before_send_keeps_the_safe_connect_error(failure):

    transport = FakeTransport()
    client = make_client(transport)
    offer = polled_offer(client, transport)
    transport.fail(START_PATH, failure)

    with pytest.raises(WorkerConnectError):
        client.start(offer)

    assert transport.count(START_PATH) == 1


def test_start_rejects_a_malformed_grant_as_unknown_outcome():

    transport = FakeTransport()
    client = make_client(transport)
    offer = polled_offer(client, transport)
    transport.on(START_PATH, HttpResponse(200, b"{not-json"))

    with pytest.raises(StartOutcomeUnknown):
        client.start(offer)

    transport = FakeTransport()
    client = make_client(transport)
    offer = polled_offer(client, transport)
    transport.on(
        START_PATH,
        HttpResponse(200, json_bytes({
            "offer": default_wire_offer(offer),
            "request": task_request(offer.task_id).model_dump(mode="json"),
            "extra": "unexpected"
        }))
    )

    with pytest.raises(StartOutcomeUnknown):
        client.start(offer)


def test_start_rejects_an_oversized_grant_as_unknown_outcome():

    transport = FakeTransport()
    client = make_client(transport)
    offer = polled_offer(client, transport)
    transport.on(
        START_PATH,
        HttpResponse(200, b"x" * (MAX_START_RESPONSE_BYTES + 1))
    )

    with pytest.raises(StartOutcomeUnknown):
        client.start(offer)


@pytest.mark.parametrize(
    "wire_payload",
    [
        pytest.param(b'{"value":1e999}', id="nonfinite-exponent"),
        pytest.param(b"[" * 33 + b"0" + b"]" * 33, id="excessive-depth"),
    ],
)
def test_start_rejects_payload_outside_the_execution_wire_contract(wire_payload):
    transport = FakeTransport()
    client = make_client(transport)
    offer = polled_offer(client, transport)
    grant = grant_response(offer)
    marker = json_bytes(task_request(offer.task_id).payload)
    assert marker in grant.body
    transport.on(START_PATH, HttpResponse(200, grant.body.replace(marker, wire_payload, 1)))

    with pytest.raises(StartOutcomeUnknown):
        client.start(offer)

    assert transport.count(START_PATH) == 1


def test_start_does_not_follow_an_unexpected_redirect():

    transport = FakeTransport()
    client = make_client(transport)
    offer = polled_offer(client, transport)
    transport.on(START_PATH, HttpResponse(302, b""))

    with pytest.raises(StartOutcomeUnknown):
        client.start(offer)

    assert transport.count(START_PATH) == 1


def test_start_requires_a_poll_offer_and_makes_no_request():

    transport = FakeTransport()
    client = make_client(transport)

    with pytest.raises(TypeError):
        client.start({"task_id": "t", "attempt_id": str(uuid4())})

    assert transport.requests == []


# === APPENDIX: result / receipt / transport-security / integration ===


# ======================================
# D. Result Submission
# ======================================


def test_prepare_result_detaches_result_without_contacting_the_controller():
    transport = FakeTransport()
    client = make_client(transport)
    offer = polled_offer(client, transport)
    output = {"tokens": ["first"]}
    result = make_result(offer, output=output)
    requests = transport.paths.copy()

    prepared = client.prepare_result(result)
    result.output["tokens"].append("second")

    assert prepared.output == {"tokens": ["first"]}
    assert prepared is not result
    assert transport.paths == requests


def test_result_success_returns_a_validated_receipt():

    transport = FakeTransport()
    client = make_client(transport)
    offer = make_offer()
    result = make_result(
        offer,
        output={"calibration": OUTPUT_MARKER, "score": 0.5},
        latency_ms=12.5
    )
    transport.on(RESULT_PATH, receipt_response(result))

    receipt = client.submit_result(result)

    assert isinstance(receipt, ResultReceipt)
    assert receipt.task_id == offer.task_id
    assert receipt.attempt_id == offer.attempt_id
    assert receipt.controller_epoch == offer.controller_epoch
    assert receipt.worker_id == WORKER_ID
    assert receipt.status is TaskStatus.COMPLETED
    assert receipt.result_digest == result.result_digest()
    assert receipt.accepted_at.utcoffset() is not None

    [challenge_request] = transport.requests_for(CHALLENGE_PATH)
    [result_request] = transport.requests_for(RESULT_PATH)

    assert challenge_request.data["purpose"] == "worker_result"
    assert result_request.max_response_bytes == MAX_RECEIPT_RESPONSE_BYTES

    body = verify_signature(result_request, "worker_result")

    assert body["task_id"] == offer.task_id
    assert body["attempt_id"] == str(offer.attempt_id)
    assert body["controller_epoch"] == str(offer.controller_epoch)
    assert body["success"] is True
    assert body["output"] == {"calibration": OUTPUT_MARKER, "score": 0.5}
    assert body["latency_ms"] == 12.5
    assert "error_code" not in body or body["error_code"] is None
    assert OUTPUT_MARKER not in json.dumps(receipt.model_dump(mode="json"))


def test_result_computation_failure_maps_to_a_failed_receipt():

    transport = FakeTransport()
    client = make_client(transport)
    offer = make_offer()
    result = make_result(
        offer,
        success=False,
        error_code="inference_failed",
        error_message="Worker diagnostic message"
    )
    transport.on(RESULT_PATH, receipt_response(result))

    receipt = client.submit_result(result)

    assert receipt.status is TaskStatus.FAILED
    [result_request] = transport.requests_for(RESULT_PATH)
    body = verify_signature(result_request, "worker_result")

    assert body["success"] is False
    assert body["output"] is None
    assert body["error_code"] == "inference_failed"
    assert body["error_message"] == "Worker diagnostic message"


def test_each_result_submission_uses_a_fresh_challenge_and_nonce():

    transport = FakeTransport()
    client = make_client(transport)
    offer = make_offer()
    result = make_result(offer, output={"value": 1})
    transport.on(RESULT_PATH, receipt_response(result))

    first = client.submit_result(result)
    second = client.submit_result(result)

    assert first == second
    assert transport.count(CHALLENGE_PATH) == 2
    assert transport.count(RESULT_PATH) == 2

    nonces = [
        request.data["nonce"]
        for request in transport.requests_for(RESULT_PATH)
    ]

    assert len(set(nonces)) == 2

    for request in transport.requests_for(RESULT_PATH):
        verify_signature(request, "worker_result")


def test_result_signature_covers_a_nested_field_named_signature():

    transport = FakeTransport()
    client = make_client(transport)
    offer = make_offer()
    result = make_result(offer, output={
        "prediction": "positive",
        "nested": {"signature": NESTED_SIGNATURE_VALUE}
    })
    transport.on(RESULT_PATH, receipt_response(result))

    client.submit_result(result)

    [result_request] = transport.requests_for(RESULT_PATH)

    body = verify_signature(result_request, "worker_result")

    assert body["output"]["nested"]["signature"] == NESTED_SIGNATURE_VALUE

    signed_without_nested = deepcopy(body)
    del signed_without_nested["output"]["nested"]["signature"]

    alternative = create_signature(
        WORKER_ID,
        body["nonce"],
        SECRET,
        purpose="worker_result",
        payload_digest=execution_body_digest(signed_without_nested)
    )

    assert alternative != result_request.data["signature"]


def test_result_oversized_output_is_rejected_before_any_http_request():

    transport = FakeTransport()
    client = make_client(transport)
    offer = make_offer()
    result = make_result(
        offer,
        output={"blob": "x" * MAX_EXECUTION_BODY_BYTES}
    )

    with pytest.raises(WorkerProtocolError) as error:
        client.submit_result(result)

    assert "1 MiB" in str(error.value)
    assert transport.requests == []


@pytest.mark.filterwarnings("ignore::UserWarning")
@pytest.mark.parametrize(
    "tampering",
    [
        pytest.param("nan", id="non-finite-number"),
        pytest.param("infinity", id="infinite-number"),
        pytest.param("depth", id="excessive-nesting"),
        pytest.param("surrogate", id="invalid-unicode"),
        pytest.param("error-message", id="oversized-error-message"),
        pytest.param("python-object", id="unsupported-python-value"),
    ],
)
def test_result_rejects_data_outside_the_execution_wire_protocol(tampering):

    transport = FakeTransport()
    client = make_client(transport)
    offer = make_offer()

    if tampering == "nan":
        result = ExecutionResponse.model_construct(
            task_id=offer.task_id,
            attempt_id=offer.attempt_id,
            controller_epoch=offer.controller_epoch,
            success=True,
            output=float("nan")
        )
    elif tampering == "infinity":
        result = ExecutionResponse.model_construct(
            task_id=offer.task_id,
            attempt_id=offer.attempt_id,
            controller_epoch=offer.controller_epoch,
            success=True,
            output={"value": float("inf")}
        )
    elif tampering == "depth":
        nested = "leaf"

        for _ in range(40):
            nested = [nested]

        result = ExecutionResponse.model_construct(
            task_id=offer.task_id,
            attempt_id=offer.attempt_id,
            controller_epoch=offer.controller_epoch,
            success=True,
            output=nested
        )
    elif tampering == "surrogate":
        result = ExecutionResponse.model_construct(
            task_id=offer.task_id,
            attempt_id=offer.attempt_id,
            controller_epoch=offer.controller_epoch,
            success=True,
            output={"text": "\ud800"}
        )
    elif tampering == "error-message":
        result = make_result(
            offer,
            success=False,
            error_code="failed",
            error_message="y" * 1025
        )
    else:
        result = ExecutionResponse.model_construct(
            task_id=offer.task_id,
            attempt_id=offer.attempt_id,
            controller_epoch=offer.controller_epoch,
            success=True,
            output=object()
        )

    with pytest.raises(WorkerProtocolError):
        client.submit_result(result)

    assert transport.requests == []


def test_result_retry_uses_fresh_challenges_and_identical_frozen_content():

    transport = FakeTransport()
    sleeps = []
    client = make_client(transport, sleep=sleeps.append)
    offer = make_offer()
    result = make_result(offer, output={"value": 7})
    attempts = {"count": 0}

    def handler(_data):

        attempts["count"] += 1

        if attempts["count"] <= 2:
            raise WorkerReadTimeout("Controller response lost")

        return receipt_response(result)

    transport.on(RESULT_PATH, handler)

    receipt = client.submit_result_with_retry(result, max_attempts=3)

    assert receipt.status is TaskStatus.COMPLETED
    assert attempts["count"] == 3
    assert sleeps == [0.5, 1.0]
    assert transport.count(CHALLENGE_PATH) == 3
    assert transport.count(RESULT_PATH) == 3

    bodies = [
        semantic_body(request)
        for request in transport.requests_for(RESULT_PATH)
    ]

    assert bodies[0] == bodies[1] == bodies[2]

    nonces = [
        request.data["nonce"]
        for request in transport.requests_for(RESULT_PATH)
    ]

    assert len(set(nonces)) == 3


def test_result_retry_exhaustion_is_bounded():

    transport = FakeTransport()
    sleeps = []
    client = make_client(transport, sleep=sleeps.append)
    offer = make_offer()
    result = make_result(offer, output={"value": 1})
    transport.on(
        RESULT_PATH,
        lambda _data: (_ for _ in ()).throw(WorkerReadTimeout("lost"))
    )

    with pytest.raises(ResultOutcomeUnknown):
        client.submit_result_with_retry(result, max_attempts=3)

    assert transport.count(RESULT_PATH) == 3
    assert transport.count(CHALLENGE_PATH) == 3
    assert sleeps == [0.5, 1.0]


def test_result_retry_never_retries_a_conflict():

    transport = FakeTransport()
    sleeps = []
    client = make_client(transport, sleep=sleeps.append)
    offer = make_offer()
    result = make_result(offer, output={"value": 1})
    transport.on(RESULT_PATH, HttpResponse(409, b"{}"))

    with pytest.raises(WorkerConflictError):
        client.submit_result_with_retry(result, max_attempts=3)

    assert transport.count(RESULT_PATH) == 1
    assert sleeps == []


@pytest.mark.parametrize(
    ("status", "error_type"),
    [
        (401, WorkerAuthenticationError),
        (404, WorkerAttemptNotFound),
        (410, WorkerAttemptExpired),
        (422, WorkerRequestRejected),
    ],
)
def test_result_retry_does_not_retry_non_recoverable_statuses(
    status, error_type
):

    transport = FakeTransport()
    sleeps = []
    client = make_client(transport, sleep=sleeps.append)
    offer = make_offer()
    result = make_result(offer, output={"value": 1})
    transport.on(RESULT_PATH, HttpResponse(status, b"{}"))

    with pytest.raises(error_type):
        client.submit_result_with_retry(result, max_attempts=3)

    assert transport.count(RESULT_PATH) == 1
    assert sleeps == []


def test_result_retry_recovers_from_a_service_unavailable_response():

    transport = FakeTransport()
    sleeps = []
    client = make_client(transport, sleep=sleeps.append)
    offer = make_offer()
    result = make_result(offer, output={"value": 1})
    attempts = {"count": 0}

    def handler(_data):

        attempts["count"] += 1

        if attempts["count"] == 1:
            return HttpResponse(503, b"{}")

        return receipt_response(result)

    transport.on(RESULT_PATH, handler)

    receipt = client.submit_result_with_retry(result, max_attempts=2)

    assert receipt.status is TaskStatus.COMPLETED
    assert transport.count(RESULT_PATH) == 2
    assert sleeps == [0.5]


def test_single_result_submission_never_retries_an_unknown_outcome():

    transport = FakeTransport()
    client = make_client(transport)
    offer = make_offer()
    result = make_result(offer, output={"value": 1})
    transport.fail(RESULT_PATH, WorkerReadTimeout("lost"))

    with pytest.raises(ResultOutcomeUnknown):
        client.submit_result(result)

    assert transport.count(RESULT_PATH) == 1


def test_result_retry_uses_the_frozen_snapshot_when_the_caller_mutates_it():

    transport = FakeTransport()
    sleeps = []
    client = make_client(transport, sleep=sleeps.append)
    offer = make_offer()
    result = make_result(offer, output={"value": 1})
    frozen_expectation = make_result(offer, output={"value": 1})
    attempts = {"count": 0}
    captured = []

    def handler(_data):

        attempts["count"] += 1

        if attempts["count"] == 1:
            # The caller may keep a reference to nested mutable output.
            result.output["value"] = 999
            raise WorkerReadTimeout("Controller response lost")

        captured.append(deepcopy(result))

        return HttpResponse(200, json_bytes(receipt_data(
            frozen_expectation,
            digest=frozen_expectation.result_digest()
        )))

    transport.on(RESULT_PATH, handler)

    receipt = client.submit_result_with_retry(result, max_attempts=2)

    assert receipt.status is TaskStatus.COMPLETED
    assert result.output["value"] == 999

    bodies = [
        semantic_body(request)
        for request in transport.requests_for(RESULT_PATH)
    ]

    assert bodies[0] == bodies[1]
    assert bodies[0]["output"] == {"value": 1}
    assert receipt.result_digest == frozen_expectation.result_digest()


@pytest.mark.parametrize("max_attempts", [0, -1, 6, True, "3"])
def test_result_retry_rejects_invalid_attempt_limits(max_attempts):

    transport = FakeTransport()
    client = make_client(transport)
    offer = make_offer()
    result = make_result(offer, output={"value": 1})

    with pytest.raises(ValueError):
        client.submit_result_with_retry(result, max_attempts=max_attempts)

    assert transport.requests == []


# ======================================
# E. Receipt Validation
# ======================================


def _submit_with_receipt(transport, result, response) -> None:
    transport.on(RESULT_PATH, response)

    with pytest.raises(ReceiptValidationError):
        make_client(transport).submit_result(result)


@pytest.mark.parametrize(
    "change",
    [
        pytest.param("worker", id="worker-mismatch"),
        pytest.param("task", id="task-mismatch"),
        pytest.param("attempt", id="attempt-mismatch"),
        pytest.param("epoch", id="epoch-mismatch"),
        pytest.param("digest", id="digest-mismatch"),
        pytest.param("status", id="status-mismatch"),
        pytest.param("timestamp", id="invalid-timestamp"),
        pytest.param("naive-timestamp", id="naive-timestamp"),
        pytest.param("missing-worker", id="missing-field"),
    ],
)
def test_receipt_validation_rejects_unbound_or_invalid_receipts(change):

    transport = FakeTransport()
    offer = make_offer()
    result = make_result(offer, output={"value": 1})
    data = receipt_data(result)

    if change == "worker":
        data["worker_id"] = OTHER_WORKER_ID
    elif change == "task":
        data["task_id"] = "other-task"
    elif change == "attempt":
        data["attempt_id"] = str(uuid4())
    elif change == "epoch":
        data["controller_epoch"] = str(uuid4())
    elif change == "digest":
        data["result_digest"] = "0" * 64
    elif change == "status":
        data["status"] = "failed"
    elif change == "timestamp":
        data["accepted_at"] = "not-a-timestamp"
    elif change == "naive-timestamp":
        data["accepted_at"] = "2030-01-01T00:00:00"
    else:
        del data["worker_id"]

    _submit_with_receipt(
        transport,
        result,
        HttpResponse(200, json_bytes(data))
    )


def test_receipt_validation_rejects_malformed_documents():

    transport = FakeTransport()
    offer = make_offer()
    result = make_result(offer, output={"value": 1})

    for response in (
        HttpResponse(200, b"{not-json"),
        HttpResponse(200, b"[]"),
        HttpResponse(200, b"x" * (MAX_RECEIPT_RESPONSE_BYTES + 1)),
        HttpResponse(200, json_bytes({"detail": "not a receipt"}))
    ):
        _submit_with_receipt(transport, result, response)


def test_invalid_receipt_is_never_treated_as_accepted_and_not_retried():

    transport = FakeTransport()
    client = make_client(transport)
    offer = make_offer()
    result = make_result(offer, output={"value": 1})
    invalid = receipt_data(result, worker_id=OTHER_WORKER_ID)
    transport.on(RESULT_PATH, HttpResponse(200, json_bytes(invalid)))

    with pytest.raises(ReceiptValidationError):
        client.submit_result_with_retry(result, max_attempts=3)

    assert transport.count(RESULT_PATH) == 1


def test_valid_receipt_is_returned_unchanged_with_controller_acceptance():

    transport = FakeTransport()
    client = make_client(transport)
    offer = make_offer()
    result = make_result(offer, output={"value": 1})
    accepted_at = datetime.now(timezone.utc) + timedelta(seconds=1)
    expected = receipt_data(
        result,
        accepted_at=accepted_at,
        task_version=4
    )
    transport.on(RESULT_PATH, HttpResponse(200, json_bytes(expected)))

    receipt = client.submit_result(result)

    assert receipt.accepted_at == accepted_at
    assert receipt.task_version == 4
    assert receipt.result_digest == result.result_digest()
    assert receipt.status is TaskStatus.COMPLETED


# ======================================
# F. Transport and Security
# ======================================


class FakeSocket:
    def __init__(self):

        self.timeout = None
        self.timeouts = []

    def settimeout(self, value):

        self.timeout = value
        self.timeouts.append(value)


class FakeResponse:
    def __init__(self, status=200, body=b"{}", *, read_error=None):

        self.status = status
        self._body = body
        self._read_error = read_error

    def read(self, amount=None):

        if self._read_error is not None:
            raise self._read_error

        if amount is None:
            return self._body

        return self._body[:amount]


class FakeConnection:
    def __init__(
        self,
        *,
        response=None,
        connect_error=None,
        request_error=None,
        response_error=None,
        read_error=None
    ):

        self.sock = FakeSocket()
        self.closed = False
        self.requests = []
        self._response = response or FakeResponse()
        self._connect_error = connect_error
        self._request_error = request_error
        self._response_error = response_error
        self._read_error = read_error

    def connect(self):

        if self._connect_error is not None:
            raise self._connect_error

    def request(self, method, path, body=None, headers=None):

        if self._request_error is not None:
            raise self._request_error

        self.requests.append((method, path, body, headers))

    def getresponse(self):

        if self._response_error is not None:
            raise self._response_error

        if self._read_error is not None:
            self._response._read_error = self._read_error

        return self._response

    def close(self):
        self.closed = True


def install_http_connection(monkeypatch, connection) -> None:
    monkeypatch.setattr(
        transport_module,
        "HTTPConnection",
        lambda *args, **kwargs: connection
    )


@pytest.mark.parametrize(
    "status",
    [200, 204, 401, 403, 404, 409, 410, 413, 422, 429, 500, 503]
)
def test_transport_preserves_every_http_status(monkeypatch, status):

    connection = FakeConnection(
        response=FakeResponse(status=status, body=b'{"ok":true}')
    )
    install_http_connection(monkeypatch, connection)
    transport = HttpTransport("http://127.0.0.1:8000", timeout=3.0)

    response = transport.request("/api/v1/worker/poll", b"{}")

    assert response == HttpResponse(status=status, body=b'{"ok":true}')
    [request] = connection.requests
    assert request[0] == "POST"
    assert request[1] == "/api/v1/worker/poll"
    assert request[2] == b"{}"
    assert connection.closed is True
    assert connection.sock.timeout == 3.0


def test_transport_bounds_response_reading(monkeypatch):

    connection = FakeConnection(
        response=FakeResponse(
            status=200,
            body=b"x" * (DEFAULT_MAX_RESPONSE_BYTES + 1)
        )
    )
    install_http_connection(monkeypatch, connection)
    transport = HttpTransport("http://127.0.0.1:8000")

    with pytest.raises(WorkerProtocolError):
        transport.request("/api/v1/worker/poll", b"{}")

    assert connection.closed is True


def test_transport_distinguishes_connect_and_read_timeouts(monkeypatch):

    connection = FakeConnection(connect_error=socket.timeout("connect"))
    install_http_connection(monkeypatch, connection)
    transport = HttpTransport("http://127.0.0.1:8000")

    with pytest.raises(WorkerConnectTimeout):
        transport.request("/api/v1/worker/poll", b"{}")

    connection = FakeConnection(response_error=socket.timeout("read"))
    install_http_connection(monkeypatch, connection)

    with pytest.raises(WorkerReadTimeout):
        transport.request("/api/v1/worker/poll", b"{}")

    connection = FakeConnection(read_error=socket.timeout("body"))
    install_http_connection(monkeypatch, connection)

    with pytest.raises(WorkerReadTimeout):
        transport.request("/api/v1/worker/poll", b"{}")


def test_transport_maps_request_send_failures(monkeypatch):

    connection = FakeConnection(request_error=BrokenPipeError("broken"))
    install_http_connection(monkeypatch, connection)
    transport = HttpTransport("http://127.0.0.1:8000")

    with pytest.raises(WorkerRequestSendError):
        transport.request("/api/v1/worker/poll", b"{}")


def test_transport_tls_verification_is_enabled(monkeypatch):

    transport = HttpTransport(
        "https://controller.example.com",
        timeout=5.0,
        connect_timeout=2.0,
        read_timeout=4.0
    )

    assert transport.scheme == "https"
    assert transport.port == 443
    assert transport.connect_timeout == 2.0
    assert transport.read_timeout == 4.0
    assert transport._ssl_context.verify_mode == ssl.CERT_REQUIRED
    assert transport._ssl_context.check_hostname is True

    connection = FakeConnection(
        connect_error=ssl.SSLCertVerificationError("certificate verify failed")
    )
    monkeypatch.setattr(
        transport_module,
        "HTTPSConnection",
        lambda *args, **kwargs: connection
    )

    with pytest.raises(WorkerConnectError) as error:
        transport.request("/api/v1/worker/poll", b"{}")

    assert "certificate" not in str(error.value).lower()
    assert SECRET not in str(error.value)


def test_transport_rejects_insecure_remote_http_but_allows_loopback():

    for url in (
        "http://127.0.0.1:8000",
        "http://localhost:8000",
        "http://[::1]:8000"
    ):
        assert HttpTransport(url).scheme == "http"

    with pytest.raises(ValueError):
        HttpTransport("http://192.168.1.100:8000")

    with pytest.raises(ValueError):
        HttpTransport("http://controller.example.com")


@pytest.mark.parametrize(
    "url",
    [
        pytest.param("ftp://127.0.0.1:8000", id="unsupported-scheme"),
        pytest.param("http://user:pass@127.0.0.1:8000", id="credentials"),
        pytest.param("http://127.0.0.1:8000/api", id="path"),
        pytest.param("http://127.0.0.1:8000?x=1", id="query"),
        pytest.param("http://127.0.0.1:8000#fragment", id="fragment"),
        pytest.param("http://", id="missing-host"),
    ],
)
def test_transport_rejects_invalid_controller_urls(url):

    with pytest.raises(ValueError):
        HttpTransport(url)


@pytest.mark.parametrize("timeout", [0, -1, float("nan"), float("inf"), "5"])
def test_transport_rejects_invalid_timeouts(timeout):

    with pytest.raises(ValueError):
        HttpTransport("http://127.0.0.1:8000", timeout=timeout)


def test_transport_does_not_follow_redirects(monkeypatch):

    connection = FakeConnection(
        response=FakeResponse(status=302, body=b"")
    )
    install_http_connection(monkeypatch, connection)
    transport = HttpTransport("http://127.0.0.1:8000")

    response = transport.request("/api/v1/worker/poll", b"{}")

    assert response.status == 302
    assert len(connection.requests) == 1


def test_transport_legacy_post_contract_is_preserved(monkeypatch):

    connection = FakeConnection(
        response=FakeResponse(status=200, body=b'{"ok":true}')
    )
    install_http_connection(monkeypatch, connection)
    transport = HttpTransport("http://127.0.0.1:8000")

    assert transport.post("/api/v1/nodes", {"a": 1}) == (200, {"ok": True})

    connection = FakeConnection(response=FakeResponse(status=204, body=b""))
    install_http_connection(monkeypatch, connection)

    assert transport.post("/api/v1/nodes", {"a": 1}) == (204, {})

    connection = FakeConnection(
        response=FakeResponse(status=200, body=b'{"broken":')
    )
    install_http_connection(monkeypatch, connection)

    with pytest.raises(ValueError):
        transport.post("/api/v1/nodes", {"a": 1})

    connection = FakeConnection(
        response=FakeResponse(status=200, body=b"[]")
    )
    install_http_connection(monkeypatch, connection)

    with pytest.raises(ValueError):
        transport.post("/api/v1/nodes", {"a": 1})


def test_client_rejects_unsafe_redirect_for_read_only_operations():

    transport = FakeTransport()
    transport.on(POLL_PATH, HttpResponse(302, b""))
    client = make_client(transport)

    with pytest.raises(WorkerProtocolError):
        client.poll()

    assert transport.count(POLL_PATH) == 1


def test_client_error_messages_never_expose_credentials_proofs_or_payload():

    offer = make_offer()
    result = make_result(
        offer,
        output={"marker": OUTPUT_MARKER},
    )
    forbidden = [
        SECRET,
        PAYLOAD_MARKER,
        OUTPUT_MARKER,
        NESTED_SIGNATURE_VALUE
    ]

    transport = FakeTransport()
    transport.fail(CHALLENGE_PATH, HttpResponse(401, b"{}"))
    client = make_client(transport)

    with pytest.raises(WorkerAuthenticationError) as error:
        client.request_challenge("worker_poll")

    assert all(value not in str(error.value) for value in forbidden)

    transport = FakeTransport()
    client = make_client(transport)
    offer_from_poll = polled_offer(client, transport)
    transport.on(POLL_PATH, HttpResponse(409, b"{}"))

    with pytest.raises(WorkerConflictError) as error:
        client.poll()

    assert all(value not in str(error.value) for value in forbidden)

    transport = FakeTransport()
    client = make_client(transport)
    transport.on(RESULT_PATH, HttpResponse(409, json_bytes({
        "detail": f"conflict {OUTPUT_MARKER}"
    })))

    with pytest.raises(WorkerConflictError) as error:
        client.submit_result(result)

    assert all(value not in str(error.value) for value in forbidden)
    assert all(value not in repr(error.value) for value in forbidden)


def test_client_logs_never_contain_secrets_payloads_or_proofs(caplog):

    transport = FakeTransport()
    client = make_client(transport)
    offer = make_offer()
    result = make_result(offer, output={"marker": OUTPUT_MARKER})
    transport.on(RESULT_PATH, receipt_response(result))

    with caplog.at_level(logging.DEBUG, logger="worker.execution_client"):
        client.submit_result(result)

    assert caplog.text != ""
    assert SECRET not in caplog.text
    assert PAYLOAD_MARKER not in caplog.text
    assert OUTPUT_MARKER not in caplog.text

    [result_request] = transport.requests_for(RESULT_PATH)

    assert result_request.data["nonce"] not in caplog.text
    assert result_request.data["signature"] not in caplog.text


def test_client_representation_and_constructor_validation():

    transport = FakeTransport()
    client = make_client(transport)

    assert SECRET not in repr(client)
    assert WORKER_ID in repr(client)

    with pytest.raises(ValueError):
        WorkerExecutionClient("bad id", SECRET, transport)

    with pytest.raises(ValueError):
        WorkerExecutionClient(WORKER_ID, "not-a-secret", transport)

    with pytest.raises(ValueError):
        WorkerExecutionClient(WORKER_ID, SECRET.upper(), transport)

    with pytest.raises(ValueError):
        WorkerExecutionClient(WORKER_ID, SECRET, None)

    with pytest.raises(ValueError):
        WorkerExecutionClient(
            WORKER_ID, SECRET, transport, retry_base_delay=0
        )

    with pytest.raises(ValueError):
        WorkerExecutionClient(
            WORKER_ID, SECRET, transport,
            retry_base_delay=2.0, retry_max_delay=1.0
        )


def test_client_builds_from_worker_config():

    identity = NodeIdentity(
        node_id=WORKER_ID,
        name="Config worker",
        node_type=NodeType.EDGE_WORKER,
        endpoint="http://127.0.0.1:9501",
        capabilities=["classification"]
    )
    config = WorkerConfig(
        identity=identity,
        secret=SECRET,
        controller_url="http://127.0.0.1:8000",
        gpu_index=0,
        heartbeat_interval=5.0,
        http_timeout=5.0
    )
    transport = FakeTransport()

    client = WorkerExecutionClient.from_worker_config(
        config, transport=transport
    )

    assert client.worker_id == WORKER_ID
    assert SECRET not in repr(client)


# ======================================
# Integration Smoke Test (TestClient transport)
# ======================================


@pytest.fixture
def controller_app():

    secret = generate_node_secret()
    app = create_app(
        node_secrets={WORKER_ID: secret},
        execution_tick_interval=3600.0
    )
    registry = app.state.node_registry
    node = registry.register(NodeIdentity(
        node_id=WORKER_ID,
        name="Execution client worker",
        node_type=NodeType.EDGE_WORKER,
        endpoint="http://127.0.0.1:9501",
        capabilities=["classification"]
    ))
    now = datetime.now(timezone.utc)
    registry.approve_node(
        WORKER_ID,
        expected_version=node.trust.version,
        approved_by="test-admin",
        allowed_data_classes=[
            DataClassification.PUBLIC,
            DataClassification.INTERNAL
        ],
        expires_at=now + timedelta(hours=1)
    )
    registry.update_runtime(WORKER_ID, ResourceSnapshot(
        gpu_metrics_available=False,
        cpu_usage=10,
        memory_usage=20,
        latency_ms=5,
        collected_at=now
    ))

    return app, secret


class LiveControllerTransport:
    """Adapter that routes the standalone client through real Worker HTTP APIs."""

    def __init__(self, client):

        self.client = client
        self.records = []

    def request(self, path, payload, *, max_response_bytes=None):

        if isinstance(payload, (bytes, bytearray)):
            body = bytes(payload)
        else:
            body = json.dumps(payload).encode("utf-8")

        self.records.append((path, body))

        response = self.client.post(
            path,
            content=body,
            headers={"Content-Type": "application/json"}
        )

        return HttpResponse(
            status=response.status_code,
            body=response.content
        )


def test_execution_client_smoke_against_live_controller_app(controller_app):

    app, secret = controller_app
    expected_paths = [
        CHALLENGE_PATH,
        POLL_PATH,
        CHALLENGE_PATH,
        START_PATH,
        CHALLENGE_PATH,
        RESULT_PATH
    ]

    with TestClient(app) as client:

        dispatcher = app.state.execution_dispatcher
        task = app.state.task_service.submit_task(TaskRequest(
            task_type=TaskType.CLASSIFICATION,
            required_capabilities=["classification"],
            payload={"items": ["alpha", "beta"], "marker": PAYLOAD_MARKER}
        ))
        scheduled = dispatcher.schedule_next()
        assert scheduled is not None
        assert scheduled.task_id == task.task_id
        assert scheduled.status is TaskStatus.SCHEDULED

        transport = LiveControllerTransport(client)
        execution_client = WorkerExecutionClient(
            WORKER_ID, secret, transport
        )

        offer = execution_client.poll()

        assert isinstance(offer, PollOffer)
        assert offer.task_id == task.task_id
        # Poll never triggers Start by itself.
        assert [path for path, _body in transport.records] == [
            CHALLENGE_PATH, POLL_PATH
        ]

        grant = execution_client.start(offer)

        assert grant.request.payload == {
            "items": ["alpha", "beta"],
            "marker": PAYLOAD_MARKER
        }

        result = ExecutionResponse(
            task_id=offer.task_id,
            attempt_id=offer.attempt_id,
            controller_epoch=offer.controller_epoch,
            success=True,
            output={"item_count": len(grant.request.payload["items"])},
            latency_ms=3.5
        )

        receipt = execution_client.submit_result(result)

        assert receipt.status is TaskStatus.COMPLETED
        assert receipt.worker_id == WORKER_ID
        assert receipt.task_id == task.task_id
        assert receipt.attempt_id == offer.attempt_id
        assert receipt.result_digest == result.result_digest()

        snapshot = dispatcher.get_execution_snapshot(task.task_id)

        assert snapshot.task.status is TaskStatus.COMPLETED
        assert snapshot.receipt == receipt
        assert snapshot.task.result.output == {"item_count": 2}
        assert snapshot.attempt is not None

        assert [path for path, _body in transport.records] == expected_paths

        signed = {}

        for path, body in transport.records:

            if path == CHALLENGE_PATH:
                continue

            signed.setdefault(path, []).append(json.loads(body))

        purposes = {
            POLL_PATH: "worker_poll",
            START_PATH: "worker_start",
            RESULT_PATH: "worker_result"
        }

        for path, purpose in purposes.items():

            [signed_body] = signed[path]
            proof = dict(signed_body)
            signature = proof.pop("signature")

            expected = create_signature(
                WORKER_ID,
                proof["nonce"],
                secret,
                purpose=purpose,
                payload_digest=execution_body_digest(proof)
            )

            assert signature == expected

        nonces = [body[0]["nonce"] for body in signed.values()]

        assert len(set(nonces)) == 3
        assert PAYLOAD_MARKER not in json.dumps(
            receipt.model_dump(mode="json")
        )


def test_execution_client_poll_204_against_live_controller_app(controller_app):

    app, secret = controller_app

    with TestClient(app) as client:

        transport = LiveControllerTransport(client)
        execution_client = WorkerExecutionClient(
            WORKER_ID, secret, transport
        )

        assert execution_client.poll() is None
        assert [path for path, _body in transport.records] == [
            CHALLENGE_PATH, POLL_PATH
        ]
