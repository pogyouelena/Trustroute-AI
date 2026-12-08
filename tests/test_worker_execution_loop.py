"""Deterministic tests for the standalone Worker execution loop."""

import ast
import inspect
import json
import logging
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from threading import Event, Lock, enumerate as running_threads
from uuid import UUID

import pytest
from fastapi.testclient import TestClient

from backend.main import create_app
from backend.models.execution import AttemptStatus, ExecutionOffer, ExecutionRequest, ExecutionResponse, ResultReceipt
from backend.models.identity import NodeIdentity, NodeType
from backend.models.runtime_state import RuntimeStatus
from backend.models.task import TaskRequest, TaskStatus, TaskType
from backend.models.trust_state import DataClassification, TrustStatus
from backend.security.execution_body import MAX_EXECUTION_BODY_BYTES
from backend.security.identity import generate_node_secret
from worker.agent import WorkerAgent
from worker.capability_validation import CapabilityPolicy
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
    WorkerProtocolError,
    WorkerRateLimited,
    WorkerServiceUnavailable,
)
from tests.test_worker_execution_client import FakeTransport, poll_response, receipt_response
from worker import execution_loop, executor
from worker.execution_client import CHALLENGE_PATH, POLL_PATH, RESULT_PATH, START_PATH, PollOffer, WorkerExecutionClient
from worker.execution_loop import WorkerExecutionConfig, WorkerExecutionLoop, WorkerExecutionState
from worker.executor import ExecutionError, ExecutionOutcome, HandlerExecutor
from worker.handler_registry import HandlerRegistry, HandlerSpec
from worker.transport import HttpResponse


LOOP_WORKER_ID = "standalone-loop-worker"
LOOP_NOW = datetime(2040, 1, 1, tzinfo=timezone.utc)
TASK_PAYLOAD_MARKER = "private-loop-task-payload"
RESULT_OUTPUT_MARKER = "private-loop-result-output"
EXCEPTION_MARKER = "private-loop-exception-secret-and-proof"
EVENT_TIMEOUT = 4


def _make_offer(number=1, *, epoch=1):
    return PollOffer(
        task_id=f"standalone-task-{number}",
        attempt_id=UUID(int=number),
        controller_epoch=UUID(int=epoch),
        expires_at=LOOP_NOW + timedelta(minutes=5),
    )


def _make_grant(offer, *, worker_id=LOOP_WORKER_ID, task_type=TaskType.CLASSIFICATION):
    return ExecutionRequest(
        offer=ExecutionOffer(
            **offer.model_dump(), worker_id=worker_id, selected_trust_version=1,
        ),
        request=TaskRequest(
            task_id=offer.task_id,
            task_type=task_type,
            payload={"task_input": TASK_PAYLOAD_MARKER},
            created_at=LOOP_NOW,
        ),
    )


def _make_receipt(result, *, worker_id=LOOP_WORKER_ID):
    return ResultReceipt(
        task_id=result.task_id,
        attempt_id=result.attempt_id,
        controller_epoch=result.controller_epoch,
        worker_id=worker_id,
        status=TaskStatus.COMPLETED if result.success else TaskStatus.FAILED,
        task_version=4,
        accepted_at=LOOP_NOW,
        result_digest=result.result_digest(),
    )


def _resolve_loop_step(step, *args):
    if isinstance(step, BaseException):
        raise step
    return step(*args) if callable(step) else step


class LoopClientDouble:
    worker_id = LOOP_WORKER_ID

    def __init__(self, *, polls=(), starts=(), submissions=()):
        self.poll_steps = deque(polls)
        self.start_steps = deque(starts)
        self.submission_steps = deque(submissions)
        self.poll_count = 0
        self.start_calls = []
        self.result_calls = []
        self.receipts = []
        self._real_client = WorkerExecutionClient(self.worker_id, "ba" * 32, self)

    def request(self, *args, **kwargs):
        pytest.fail("Local preparation must not make an HTTP request")

    def prepare_result(self, result):
        return self._real_client.prepare_result(result)

    def poll(self):
        self.poll_count += 1
        return _resolve_loop_step(self.poll_steps.popleft()) if self.poll_steps else None

    def start(self, offer, *, before_send=None):
        if before_send is not None and not before_send():
            raise StartNotSent()
        self.start_calls.append(offer)
        step = self.start_steps.popleft() if self.start_steps else _make_grant
        return _resolve_loop_step(step, offer)

    def submit_result_with_retry(self, result, *, max_attempts):
        self.result_calls.append((result.model_copy(deep=True), max_attempts))
        step = self.submission_steps.popleft() if self.submission_steps else _make_receipt
        receipt = _resolve_loop_step(step, result)
        self.receipts.append(receipt)
        return receipt


class LoopExecutorDouble:
    def __init__(self, handler):
        self.handler = handler
        self.grants = []

    def execute(self, grant):
        self.grants.append(grant)
        return self.handler(grant)


def _make_loop(client, executor, *, config=None, clock=lambda: 0.0, wait=None):
    return WorkerExecutionLoop(
        client, executor, config=config or WorkerExecutionConfig(), clock=clock, wait=wait,
    )


def _loop_success(_grant, *, output=None):
    if output is None:
        output = {"prediction": RESULT_OUTPUT_MARKER}
    return ExecutionOutcome(success=True, output=output)


def _real_execution_client(transport):
    return WorkerExecutionClient(LOOP_WORKER_ID, "ba" * 32, transport, sleep=lambda _: None)


def test_execution_loop_idle_poll_does_not_start_or_submit():
    client = LoopClientDouble(polls=[None])
    executor = LoopExecutorDouble(_loop_success)
    loop = _make_loop(client, executor)

    loop.run_once()

    assert client.poll_count == 1
    assert client.start_calls == client.result_calls == executor.grants == []
    assert loop.state is WorkerExecutionState.IDLE
    assert loop.pending_result is None


def test_execution_loop_finishes_one_task_then_accepts_another_and_skips_duplicates():
    first, second = _make_offer(), _make_offer(2)
    client = LoopClientDouble(polls=[first, first, second])
    executor = LoopExecutorDouble(_loop_success)
    elapsed = [0.0]

    def clock():
        return elapsed[0]

    def execute(grant):
        elapsed[0] += 0.075
        return _loop_success(grant)

    executor.handler = execute
    loop = _make_loop(client, executor, clock=clock)

    loop.run_once()
    loop.run_once()
    loop.run_once()

    assert client.start_calls == [first, second]
    assert [grant.request.payload for grant in executor.grants] == [{"task_input": TASK_PAYLOAD_MARKER}] * 2
    submitted = [result for result, _ in client.result_calls]
    assert [result.task_id for result in submitted] == [first.task_id, second.task_id]
    assert [result.attempt_id for result in submitted] == [first.attempt_id, second.attempt_id]
    assert [result.controller_epoch for result in submitted] == [first.controller_epoch, second.controller_epoch]
    assert all(result.output == {"prediction": RESULT_OUTPUT_MARKER} for result in submitted)
    assert [result.latency_ms for result in submitted] == pytest.approx([75.0, 75.0])
    assert [receipt.status for receipt in client.receipts] == [TaskStatus.COMPLETED] * 2
    assert loop.pending_result is None


@pytest.mark.parametrize(
    "start_error",
    [
        pytest.param(WorkerAuthorizationDenied(operation="Start"), id="trust-denied"),
        pytest.param(WorkerAttemptNotFound(operation="Start"), id="attempt-missing"),
        pytest.param(WorkerAttemptExpired(operation="Start"), id="attempt-expired"),
        pytest.param(WorkerConflictError(operation="Start"), id="state-or-epoch-conflict"),
        pytest.param(WorkerConnectError(EXCEPTION_MARKER), id="connection-before-send"),
        pytest.param(StartOutcomeUnknown(), id="connection-after-send"),
    ],
)
def test_execution_loop_start_failure_never_passes_payload_to_executor(start_error):
    offer = _make_offer()
    client = LoopClientDouble(polls=[offer], starts=[start_error])
    executor = LoopExecutorDouble(_loop_success)
    loop = _make_loop(client, executor)

    loop.run_once()

    assert client.start_calls == [offer]
    assert executor.grants == client.result_calls == []
    assert loop.pending_result is None


def test_execution_loop_never_restarts_an_ambiguous_attempt_but_accepts_a_distinct_epoch():
    old_offer, new_offer = _make_offer(), _make_offer(epoch=2)
    client = LoopClientDouble(polls=[old_offer, old_offer, new_offer], starts=[StartOutcomeUnknown()])
    executor = LoopExecutorDouble(_loop_success)
    loop = _make_loop(client, executor)

    for _ in range(3):
        loop.run_once()

    assert client.start_calls == [old_offer, new_offer]
    assert [grant.offer.controller_epoch for grant in executor.grants] == [new_offer.controller_epoch]
    assert [result.controller_epoch for result, _ in client.result_calls] == [new_offer.controller_epoch]


def test_execution_loop_preserves_the_original_assignment_when_executor_changes_its_copy():
    offer = _make_offer()
    client = LoopClientDouble(polls=[offer])

    def mutate(grant):
        grant.request.task_id = "task-id-provided-by-executor"
        return _loop_success(grant)

    loop = _make_loop(client, LoopExecutorDouble(mutate))

    loop.run_once()

    [(result, _)] = client.result_calls
    assert (result.task_id, result.attempt_id, result.controller_epoch) == (
        offer.task_id, offer.attempt_id, offer.controller_epoch,
    )


def test_execution_loop_retains_and_recovers_the_same_result_before_polling_again():
    first, second = _make_offer(), _make_offer(2)
    client = LoopClientDouble(polls=[first, second], submissions=[ResultOutcomeUnknown()])
    output = {"prediction": [RESULT_OUTPUT_MARKER]}
    executor = LoopExecutorDouble(lambda grant: _loop_success(grant, output=output))
    loop = _make_loop(client, executor)

    loop.run_once()
    assert loop.pending_result is not None
    assert client.receipts == []
    assert len(executor.grants) == client.poll_count == 1
    expected = client.result_calls[0][0].model_dump(mode="json")

    output["prediction"].append("late change to executor-owned output")
    loop.pending_result.output["prediction"].append("late change to inspection snapshot")
    loop.run_once()

    assert len(executor.grants) == client.poll_count == 1
    assert loop.pending_result is None
    assert len(client.receipts) == 1
    assert client.result_calls[1][0].model_dump(mode="json") == expected
    assert client.receipts[0].result_digest == client.result_calls[0][0].result_digest()

    loop.run_once()
    assert [grant.offer.task_id for grant in executor.grants] == [first.task_id, second.task_id]


def test_execution_loop_concurrent_iteration_cannot_claim_a_second_task():
    first, second = _make_offer(), _make_offer(2)
    entered = Event()
    release = Event()
    client = LoopClientDouble(polls=[first, second])

    def blocked(grant):
        entered.set()
        assert release.wait(EVENT_TIMEOUT)
        return _loop_success(grant)

    executor = LoopExecutorDouble(blocked)
    loop = _make_loop(client, executor)
    with ThreadPoolExecutor(max_workers=2) as threads:
        active = threads.submit(loop.run_once)
        try:
            assert entered.wait(EVENT_TIMEOUT)
            contender = threads.submit(loop.run_once)
            contender.result(timeout=EVENT_TIMEOUT)
            assert client.poll_count == 1
        finally:
            release.set()
        active.result(timeout=EVENT_TIMEOUT)

    assert client.start_calls == [first]
    assert len(executor.grants) == len(client.result_calls) == 1


def test_execution_loop_stop_while_poll_is_in_flight_discards_the_offer():
    offer = _make_offer()
    started_poll, complete_poll = Event(), Event()

    def poll():
        started_poll.set()
        assert complete_poll.wait(EVENT_TIMEOUT)
        return offer

    client = LoopClientDouble(polls=[poll])
    executor = LoopExecutorDouble(_loop_success)
    loop = _make_loop(client, executor)

    with ThreadPoolExecutor(max_workers=1) as threads:
        running = threads.submit(loop.run_once)
        try:
            assert started_poll.wait(EVENT_TIMEOUT)
            loop.request_stop()
        finally:
            complete_poll.set()
        running.result(timeout=EVENT_TIMEOUT)

    loop.run_once()
    assert client.poll_count == 1
    assert client.start_calls == client.result_calls == executor.grants == []


@pytest.mark.parametrize("phase", ["start", "execute", "result"])
def test_execution_loop_finishes_an_inflight_grant_after_stop_request(phase):
    first, second = _make_offer(), _make_offer(2)
    entered, release = Event(), Event()

    def pause(expected, value):
        if phase == expected:
            entered.set()
            assert release.wait(EVENT_TIMEOUT)
        return value

    client = LoopClientDouble(
        polls=[first, second],
        starts=[lambda offer: pause("start", _make_grant(offer))],
        submissions=[lambda result: pause("result", _make_receipt(result))],
    )
    executor = LoopExecutorDouble(lambda grant: pause("execute", _loop_success(grant)))
    loop = _make_loop(client, executor)

    with ThreadPoolExecutor(max_workers=1) as threads:
        active = threads.submit(loop.run_once)
        try:
            assert entered.wait(EVENT_TIMEOUT)
            loop.request_stop()
        finally:
            release.set()
        active.result(timeout=EVENT_TIMEOUT)

    loop.run_once()
    assert client.poll_count == 1 and client.start_calls == [first]
    assert len(executor.grants) == len(client.result_calls) == len(client.receipts) == 1


def test_execution_loop_stop_with_an_unresolved_result_does_not_reexecute_or_acknowledge():
    offer = _make_offer()
    client = LoopClientDouble(polls=[offer], submissions=[ResultOutcomeUnknown()])
    executor = LoopExecutorDouble(_loop_success)
    loop = _make_loop(client, executor)

    loop.run_once()
    assert loop.pending_result is not None

    loop.request_stop()
    loop.run_once()

    assert loop.pending_result is not None
    assert len(executor.grants) == client.poll_count == 1
    assert len(client.result_calls) == 1
    assert client.receipts == []


def test_fatal_heartbeat_identity_loss_during_start_prevents_execution():
    offer = _make_offer()
    entered, release = Event(), Event()

    def finish_start(assignment):
        entered.set()
        assert release.wait(EVENT_TIMEOUT)
        return _make_grant(assignment)

    client = LoopClientDouble(polls=[offer], starts=[finish_start])
    executor = LoopExecutorDouble(_loop_success)
    loop = _make_loop(client, executor)

    with ThreadPoolExecutor(max_workers=1) as threads:
        active = threads.submit(loop.run_once)
        try:
            assert entered.wait(EVENT_TIMEOUT)
            loop.request_stop(authorization_lost=True)
        finally:
            release.set()
        assert active.result(timeout=EVENT_TIMEOUT) is WorkerExecutionState.STOPPED

    assert loop.stop_reason == "heartbeat_authorization_lost"
    assert not executor.grants and not client.result_calls


def test_execution_loop_authentication_failure_stops_even_with_another_available_offer():
    first, second = _make_offer(), _make_offer(2)
    client = LoopClientDouble(
        polls=[first, second], starts=[WorkerAuthenticationError(operation="Start")],
    )
    executor = LoopExecutorDouble(_loop_success)
    loop = _make_loop(client, executor)

    loop.run_once()
    loop.run_once()

    assert loop.state is WorkerExecutionState.STOPPED
    assert client.poll_count == 1 and client.start_calls == [first]
    assert executor.grants == client.result_calls == []


def test_execution_loop_can_poll_the_same_offer_after_a_failed_connection_before_start():
    offer = _make_offer()
    client = LoopClientDouble(polls=[offer, offer], starts=[WorkerConnectError(EXCEPTION_MARKER)])
    executor = LoopExecutorDouble(_loop_success)
    loop = _make_loop(client, executor)

    loop.run_once()
    loop.run_once()

    assert client.start_calls == [offer, offer]
    assert len(executor.grants) == len(client.receipts) == 1


@pytest.mark.parametrize(
    ("status", "body"),
    [(500, b"internal server details"), (503, b"upstream proxy error"), (200, b"partial grant")],
    ids=["post-send-500", "post-send-503", "invalid-grant"],
)
def test_execution_loop_quarantines_a_real_client_ambiguous_start(status, body):
    offer = _make_offer()
    transport = FakeTransport()
    transport.on(POLL_PATH, poll_response(offer))
    transport.on(START_PATH, HttpResponse(status, body))
    executor = LoopExecutorDouble(_loop_success)
    loop = _make_loop(_real_execution_client(transport), executor)

    loop.run_once()
    loop.run_once()

    assert transport.count(POLL_PATH) == 2
    assert transport.count(START_PATH) == 1
    assert transport.count(RESULT_PATH) == 0
    assert executor.grants == []


def test_execution_loop_checks_stop_after_start_challenge_and_before_start_post():
    offer = _make_offer()
    transport = FakeTransport()
    transport.on(POLL_PATH, poll_response(offer))
    transport.on(START_PATH, HttpResponse(200, _make_grant(offer).model_dump_json().encode()))
    challenge_requested = Event()
    release_challenge = Event()

    def challenge(body):
        if body["purpose"] == "worker_start":
            challenge_requested.set()
            assert release_challenge.wait(EVENT_TIMEOUT)
        return transport.default_challenge(body)

    transport.set_challenge_handler(challenge)
    executor = LoopExecutorDouble(_loop_success)
    loop = _make_loop(_real_execution_client(transport), executor)

    with ThreadPoolExecutor(max_workers=1) as threads:
        running = threads.submit(loop.run_once)
        try:
            assert challenge_requested.wait(EVENT_TIMEOUT)
            loop.request_stop()
        finally:
            release_challenge.set()
        assert running.result(timeout=EVENT_TIMEOUT) is WorkerExecutionState.STOPPED

    assert transport.count(POLL_PATH) == 1
    assert transport.count(CHALLENGE_PATH) == 2
    assert transport.count(START_PATH) == transport.count(RESULT_PATH) == 0
    assert executor.grants == []


def test_execution_loop_never_executes_a_schema_shaped_grant_with_invalid_unicode_data():
    offer = _make_offer()
    transport = FakeTransport()
    transport.on(POLL_PATH, poll_response(offer))
    grant = json.loads(_make_grant(offer).model_dump_json())
    grant["request"]["payload"] = {"invalid": "\ud800"}
    transport.on(START_PATH, HttpResponse(200, json.dumps(grant).encode()))
    executor = LoopExecutorDouble(_loop_success)
    loop = _make_loop(_real_execution_client(transport), executor)

    loop.run_once()
    loop.run_once()

    assert transport.count(START_PATH) == 1
    assert transport.count(RESULT_PATH) == 0
    assert executor.grants == []


def test_execution_loop_refuses_new_attempts_instead_of_evicting_an_unresolved_start():
    first, second = _make_offer(), _make_offer(2)
    client = LoopClientDouble(polls=[first, second, first], starts=[StartOutcomeUnknown()])
    executor = LoopExecutorDouble(_loop_success)
    loop = _make_loop(client, executor, config=WorkerExecutionConfig(max_tracked_attempts=1))

    for _ in range(3):
        loop.run_once()

    assert loop.state is WorkerExecutionState.STOPPED
    assert loop.stop_reason == "attempt_tracking_limit"
    assert client.start_calls == [first]
    assert executor.grants == client.result_calls == []


@pytest.mark.parametrize(
    ("error", "code"),
    [(ExecutionError(EXCEPTION_MARKER), "execution_failed"), (RuntimeError(EXCEPTION_MARKER), "execution_failed")],
    ids=["expected-error", "unexpected-exception"],
)
def test_execution_loop_reports_executor_failure_as_a_sanitized_result(error, code, caplog):
    offer = _make_offer()
    client = LoopClientDouble(polls=[offer])
    executor = LoopExecutorDouble(lambda grant: _resolve_loop_step(error))
    loop = _make_loop(client, executor)

    with caplog.at_level(logging.DEBUG, logger="worker"):
        loop.run_once()

    [(result, _)] = client.result_calls
    assert result.success is False and result.output is None
    assert result.error_code == code
    assert EXCEPTION_MARKER not in result.model_dump_json()
    assert EXCEPTION_MARKER not in caplog.text
    assert TASK_PAYLOAD_MARKER not in caplog.text
    assert loop.last_receipt.status is TaskStatus.FAILED


def test_execution_loop_reports_unsupported_task_type_without_running_other_handlers():
    offer = _make_offer()
    client = LoopClientDouble(polls=[offer])

    def wrong_handler(grant):
        pytest.fail("This explicitly registered handler is for a different task type")

    loop = _make_loop(client, HandlerExecutor({TaskType.EMBEDDING: wrong_handler}))
    loop.run_once()

    [(result, _)] = client.result_calls
    assert result.success is False and result.error_code == "unsupported_task_type"
    assert loop.last_receipt.status is TaskStatus.FAILED


@pytest.mark.parametrize(
    "invalid_output",
    [
        pytest.param(lambda: object(), id="unsupported-object"),
        pytest.param(lambda: (1, 2), id="tuple-is-not-a-json-array"),
        pytest.param(lambda: {"float": float("nan")}, id="non-finite-number"),
        pytest.param(lambda: "x" * MAX_EXECUTION_BODY_BYTES, id="oversized-output-with-envelope"),
        pytest.param(lambda: {"invalid-unicode": "\ud800"}, id="invalid-unicode"),
    ],
)
def test_execution_loop_reports_unsupported_or_oversized_output_without_coercing_it(invalid_output):
    offer = _make_offer()
    client = LoopClientDouble(polls=[offer])
    executor = LoopExecutorDouble(lambda grant: _loop_success(grant, output=invalid_output()))
    loop = _make_loop(client, executor)

    loop.run_once()

    [(result, _)] = client.result_calls
    assert result.success is False and result.output is None
    assert result.error_code == "invalid_execution_output"
    assert loop.last_receipt.status is TaskStatus.FAILED


def test_execution_loop_sends_explicit_failed_computation_for_a_failed_outcome():
    offer = _make_offer()
    client = LoopClientDouble(polls=[offer])
    loop = _make_loop(client, LoopExecutorDouble(lambda grant: ExecutionOutcome(success=False)))

    loop.run_once()

    [(result, _)] = client.result_calls
    assert result.success is False and result.output is None
    assert loop.last_receipt.status is TaskStatus.FAILED


def test_execution_loop_result_retries_use_fresh_nonces_and_preserve_the_semantic_wire_body(caplog):
    offer = _make_offer()
    transport = FakeTransport()
    transport.on(POLL_PATH, poll_response(offer))
    transport.on(START_PATH, HttpResponse(200, _make_grant(offer).model_dump_json().encode()))
    transport.fail(RESULT_PATH, HttpResponse(503, b"private result intermediary diagnostic"))

    def accept(body):
        data = {field: body[field] for field in ExecutionResponse.model_fields}
        return receipt_response(ExecutionResponse.model_validate(data), worker_id=LOOP_WORKER_ID)

    transport.on(RESULT_PATH, accept)
    executor = LoopExecutorDouble(_loop_success)
    loop = _make_loop(_real_execution_client(transport), executor)

    with caplog.at_level(logging.DEBUG, logger="worker"):
        loop.run_once()

    first, second = transport.requests_for(RESULT_PATH)
    assert first.data["nonce"] != second.data["nonce"]
    assert first.data["signature"] != second.data["signature"]
    assert {key: value for key, value in first.data.items() if key not in {"nonce", "signature"}} == {
        key: value for key, value in second.data.items() if key not in {"nonce", "signature"}
    }
    assert transport.count(START_PATH) == len(executor.grants) == 1
    assert loop.last_receipt.status is TaskStatus.COMPLETED
    assert loop.pending_result is None
    assert all(secret not in caplog.text for secret in (
        "ba" * 32, TASK_PAYLOAD_MARKER, RESULT_OUTPUT_MARKER, first.data["nonce"], first.signature,
        second.data["nonce"], second.signature, "private result intermediary diagnostic",
    ))


@pytest.mark.parametrize("bad_receipt", ["invalid-body", "wrong-digest"])
def test_execution_loop_retains_result_without_acknowledgement_for_invalid_receipt(bad_receipt):
    offer = _make_offer()
    transport = FakeTransport()
    transport.on(POLL_PATH, poll_response(offer))
    transport.on(START_PATH, HttpResponse(200, _make_grant(offer).model_dump_json().encode()))

    def reject(body):
        if bad_receipt == "invalid-body":
            return HttpResponse(200, b"incomplete receipt")
        data = {field: body[field] for field in ExecutionResponse.model_fields}
        model = ExecutionResponse.model_validate(data)
        return receipt_response(model, worker_id=LOOP_WORKER_ID, digest="0" * 64)

    transport.on(RESULT_PATH, reject)
    loop = _make_loop(_real_execution_client(transport), LoopExecutorDouble(_loop_success))

    loop.run_once()
    loop.run_once()

    assert loop.state is WorkerExecutionState.STOPPED
    assert loop.stop_reason == "result_receipt_invalid"
    assert loop.last_receipt is None and loop.pending_result is not None
    assert transport.count(POLL_PATH) == transport.count(RESULT_PATH) == 1


def test_execution_loop_bounds_pending_result_recovery_without_per_cycle_retry_multiplication():
    first, second = _make_offer(), _make_offer(2)
    client = LoopClientDouble(polls=[first, second], submissions=[ResultOutcomeUnknown() for _ in range(4)])
    executor = LoopExecutorDouble(_loop_success)
    loop = _make_loop(
        client, executor, config=WorkerExecutionConfig(result_max_attempts=3, pending_recovery_cycles=2),
    )

    for _ in range(6):
        loop.run_once()

    assert loop.state is WorkerExecutionState.STOPPED
    assert loop.stop_reason == "result_recovery_exhausted"
    assert [max_attempts for _, max_attempts in client.result_calls] == [3, 1, 1]
    assert client.poll_count == len(executor.grants) == 1
    assert loop.last_receipt is None and loop.pending_result is not None
    assert len({result.result_digest() for result, _ in client.result_calls}) == 1


@pytest.mark.parametrize(
    ("result_error", "reason"),
    [
        (WorkerConflictError(operation="Result"), "result_conflict"),
        (WorkerAttemptNotFound(operation="Result"), "result_attempt_not_found"),
        (WorkerAttemptExpired(operation="Result"), "result_attempt_expired"),
        (ReceiptValidationError(), "result_receipt_invalid"),
    ],
    ids=["conflict", "attempt-missing", "attempt-expired", "invalid-receipt"],
)
def test_execution_loop_preserves_unknown_result_after_terminal_recovery_error(result_error, reason):
    first, second = _make_offer(), _make_offer(2)
    client = LoopClientDouble(polls=[first, second], submissions=[ResultOutcomeUnknown(), result_error])
    executor = LoopExecutorDouble(_loop_success)
    loop = _make_loop(client, executor)

    loop.run_once()
    loop.run_once()
    loop.run_once()

    assert loop.state is WorkerExecutionState.STOPPED
    assert loop.stop_reason == reason
    assert loop.last_receipt is None and loop.pending_result is not None
    assert client.poll_count == len(executor.grants) == 1
    assert len(client.result_calls) == 2


def test_execution_loop_continuous_polling_resets_and_caps_communication_backoff():
    error = WorkerServiceUnavailable(operation="Poll")
    client = LoopClientDouble(polls=[error, error, error, error, None, error])
    config = WorkerExecutionConfig(poll_interval=4.0, backoff_initial=0.5, backoff_max=1.5)
    delays = []

    def wait(delay):
        delays.append(delay)
        if len(delays) == 6:
            loop.request_stop()

    loop = _make_loop(client, LoopExecutorDouble(_loop_success), config=config, wait=wait)
    loop.run()

    assert delays == [0.5, 1.0, 1.5, 1.5, 4.0, 0.5]
    assert client.poll_count == 6
    assert loop.state is WorkerExecutionState.STOPPED


@pytest.mark.parametrize("poll_error", [None, WorkerRateLimited(operation="Poll")], ids=["idle", "backoff"])
def test_execution_loop_stop_wakes_waiting_worker(poll_error):
    client = LoopClientDouble(polls=[poll_error])
    config = WorkerExecutionConfig(poll_interval=60.0, backoff_initial=60.0, backoff_max=60.0)
    entered_wait = Event()
    loop = _make_loop(client, LoopExecutorDouble(_loop_success), config=config)
    original_wait = loop._wait

    def observed_wait(delay):
        entered_wait.set()
        return original_wait(delay)

    loop._wait = observed_wait
    with ThreadPoolExecutor(max_workers=1) as threads:
        running = threads.submit(loop.run)
        try:
            assert entered_wait.wait(EVENT_TIMEOUT)
        finally:
            loop.request_stop()
        running.result(timeout=EVENT_TIMEOUT)

    assert client.poll_count == 1
    assert loop.state is WorkerExecutionState.STOPPED


def test_execution_loop_checks_stop_again_immediately_before_start():
    offer = _make_offer()

    def poll_and_request_stop():
        loop.request_stop()
        return offer

    client = LoopClientDouble(polls=[poll_and_request_stop])
    loop = _make_loop(client, LoopExecutorDouble(_loop_success))

    assert loop.run_once() is WorkerExecutionState.STOPPED
    assert client.poll_count == 1
    assert client.start_calls == client.result_calls == []


def test_execution_loop_does_not_report_shutdown_interrupt_as_successful_computation():
    offer = _make_offer()
    client = LoopClientDouble(polls=[offer])
    executor = LoopExecutorDouble(lambda grant: _resolve_loop_step(KeyboardInterrupt()))
    loop = _make_loop(client, executor)

    with pytest.raises(KeyboardInterrupt):
        loop.run_once()

    assert client.result_calls == []
    assert loop.last_receipt is None


@pytest.mark.parametrize(
    "invalid_config",
    [
        {"poll_interval": 0}, {"poll_interval": float("nan")}, {"poll_interval": True},
        {"backoff_initial": 2, "backoff_max": 1}, {"result_max_attempts": 6},
        {"pending_recovery_cycles": -1}, {"max_tracked_attempts": 0},
    ],
    ids=["zero-interval", "non-finite-interval", "boolean-interval", "inverted-backoff", "retry-limit",
         "negative-recovery", "empty-tracker"],
)
def test_execution_loop_rejects_unsafe_configuration(invalid_config):
    with pytest.raises(ValueError):
        WorkerExecutionConfig(**invalid_config)


@pytest.mark.parametrize("module", [execution_loop, executor])
def test_execution_loop_and_executor_do_not_import_controller_services(module):
    forbidden = ("backend.main", "backend.api", "backend.nodes", "backend.services", "backend.scheduler")
    imports = []
    for node in ast.walk(ast.parse(inspect.getsource(module))):
        if isinstance(node, ast.Import):
            imports.extend(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imports.append(node.module)

    assert not any(name == prefix or name.startswith(prefix + ".") for name in imports for prefix in forbidden)


_AGENT_WAIT_SECONDS = 10.0
_AGENT_HEARTBEAT_PATH = "/api/v1/runtime/heartbeat"
_AGENT_REGISTER_PATH = "/api/v1/nodes"


def _agent_identity():
    return NodeIdentity(
        node_id="execution-loop-worker",
        name="Execution Loop Worker",
        node_type=NodeType.EDGE_WORKER,
        endpoint="http://127.0.0.1:9401",
        capabilities=["classification"],
    )


def _agent_metrics():
    return {
        "gpu_metrics_available": False,
        "cpu_usage": 10,
        "memory_usage": 20,
        "collected_at": datetime.now(timezone.utc).isoformat(),
    }


def _agent_execution_registry(handler, *, health_check=None):
    """Build the verified handler configuration required for execution mode."""

    registry = HandlerRegistry((
        HandlerSpec(
            TaskType.CLASSIFICATION,
            ("classification",),
            handler,
            health_check=health_check,
        ),
    ))
    policy = CapabilityPolicy({TaskType.CLASSIFICATION: ("classification",)})

    return registry, policy


@pytest.mark.parametrize(
    ("success", "task_status", "attempt_status"),
    [(True, TaskStatus.COMPLETED, AttemptStatus.COMPLETED),
     (False, TaskStatus.FAILED, AttemptStatus.FAILED)],
)
def test_agent_execution_uses_real_http_and_keeps_heartbeat_during_graceful_drain(
    success, task_status, attempt_status,
):
    identity = _agent_identity()
    secret = generate_node_secret()
    app = create_app(node_secrets={identity.node_id: secret}, execution_tick_interval=3600)
    requests = []
    grants = []
    recorded = Lock()
    heartbeat_received = Event()
    job_scheduled = Event()
    executor_started = Event()
    heartbeat_during_execution = Event()
    finish_execution = Event()
    private_input = {"items": ["blocked-executor-http-input", 2]}

    with TestClient(app) as http:
        def heartbeat_post(path, body):
            with recorded:
                requests.append(path)
            response = http.post(path, json=body)
            if path == _AGENT_HEARTBEAT_PATH and response.status_code == 200:
                if executor_started.is_set() and not finish_execution.is_set():
                    heartbeat_during_execution.set()
                heartbeat_received.set()
            return response.status_code, response.json()

        class Transport:
            def request(self, path, body, *, max_response_bytes):
                # Registration and a verified heartbeat precede all execution calls.
                assert heartbeat_received.is_set()
                if path == POLL_PATH:
                    assert job_scheduled.wait(_AGENT_WAIT_SECONDS)
                with recorded:
                    requests.append(path)
                response = http.post(path, content=body, headers={"Content-Type": "application/json"})
                assert len(response.content) <= max_response_bytes
                return HttpResponse(response.status_code, response.content)

        def handler(grant):
            grants.append(grant)
            executor_started.set()
            assert finish_execution.wait(_AGENT_WAIT_SECONDS)
            return ExecutionOutcome(
                success=success,
                output={"count": len(grant.request.payload["items"])} if success else None,
            )

        registry, capability_policy = _agent_execution_registry(handler)

        agent = WorkerAgent(
            identity, secret, heartbeat_post, _agent_metrics,
            interval=0.1,
            handler_registry=registry,
            capability_policy=capability_policy,
            execution_transport=Transport(),
            execution_config=WorkerExecutionConfig(poll_interval=0.05),
        )

        with ThreadPoolExecutor(max_workers=1) as supervisor:
            agent_future = supervisor.submit(agent.run_forever)
            try:
                assert heartbeat_received.wait(_AGENT_WAIT_SECONDS)
                nodes = app.state.node_registry
                node = nodes.get(identity.node_id, refresh_runtime=False)
                assert node.runtime.status is RuntimeStatus.ONLINE
                assert node.trust.status is TrustStatus.PENDING
                nodes.approve_node(
                    identity.node_id,
                    expected_version=node.trust.version,
                    approved_by="loop-smoke-admin",
                    allowed_data_classes=[DataClassification.PUBLIC],
                    expires_at=datetime.now(timezone.utc) + timedelta(hours=1),
                )
                task = app.state.task_service.submit_task(TaskRequest(
                    task_type=TaskType.CLASSIFICATION,
                    required_capabilities=["classification"],
                    payload=private_input,
                ))
                dispatcher = app.state.execution_dispatcher
                assert dispatcher.schedule_next().task_id == task.task_id
                job_scheduled.set()
                assert executor_started.wait(_AGENT_WAIT_SECONDS)
                running = dispatcher.get_execution_snapshot(task.task_id)
                assert running.task.status is TaskStatus.RUNNING
                assert running.attempt.status is AttemptStatus.RUNNING
                assert grants[0].request.payload == private_input
                agent.request_stop()
                assert heartbeat_during_execution.wait(_AGENT_WAIT_SECONDS)
                assert not agent_future.done()
            finally:
                agent.request_stop()
                job_scheduled.set()
                finish_execution.set()
            agent_future.result(timeout=_AGENT_WAIT_SECONDS)

        assert len(grants) == 1
        accepted = dispatcher.get_execution_snapshot(task.task_id)
        assert accepted.task.status is task_status
        assert accepted.attempt.status is attempt_status
        assert accepted.attempt.attempt_id == running.attempt.attempt_id
        assert accepted.task.task_version == running.task.task_version + 1
        assert accepted.task.result.output == ({"count": 2} if success else None)
        assert agent.execution_loop.last_receipt == accepted.receipt
        assert accepted.receipt.status is task_status
        current = nodes.get(identity.node_id, refresh_runtime=False)
        assert current.trust.status is TrustStatus.TRUSTED
        assert current.runtime.status is RuntimeStatus.ONLINE
        with recorded:
            assert requests.index(_AGENT_REGISTER_PATH) < requests.index(_AGENT_HEARTBEAT_PATH)
            assert requests.index(_AGENT_HEARTBEAT_PATH) < requests.index(CHALLENGE_PATH)
            assert requests.index(POLL_PATH) < requests.index(START_PATH) < requests.index(RESULT_PATH)
            assert requests.count(_AGENT_REGISTER_PATH) == requests.count(START_PATH) == requests.count(RESULT_PATH) == 1
        assert not {"worker-heartbeat", "worker-execution"}.intersection(
            thread.name for thread in running_threads()
        )


@pytest.mark.parametrize("mismatched_identity", [False, True])
def test_agent_execution_never_polls_if_registration_or_heartbeat_identity_fails(monkeypatch, mismatched_identity):
    identity = _agent_identity()
    secret = generate_node_secret()
    app = create_app(node_secrets={identity.node_id: secret})
    execution_calls = []
    with TestClient(app) as http:
        def post(path, body):
            response = http.post(path, json=body)
            return response.status_code, response.json()

        if mismatched_identity:
            original = WorkerAgent(identity, secret, post, _agent_metrics)
            original.step()
            identity = identity.model_copy(update={"name": "Different local configuration"})
            expected_error = IdentityMismatch
        else:
            secret = generate_node_secret()
            expected_error = HTTPStatusError

        class Transport:
            def request(self, path, body, **kwargs):
                execution_calls.append(path)
                raise AssertionError("Unsafe execution request")

        def handler(grant):
            raise AssertionError("Unsafe execution")

        registry, capability_policy = _agent_execution_registry(handler)

        agent = WorkerAgent(
            identity, secret, post, _agent_metrics,
            handler_registry=registry,
            capability_policy=capability_policy,
            execution_transport=Transport(),
        )
        authorization_losses = []
        request_stop = agent.execution_loop.request_stop

        def observe_stop(*, authorization_lost=False):
            authorization_losses.append(authorization_lost)
            request_stop(authorization_lost=authorization_lost)

        monkeypatch.setattr(agent.execution_loop, "request_stop", observe_stop)

        with pytest.raises(expected_error) as error:
            agent.run_forever()

        if not mismatched_identity:
            assert error.value.status == 401
        assert execution_calls == []
        assert agent.registered is False
        assert True in authorization_losses


@pytest.mark.parametrize("reject_count", [1, 2])
def test_agent_bounds_managed_heartbeat_auth_reconnect(monkeypatch, reject_count):
    identity = _agent_identity()
    secret = generate_node_secret()
    app = create_app(node_secrets={identity.node_id: secret})
    heartbeat_received = Event()
    registration_calls = []
    execution_calls = []
    rejected = 0
    with TestClient(app) as http:
        def post(path, body):
            nonlocal rejected
            if path == _AGENT_REGISTER_PATH:
                registration_calls.append(path)
            if path == "/api/v1/runtime/challenge" and rejected < reject_count:
                rejected += 1
                return 401, {}
            response = http.post(path, json=body)
            if path == _AGENT_HEARTBEAT_PATH and response.status_code == 200:
                heartbeat_received.set()
            return response.status_code, response.json()

        class Transport:
            def request(self, path, body, **kwargs):
                assert heartbeat_received.is_set()
                execution_calls.append(path)
                if path == POLL_PATH:
                    agent.request_stop()
                response = http.post(path, content=body, headers={"Content-Type": "application/json"})
                return HttpResponse(response.status_code, response.content)

        def handler(grant):
            raise AssertionError("Unexpected execution for an idle worker")

        registry, capability_policy = _agent_execution_registry(handler)

        agent = WorkerAgent(
            identity, secret, post, _agent_metrics,
            handler_registry=registry,
            capability_policy=capability_policy,
            execution_transport=Transport(),
            execution_config=WorkerExecutionConfig(poll_interval=0.05),
        )

        def pause(_delay):
            if heartbeat_received.is_set():
                agent._heartbeat_stop.wait(_AGENT_WAIT_SECONDS)

        monkeypatch.setattr(agent, "_heartbeat_pause", pause)
        if reject_count == 1:
            agent.run_forever()
            assert execution_calls == [CHALLENGE_PATH, POLL_PATH]
        else:
            with pytest.raises(HTTPStatusError) as error:
                agent.run_forever()
            assert error.value.status == 401
            assert execution_calls == []
        assert rejected == reject_count
        assert len(registration_calls) == 2


def test_agent_malformed_heartbeat_challenge_fails_closed():
    identity = _agent_identity()
    secret = generate_node_secret()
    app = create_app(node_secrets={identity.node_id: secret})
    execution_calls = []
    with TestClient(app) as http:
        def post(path, body):
            if path == "/api/v1/runtime/challenge":
                return 200, {"node_id": "foreign-worker", "purpose": "heartbeat", "nonce": "0" * 64}
            response = http.post(path, json=body)
            return response.status_code, response.json()

        class Transport:
            def request(self, path, body, **kwargs):
                execution_calls.append(path)
                raise AssertionError("Unsafe execution request")

        def handler(grant):
            raise AssertionError("Unsafe execution")

        registry, capability_policy = _agent_execution_registry(handler)

        agent = WorkerAgent(
            identity, secret, post, _agent_metrics,
            handler_registry=registry,
            capability_policy=capability_policy,
            execution_transport=Transport(),
        )
        with pytest.raises(WorkerProtocolError, match="Invalid heartbeat challenge"):
            agent.run_forever()
        assert execution_calls == []


def test_agent_uses_execution_only_with_a_policy_and_registry_bound_executor():
    identity = _agent_identity()
    secret = generate_node_secret()
    agent = WorkerAgent(identity, secret, lambda path, body: None, _agent_metrics)
    assert agent.execution_loop is None

    with pytest.raises(ValueError, match="explicit executor"):
        WorkerAgent(identity, secret, lambda path, body: None, _agent_metrics, execution_transport=object())
    with pytest.raises(ValueError, match="HandlerExecutor"):
        WorkerAgent(
            identity, secret, lambda path, body: None, _agent_metrics,
            executor=object(),
            capability_policy=CapabilityPolicy({}),
            execution_transport=object(),
        )
