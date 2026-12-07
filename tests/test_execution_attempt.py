from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from threading import Barrier
from unittest.mock import Mock
from uuid import uuid4

import pytest
from pydantic import ValidationError

from backend.models.execution import (
    AttemptStatus,
    ExecutionAttempt,
    ExecutionOffer,
    ExecutionRequest,
    ExecutionResponse,
    ResultReceipt,
)
from backend.models.task import TaskRequest, TaskStatus, TaskType
from backend.services.attempt_registry import (
    AttemptConflict,
    AttemptExpired,
    AttemptNotFound,
    AttemptRegistry,
    ResultConflict,
)


CREATED = datetime(2026, 1, 1, tzinfo=timezone.utc)
STARTED = CREATED + timedelta(seconds=1)
ACCEPTED = CREATED + timedelta(seconds=2)
DEADLINE = CREATED + timedelta(seconds=3)
DIGEST = "a" * 64


def make_attempt(registry, **changes):
    data = {
        "task_id": "task-a",
        "worker_id": "worker-a",
        "selected_trust_version": 1,
        "controller_epoch": registry.controller_epoch,
        "created_at": CREATED,
        "expires_at": DEADLINE,
    }
    data.update(changes)
    return ExecutionAttempt(**data)


def make_receipt(attempt, **changes):
    data = {
        "attempt_id": attempt.attempt_id,
        "task_id": attempt.task_id,
        "worker_id": attempt.worker_id,
        "controller_epoch": attempt.controller_epoch,
        "status": TaskStatus.COMPLETED,
        "task_version": 4,
        "result_digest": DIGEST,
        "accepted_at": ACCEPTED,
    }
    data.update(changes)
    return ResultReceipt(**data)


def prepare_running_attempt(registry):
    offered = registry.create_attempt(make_attempt(registry))
    return registry.start_attempt(offered.attempt_id, STARTED)


@pytest.mark.parametrize(
    "changes",
    [
        {"unexpected": "value"},
        {"created_at": CREATED.replace(tzinfo=None)},
        {"expires_at": CREATED},
        {"selected_trust_version": -1},
        {"status": AttemptStatus.RUNNING},
        {"status": AttemptStatus.COMPLETED, "started_at": STARTED, "finished_at": ACCEPTED},
        {"status": AttemptStatus.EXPIRED, "finished_at": ACCEPTED},
    ],
)
def test_attempt_validates_its_metadata_and_status(changes):
    with pytest.raises(ValidationError):
        make_attempt(AttemptRegistry(), **changes)


def test_timestamps_are_utc_and_attempts_are_frozen():
    offset = timezone(timedelta(hours=8))
    attempt = make_attempt(AttemptRegistry(), created_at=CREATED.astimezone(offset))

    assert attempt.created_at.isoformat() == CREATED.isoformat()
    with pytest.raises(ValidationError):
        attempt.status = AttemptStatus.RUNNING


def test_offer_contains_binding_without_payload_and_request_repr_hides_payload():
    attempt = make_attempt(AttemptRegistry())
    offer = ExecutionOffer.from_attempt(attempt)
    request = TaskRequest(
        task_id=attempt.task_id,
        task_type=TaskType.CLASSIFICATION,
        payload={"text": "private-example-input"},
    )
    grant = ExecutionRequest(offer=offer, request=request)

    assert offer.attempt_id == attempt.attempt_id
    assert offer.selected_trust_version == attempt.selected_trust_version
    assert "payload" not in offer.model_dump()
    assert grant.request.payload == request.payload
    assert "private-example-input" not in repr(grant)

    request.task_id = "another-task"
    with pytest.raises(ValidationError):
        ExecutionRequest(offer=offer, request=request)


@pytest.mark.parametrize(
    "changes",
    [
        {"success": "true"},
        {"success": False},
        {"error_code": "failure"},
        {"latency_ms": -1},
        {"latency_ms": float("inf")},
        {"output": {"invalid": float("nan")}},
        {"node_id": "worker-a"},
    ],
)
def test_response_rejects_inconsistent_or_unknown_fields(changes):
    data = {"attempt_id": uuid4(), "task_id": "task-a", "controller_epoch": uuid4(), "success": True}
    data.update(changes)
    with pytest.raises(ValidationError):
        ExecutionResponse(**data)


def test_response_digest_is_canonical_and_repr_hides_result_content():
    data = {"attempt_id": uuid4(), "task_id": "task-a", "controller_epoch": uuid4(), "success": True}
    first = ExecutionResponse(**data, output={"a": "private-example-result", "b": [1, 2]})
    reordered = ExecutionResponse(**data, output={"b": [1, 2], "a": "private-example-result"})
    changed = ExecutionResponse(**data, output={"b": [2, 1], "a": "private-example-result"})

    assert first.result_digest() == reordered.result_digest()
    assert first.result_digest() != changed.result_digest()
    assert "private-example-result" not in repr(first)


@pytest.mark.parametrize("changes", [{"status": TaskStatus.RUNNING}, {"accepted_at": ACCEPTED.replace(tzinfo=None)}])
def test_receipt_requires_accepted_terminal_status_and_aware_time(changes):
    with pytest.raises(ValidationError):
        make_receipt(make_attempt(AttemptRegistry()), **changes)


def test_registry_returns_detached_snapshots():
    registry = AttemptRegistry()
    original = make_attempt(registry)

    created = registry.create_attempt(original)

    assert created == original == registry.get_attempt(original.attempt_id)
    assert created is not original
    assert registry.get_attempt(original.attempt_id) is not created
    assert registry.get_for_task(original.task_id) == created
    assert registry.get_for_task(original.task_id) is not created
    assert registry.get_for_task("missing") is None
    with pytest.raises(AttemptNotFound):
        registry.get_attempt(uuid4())


def test_registry_rejects_duplicate_id_and_stale_epoch():
    registry = AttemptRegistry()
    original = registry.create_attempt(make_attempt(registry))

    with pytest.raises(AttemptConflict):
        registry.create_attempt(make_attempt(registry, task_id="different-task", attempt_id=original.attempt_id))
    with pytest.raises(AttemptConflict):
        AttemptRegistry().create_attempt(original)


def test_cancelled_attempt_is_terminal_and_its_id_is_never_reused():
    registry = AttemptRegistry()
    original = registry.create_attempt(make_attempt(registry))
    cancelled = registry.close_attempt(original.attempt_id, AttemptStatus.CANCELLED, STARTED)

    assert cancelled.finished_at == STARTED
    assert cancelled.started_at is None
    with pytest.raises(AttemptConflict):
        registry.start_attempt(original.attempt_id, STARTED)
    with pytest.raises(AttemptConflict):
        registry.create_attempt(original)
    assert registry.get_for_task(original.task_id) == cancelled


def test_only_one_simultaneous_create_can_offer_an_attempt_for_one_task():
    registry = AttemptRegistry()
    barrier = Barrier(2)

    def create(attempt):
        barrier.wait(timeout=5)
        try:
            return registry.create_attempt(attempt)
        except AttemptConflict:
            return None

    with ThreadPoolExecutor(max_workers=2) as pool:
        futures = [pool.submit(create, make_attempt(registry)) for _ in range(2)]
        outcomes = [future.result(timeout=5) for future in futures]

    winners = [outcome for outcome in outcomes if outcome is not None]
    assert len(winners) == 1
    assert registry.get_for_task(winners[0].task_id) == winners[0]


def test_expiration_is_explicit_and_includes_the_deadline():
    registry = AttemptRegistry()
    attempt = registry.create_attempt(make_attempt(registry))

    assert registry.list_expired(STARTED) == []
    with pytest.raises(AttemptConflict):
        registry.close_attempt(attempt.attempt_id, AttemptStatus.EXPIRED, STARTED)
    with pytest.raises(AttemptExpired):
        registry.start_attempt(attempt.attempt_id, DEADLINE)
    assert registry.list_expired(DEADLINE) == [attempt]
    assert registry.get_for_task(attempt.task_id).status == AttemptStatus.OFFERED

    expired = registry.close_attempt(attempt.attempt_id, AttemptStatus.EXPIRED, DEADLINE)

    assert expired.finished_at == DEADLINE
    assert expired.status == AttemptStatus.EXPIRED
    assert registry.list_expired(DEADLINE) == []


def test_expiration_index_tracks_offered_and_running_in_publication_order():
    registry = AttemptRegistry()
    first = registry.create_attempt(make_attempt(registry, task_id="task-first"))
    second = registry.create_attempt(make_attempt(registry, task_id="task-second"))
    third = registry.create_attempt(make_attempt(registry, task_id="task-third"))
    running = registry.start_attempt(first.attempt_id, STARTED)
    registry.close_attempt(second.attempt_id, AttemptStatus.CANCELLED, ACCEPTED)

    assert list(registry._active_attempt_ids) == [running.attempt_id, third.attempt_id]
    assert registry.list_expired(DEADLINE - timedelta(microseconds=1)) == []
    assert registry.list_expired(DEADLINE) == [running, third]


def test_worker_offer_index_returns_detached_attempts_in_publication_order():
    registry = AttemptRegistry()
    first = registry.create_attempt(make_attempt(registry, task_id="task-z"))
    other = registry.create_attempt(make_attempt(registry, task_id="task-b", worker_id="worker-b"))
    last = registry.create_attempt(make_attempt(registry, task_id="task-a"))

    offers = registry.list_offers_for_worker("worker-a")
    assert offers == [first, last]
    assert offers[0] is not registry.list_offers_for_worker("worker-a")[0]
    assert registry.list_offers_for_worker("worker-b") == [other]
    assert registry.list_offers_for_worker("missing-worker") == []
    offers.clear()
    assert registry.list_offers_for_worker("worker-a") == [first, last]


@pytest.mark.parametrize("status", [TaskStatus.COMPLETED, TaskStatus.FAILED])
def test_terminal_result_leaves_expiration_index_and_retains_receipt(status):
    registry = AttemptRegistry()
    running = prepare_running_attempt(registry)
    receipt = make_receipt(running, status=status)

    registry.finalize_result(receipt)

    assert running.attempt_id not in registry._active_attempt_ids
    assert registry.list_expired(DEADLINE) == []
    assert registry.get_attempt(running.attempt_id).status == AttemptStatus(status.value)
    assert registry.get_receipt(running.attempt_id) == receipt


@pytest.mark.parametrize("status", [TaskStatus.COMPLETED, TaskStatus.FAILED])
def test_start_retires_only_its_offer_and_terminal_result_keeps_history(status):
    registry = AttemptRegistry()
    offered = registry.create_attempt(make_attempt(registry))
    other = registry.create_attempt(make_attempt(registry, task_id="task-b"))

    running = registry.start_attempt(offered.attempt_id, STARTED)
    assert registry.list_offers_for_worker(offered.worker_id) == [other]
    assert registry.get_attempt(offered.attempt_id) == running

    receipt = make_receipt(running, status=status)
    registry.finalize_result(receipt)
    assert registry.list_offers_for_worker(offered.worker_id) == [other]
    assert registry.get_attempt(offered.attempt_id).status == AttemptStatus(status.value)
    assert registry.get_receipt(offered.attempt_id) == receipt


@pytest.mark.parametrize(
    ("status", "closed_at"),
    [(AttemptStatus.CANCELLED, ACCEPTED), (AttemptStatus.EXPIRED, DEADLINE)],
)
def test_closed_attempt_leaves_expiration_index_and_retains_history(status, closed_at):
    registry = AttemptRegistry()
    running = prepare_running_attempt(registry)
    closed = registry.close_attempt(running.attempt_id, status, closed_at)

    assert running.attempt_id not in registry._active_attempt_ids
    assert registry.list_expired(DEADLINE) == []
    assert registry.get_attempt(running.attempt_id) == closed
    assert registry.get_for_task(running.task_id) == closed


@pytest.mark.parametrize(
    ("status", "closed_at"),
    [(AttemptStatus.CANCELLED, ACCEPTED), (AttemptStatus.EXPIRED, DEADLINE)],
)
def test_closing_last_offer_retires_worker_index_and_retains_attempt(status, closed_at):
    registry = AttemptRegistry()
    offered = registry.create_attempt(make_attempt(registry))

    closed = registry.close_attempt(offered.attempt_id, status, closed_at)

    assert registry.list_offers_for_worker(offered.worker_id) == []
    assert offered.worker_id not in registry._offered_by_worker
    assert registry.get_for_task(offered.task_id) == closed
    assert registry.get_attempt(offered.attempt_id) == closed


def test_finalization_publishes_the_receipt_once_and_rejects_conflicting_results():
    registry = AttemptRegistry()
    attempt = prepare_running_attempt(registry)
    receipt = make_receipt(attempt)
    commit = Mock()

    assert registry.finalize_result(receipt, commit=commit) == receipt
    late_retry = make_receipt(attempt, accepted_at=DEADLINE, task_version=5)
    assert registry.finalize_result(late_retry, commit=commit) == receipt
    with pytest.raises(ResultConflict):
        registry.finalize_result(make_receipt(attempt, result_digest="b" * 64), commit=commit)

    commit.assert_called_once_with()
    assert registry.get_attempt(attempt.attempt_id).result_digest == DIGEST
    assert registry.get_attempt(attempt.attempt_id).status == AttemptStatus.COMPLETED
    assert registry.get_receipt(attempt.attempt_id) == receipt
    assert registry.get_receipt(attempt.attempt_id) is not receipt


@pytest.mark.parametrize("changes", [{"worker_id": "other-worker"}, {"task_id": "other-task"}, {"controller_epoch": uuid4()}])
def test_invalid_receipt_binding_cannot_trigger_commit(changes):
    registry = AttemptRegistry()
    attempt = prepare_running_attempt(registry)
    commit = Mock()

    with pytest.raises(AttemptConflict):
        registry.finalize_result(make_receipt(attempt, **changes), commit=commit)

    commit.assert_not_called()
    assert registry.get_attempt(attempt.attempt_id) == attempt
    assert registry.get_receipt(attempt.attempt_id) is None


def test_finalization_at_deadline_is_rejected():
    registry = AttemptRegistry()
    attempt = prepare_running_attempt(registry)
    commit = Mock()

    with pytest.raises(AttemptExpired):
        registry.finalize_result(make_receipt(attempt, accepted_at=DEADLINE), commit=commit)

    commit.assert_not_called()
    assert registry.list_expired(DEADLINE) == [attempt]
    assert registry.get_receipt(attempt.attempt_id) is None


def test_failed_task_commit_does_not_publish_attempt_or_result():
    registry = AttemptRegistry()
    offered = make_attempt(registry)
    commit = Mock(side_effect=RuntimeError("simulated task conflict"))

    with pytest.raises(RuntimeError, match="simulated task conflict"):
        registry.create_attempt(offered, commit=commit)
    assert registry.get_for_task(offered.task_id) is None
    assert registry.list_expired(DEADLINE) == []
    assert registry.list_offers_for_worker(offered.worker_id) == []
    assert offered.worker_id not in registry._offered_by_worker

    registry.create_attempt(offered)
    with pytest.raises(RuntimeError, match="simulated task conflict"):
        registry.start_attempt(offered.attempt_id, STARTED, commit=commit)
    with pytest.raises(RuntimeError, match="simulated task conflict"):
        registry.close_attempt(offered.attempt_id, AttemptStatus.CANCELLED, ACCEPTED, commit=commit)
    assert registry.get_attempt(offered.attempt_id) == offered
    assert registry.list_expired(DEADLINE) == [offered]
    assert registry.list_offers_for_worker(offered.worker_id) == [offered]

    running = registry.start_attempt(offered.attempt_id, STARTED)
    with pytest.raises(RuntimeError, match="simulated task conflict"):
        registry.finalize_result(make_receipt(running), commit=commit)
    with pytest.raises(RuntimeError, match="simulated task conflict"):
        registry.close_attempt(running.attempt_id, AttemptStatus.CANCELLED, ACCEPTED, commit=commit)
    assert registry.get_attempt(offered.attempt_id) == running
    assert registry.get_receipt(offered.attempt_id) is None
    assert registry.list_expired(DEADLINE) == [running]
    assert registry.list_offers_for_worker(offered.worker_id) == []
