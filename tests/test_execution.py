from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from threading import Barrier, Event
from uuid import uuid4

import pytest

from backend.models.execution import AttemptStatus, ExecutionResponse, ResultReceipt
from backend.models.identity import NodeIdentity, NodeType
from backend.models.runtime_state import ResourceSnapshot
from backend.models.task import TaskRequest, TaskStatus, TaskType
from backend.models.trust_state import DataClassification, TrustStatus
from backend.nodes.registry import NodeRegistry
from backend.scheduler.engine import SchedulerEngine
from backend.scheduler.router import SchedulerRouter
from backend.scheduler.scorer import SchedulerScorer
from backend.services.attempt_registry import (
    AttemptExpired,
    AttemptNotFound,
    AttemptRegistry,
    ResultConflict,
)
from backend.services.execution import ExecutionDenied, ExecutionDispatcher
from backend.tasks.registry import TaskExecutionOwned, TaskRegistry, TaskVersionConflict
from backend.tasks.service import TaskService
from backend.tasks.task_queue import TaskQueue


WORKER_ID = "worker-primary"
ATTEMPT_TTL = timedelta(minutes=5)
CONCURRENCY_TIMEOUT = 5


@dataclass
class Clock:
    now: datetime

    def __call__(self):
        return self.now


@dataclass
class ExecutionHarness:
    tasks: TaskService
    nodes: NodeRegistry
    attempts: AttemptRegistry
    scheduler: SchedulerEngine
    dispatcher: ExecutionDispatcher
    clock: Clock
    registry: TaskRegistry

    def register_worker(self, worker_id=WORKER_ID, *, approved=True, online=True, cpu_usage=12):
        node = self.nodes.register(
            NodeIdentity(
                node_id=worker_id,
                name="Test Worker",
                node_type=NodeType.EDGE_WORKER,
                endpoint="http://127.0.0.1:9001",
                capabilities=["classification"],
            )
        )
        if approved:
            node = self.nodes.approve_node(
                worker_id,
                expected_version=node.trust.version,
                approved_by="test-admin",
                allowed_data_classes=[DataClassification.INTERNAL],
                expires_at=self.clock.now + timedelta(hours=1),
            )
        if online:
            node = self.nodes.update_runtime(
                worker_id,
                ResourceSnapshot(
                    gpu_metrics_available=False,
                    cpu_usage=cpu_usage,
                    memory_usage=18,
                    latency_ms=12,
                    collected_at=self.clock.now,
                ),
            )
        return node

    def enqueue(self):
        return self.tasks.submit_task(
            TaskRequest(
                task_type=TaskType.CLASSIFICATION,
                data_class=DataClassification.INTERNAL,
                required_capabilities=["classification"],
                payload={"items": ["sample"]},
            )
        )

    def scheduled_offer(self):
        self.register_worker()
        task = self.enqueue()
        scheduled = self.dispatcher.schedule_next()
        assert scheduled.task_id == task.task_id
        assert scheduled.status is TaskStatus.SCHEDULED
        offer = self.dispatcher.get_offer(task.task_id)
        assert offer is not None
        return scheduled, offer

    def started(self):
        scheduled, offer = self.scheduled_offer()
        self.dispatcher.start(offer.task_id, offer.attempt_id, offer.worker_id)
        return self.tasks.get_task(scheduled.task_id), offer


@pytest.fixture
def harness():
    clock = Clock(datetime.now(timezone.utc))
    registry = TaskRegistry()
    tasks = TaskService(registry, TaskQueue())
    nodes = NodeRegistry(clock=lambda: 0.0)
    attempts = AttemptRegistry()
    scheduler = SchedulerEngine()
    dispatcher = ExecutionDispatcher(
        tasks, nodes, scheduler, SchedulerScorer(), SchedulerRouter(), attempts, clock,
        attempt_ttl=ATTEMPT_TTL,
    )
    return ExecutionHarness(tasks, nodes, attempts, scheduler, dispatcher, clock, registry)


def response_for(offer, **changes):
    data = {
        "task_id": offer.task_id,
        "attempt_id": offer.attempt_id,
        "controller_epoch": offer.controller_epoch,
        "success": True,
    }
    data.update(changes)
    return ExecutionResponse(**data)


def start(harness, offer, worker_id=WORKER_ID):
    return harness.dispatcher.start(offer.task_id, offer.attempt_id, worker_id)


def race(*calls, expected_errors=()):
    barrier = Barrier(len(calls))

    def run(call):
        barrier.wait(timeout=5)
        try:
            return call()
        except expected_errors as error:
            return error

    with ThreadPoolExecutor(max_workers=len(calls)) as pool:
        futures = [pool.submit(run, call) for call in calls]
        return [future.result(timeout=5) for future in futures]


def test_schedule_uses_scheduler_and_preserves_selected_trust_version(harness, monkeypatch):
    preferred = harness.register_worker()
    harness.register_worker("worker-lower-score", cpu_usage=65)
    queued = harness.enqueue()
    evaluate = harness.scheduler.evaluate

    def observe_filtering(nodes, request, *, now):
        claimed = harness.tasks.get_task(request.task_id)
        assert claimed.status is TaskStatus.FILTERING
        assert claimed.task_version == queued.task_version + 1
        return evaluate(nodes, request, now=now)

    monkeypatch.setattr(harness.scheduler, "evaluate", observe_filtering)
    scheduled = harness.dispatcher.schedule_next()
    offer = harness.dispatcher.get_offer(queued.task_id)
    attempt = harness.attempts.get_for_task(queued.task_id)

    assert queued.status is TaskStatus.QUEUED
    assert scheduled.status is TaskStatus.SCHEDULED
    assert scheduled.task_version == queued.task_version + 2
    assert scheduled.selected_node_id == offer.worker_id == WORKER_ID
    assert scheduled.selected_trust_version == offer.selected_trust_version == preferred.trust.version
    assert offer.attempt_id == attempt.attempt_id
    assert attempt.status is AttemptStatus.OFFERED
    assert "payload" not in offer.model_dump()
    assert "request" not in offer.model_dump()
    scheduled.request.payload["items"].append("mutated snapshot")
    assert harness.tasks.get_task(queued.task_id).request.payload == {"items": ["sample"]}
    assert harness.dispatcher.schedule_next() is None


@pytest.mark.parametrize(
    ("approved", "online"),
    [(False, True), (True, False), (None, None)],
    ids=["trust-rejection", "runtime-rejection", "empty-registry"],
)
def test_schedule_rejects_without_an_eligible_candidate(harness, approved, online):
    if approved is not None:
        harness.register_worker(approved=approved, online=online)
    queued = harness.enqueue()

    rejected = harness.dispatcher.schedule_next()

    assert rejected.status is TaskStatus.REJECTED
    assert rejected.error_code == "no_candidates"
    assert rejected.task_version == queued.task_version + 2
    assert rejected.selected_node_id is None
    assert harness.dispatcher.get_offer(queued.task_id) is None
    assert harness.attempts.get_for_task(queued.task_id) is None


def test_scheduler_exception_seals_the_claimed_task(harness, monkeypatch):
    queued = harness.enqueue()

    def fail(*args, **kwargs):
        raise RuntimeError("scheduler unavailable")

    monkeypatch.setattr(harness.scheduler, "evaluate", fail)
    with pytest.raises(RuntimeError, match="scheduler unavailable"):
        harness.dispatcher.schedule_next()

    task = harness.tasks.get_task(queued.task_id)
    assert task.status is TaskStatus.FAILED
    assert task.error_code == "scheduler_failure"
    assert task.task_version == queued.task_version + 2
    assert harness.attempts.get_for_task(task.task_id) is None
    assert harness.dispatcher.schedule_next() is None


def test_start_grants_payload_once_and_detaches_it_from_task(harness):
    scheduled, offer = harness.scheduled_offer()

    grant = start(harness, offer)
    task = harness.tasks.get_task(scheduled.task_id)
    attempt = harness.attempts.get_attempt(offer.attempt_id)

    assert grant.offer == offer
    assert grant.request.payload == {"items": ["sample"]}
    assert task.status is TaskStatus.RUNNING
    assert task.task_version == scheduled.task_version + 1
    assert task.started_at.utcoffset() == timedelta(0)
    assert attempt.status is AttemptStatus.RUNNING
    assert attempt.started_at == harness.clock.now
    assert harness.dispatcher.get_offer(task.task_id) is None
    grant.request.payload["items"].append("locally changed")
    assert harness.tasks.get_task(task.task_id).request.payload == {"items": ["sample"]}
    with pytest.raises(ExecutionDenied, match="attempt_not_offered"):
        start(harness, offer)
    assert harness.tasks.get_task(task.task_id) == task


def test_start_rejects_another_worker(harness):
    scheduled, offer = harness.scheduled_offer()
    harness.register_worker("worker-other")

    with pytest.raises(ExecutionDenied, match="worker_mismatch"):
        start(harness, offer, "worker-other")

    assert harness.tasks.get_task(scheduled.task_id) == scheduled
    assert harness.attempts.get_attempt(offer.attempt_id).status is AttemptStatus.OFFERED


def test_start_rejects_revoked_trust(harness):
    scheduled, offer = harness.scheduled_offer()
    harness.nodes.revoke_node(
        offer.worker_id,
        expected_version=offer.selected_trust_version,
        revoked_by="test-admin",
        reason="Trust revoked for this test",
    )

    with pytest.raises(ExecutionDenied, match="trust_status_not_trusted"):
        start(harness, offer)

    assert harness.tasks.get_task(scheduled.task_id) == scheduled


def test_start_rejects_expired_trust_without_a_version_change(harness):
    node = harness.register_worker()
    harness.clock.now = node.trust.expires_at - timedelta(seconds=1)
    task = harness.enqueue()
    scheduled = harness.dispatcher.schedule_next()
    offer = harness.dispatcher.get_offer(task.task_id)
    harness.clock.now = node.trust.expires_at
    assert harness.clock.now < offer.expires_at
    assert harness.nodes.get(WORKER_ID).trust.version == offer.selected_trust_version

    with pytest.raises(ExecutionDenied, match="trust_expired"):
        start(harness, offer)

    assert harness.tasks.get_task(task.task_id) == scheduled


@pytest.mark.parametrize(
    ("field", "value", "denial"),
    [
        ("version", 50, "trust_version_changed"),
        ("allowed_data_classes", [DataClassification.PUBLIC], "data_class_not_authorized"),
    ],
)
def test_start_rechecks_current_trust_snapshot(harness, monkeypatch, field, value, denial):
    scheduled, offer = harness.scheduled_offer()
    get_node = harness.nodes.get

    def changed_snapshot(node_id, **kwargs):
        # Current TrustManager does not edit an approval in place.
        node = get_node(node_id, **kwargs)
        assert node.trust.status is TrustStatus.TRUSTED
        setattr(node.trust, field, value)
        return node

    monkeypatch.setattr(harness.nodes, "get", changed_snapshot)
    with pytest.raises(ExecutionDenied, match=denial):
        start(harness, offer)

    assert harness.tasks.get_task(scheduled.task_id) == scheduled
    assert harness.attempts.get_attempt(offer.attempt_id).status is AttemptStatus.OFFERED


def test_start_rejects_an_expired_attempt_and_fails_task(harness):
    scheduled, offer = harness.scheduled_offer()
    harness.clock.now = offer.expires_at

    with pytest.raises(AttemptExpired):
        start(harness, offer)

    task = harness.tasks.get_task(scheduled.task_id)
    assert task.status is TaskStatus.FAILED
    assert task.error_code == "execution_timeout"
    assert task.task_version == scheduled.task_version + 1
    assert harness.attempts.get_attempt(offer.attempt_id).status is AttemptStatus.EXPIRED
    assert harness.dispatcher.get_offer(task.task_id) is None
    assert harness.dispatcher.schedule_next() is None


@pytest.mark.parametrize("success", [True, False], ids=["completed", "failed"])
def test_submit_result_derives_controller_attribution(harness, success):
    running, offer = harness.started()
    response = response_for(
        offer,
        success=success,
        output={"labels": [1]} if success else None,
        error_code=None if success else "execution_failed",
        error_message=None if success else "worker detail",
        latency_ms=12,
    )

    receipt = harness.dispatcher.submit_result(WORKER_ID, response)
    finalized = harness.tasks.get_task(running.task_id)
    attempt = harness.attempts.get_attempt(offer.attempt_id)
    expected_status = TaskStatus.COMPLETED if success else TaskStatus.FAILED

    assert receipt.task_id == finalized.result.task_id == running.task_id
    assert receipt.worker_id == finalized.result.node_id == WORKER_ID
    assert receipt.status is finalized.status is finalized.result.status is expected_status
    assert receipt.task_version == finalized.task_version == running.task_version + 1
    assert receipt.attempt_id == offer.attempt_id
    assert receipt.controller_epoch == offer.controller_epoch
    assert receipt.accepted_at == finalized.result.created_at == harness.clock.now
    assert receipt.result_digest == attempt.result_digest == response.result_digest()
    assert attempt.status is (AttemptStatus.COMPLETED if success else AttemptStatus.FAILED)
    assert attempt.finished_at == receipt.accepted_at
    assert finalized.finished_at.utcoffset() == timedelta(0)
    assert finalized.result.success is success
    assert finalized.result.latency_ms == 12
    assert finalized.error_code == finalized.result.error_code == (
        None if success else "worker_execution_failed"
    )
    assert finalized.result.error_message is None
    assert finalized.result.output == response.output
    if not success:
        assert response.error_message not in repr(finalized)
        assert repr(response.error_code) not in repr(finalized)


def test_worker_revocation_after_grant_allows_the_bound_result(harness):
    running, offer = harness.started()
    revoked = harness.nodes.revoke_node(
        offer.worker_id,
        expected_version=offer.selected_trust_version,
        revoked_by="test-admin",
        reason="revoked after start",
    )
    assert revoked.trust.status is TrustStatus.REVOKED

    receipt = harness.dispatcher.submit_result(WORKER_ID, response_for(offer))

    assert receipt.status is TaskStatus.COMPLETED
    assert receipt.task_version == running.task_version + 1


@pytest.mark.parametrize(
    ("field", "value", "error", "reason"),
    [
        ("task_id", "another-task", ExecutionDenied, "task_mismatch"),
        ("worker_id", "worker-other", ExecutionDenied, "worker_mismatch"),
        ("attempt_id", uuid4(), AttemptNotFound, None),
        ("controller_epoch", uuid4(), ExecutionDenied, "controller_epoch_mismatch"),
    ],
)
def test_wrong_result_binding_cannot_change_task(harness, field, value, error, reason):
    running, offer = harness.started()
    worker_id = value if field == "worker_id" else WORKER_ID
    response = response_for(offer, **({field: value} if field != "worker_id" else {}))

    with pytest.raises(error, match=reason):
        harness.dispatcher.submit_result(worker_id, response)

    assert harness.tasks.get_task(running.task_id) == running
    assert harness.attempts.get_receipt(offer.attempt_id) is None


def test_submit_result_before_start_is_rejected(harness):
    scheduled, offer = harness.scheduled_offer()

    with pytest.raises(ExecutionDenied, match="attempt_not_running"):
        harness.dispatcher.submit_result(WORKER_ID, response_for(offer))

    assert harness.tasks.get_task(scheduled.task_id) == scheduled
    assert harness.attempts.get_receipt(offer.attempt_id) is None


def test_equivalent_result_retry_returns_original_receipt_and_conflict_preserves_result(harness):
    running, offer = harness.started()
    response = response_for(offer, output={"labels": [1], "version": 2})
    original = harness.dispatcher.submit_result(WORKER_ID, response)
    response.output["labels"].append(3)
    harness.clock.now = offer.expires_at + timedelta(seconds=1)

    identical = response_for(offer, output={"version": 2, "labels": [1]})
    assert harness.dispatcher.submit_result(WORKER_ID, identical) == original
    with pytest.raises(ResultConflict):
        harness.dispatcher.submit_result(WORKER_ID, response)
    with pytest.raises(ExecutionDenied, match="worker_mismatch"):
        harness.dispatcher.submit_result("worker-other", identical)

    finalized = harness.tasks.get_task(running.task_id)
    assert finalized.task_version == original.task_version
    assert finalized.result.output == {"labels": [1], "version": 2}


def test_cancelled_offer_cannot_grant_payload(harness):
    scheduled, offer = harness.scheduled_offer()

    cancelled = harness.dispatcher.cancel(scheduled.task_id, scheduled.task_version)

    assert cancelled.status is TaskStatus.CANCELLED
    assert harness.attempts.get_attempt(offer.attempt_id).status is AttemptStatus.CANCELLED
    assert harness.dispatcher.get_offer(offer.task_id) is None
    with pytest.raises(ExecutionDenied, match="attempt_not_offered"):
        start(harness, offer)


def test_late_result_after_cancellation_does_not_reopen_the_task(harness):
    running, offer = harness.started()
    cancelled = harness.dispatcher.cancel(running.task_id, running.task_version)

    with pytest.raises(ExecutionDenied, match="attempt_not_running"):
        harness.dispatcher.submit_result(WORKER_ID, response_for(offer))

    assert harness.tasks.get_task(running.task_id) == cancelled
    assert harness.attempts.get_receipt(offer.attempt_id) is None


def test_late_result_after_timeout_does_not_reopen_the_task(harness):
    running, offer = harness.started()
    harness.clock.now = offer.expires_at
    expired = harness.dispatcher.expire_attempts()
    assert [attempt.attempt_id for attempt in expired] == [offer.attempt_id]
    failed = harness.tasks.get_task(running.task_id)

    with pytest.raises(AttemptExpired):
        harness.dispatcher.submit_result(WORKER_ID, response_for(offer))

    assert failed.status is TaskStatus.FAILED
    assert failed.error_code == "execution_timeout"
    assert failed.task_version == running.task_version + 1
    assert harness.tasks.get_task(running.task_id) == failed
    assert harness.attempts.get_receipt(offer.attempt_id) is None


def test_concurrent_scheduling_claims_one_task_once(harness):
    harness.register_worker()
    task = harness.enqueue()
    schedule = harness.dispatcher.schedule_next

    snapshots = race(schedule, schedule)

    assert snapshots.count(None) == 1
    scheduled, = [snapshot for snapshot in snapshots if snapshot is not None]
    assert scheduled.task_id == task.task_id
    assert scheduled.status is TaskStatus.SCHEDULED
    assert scheduled.task_version == task.task_version + 2
    assert harness.attempts.get_for_task(task.task_id).status is AttemptStatus.OFFERED


def test_concurrent_starts_grant_payload_once(harness):
    scheduled, offer = harness.scheduled_offer()

    outcomes = race(
        lambda: start(harness, offer),
        lambda: start(harness, offer),
        expected_errors=(ExecutionDenied,),
    )

    denied, = [outcome for outcome in outcomes if isinstance(outcome, ExecutionDenied)]
    grant, = [outcome for outcome in outcomes if not isinstance(outcome, ExecutionDenied)]
    assert denied.reason_code == "attempt_not_offered"
    assert grant.request.payload == {"items": ["sample"]}
    assert harness.tasks.get_task(scheduled.task_id).task_version == scheduled.task_version + 1


def test_concurrent_start_and_cancel_share_one_version_boundary(harness):
    scheduled, offer = harness.scheduled_offer()

    grant, cancel = race(
        lambda: start(harness, offer),
        lambda: harness.dispatcher.cancel(scheduled.task_id, scheduled.task_version),
        expected_errors=(ExecutionDenied, TaskVersionConflict),
    )

    current = harness.tasks.get_task(scheduled.task_id)
    attempt = harness.attempts.get_attempt(offer.attempt_id)
    assert current.task_version == scheduled.task_version + 1
    if current.status is TaskStatus.CANCELLED:
        assert isinstance(grant, ExecutionDenied)
        assert cancel == current
        assert attempt.status is AttemptStatus.CANCELLED
    else:
        assert current.status is TaskStatus.RUNNING
        assert grant.request.payload == {"items": ["sample"]}
        assert isinstance(cancel, TaskVersionConflict)
        assert attempt.status is AttemptStatus.RUNNING


def test_concurrent_duplicate_results_share_one_receipt(harness):
    running, offer = harness.started()
    response = response_for(offer, output={"labels": [1]})

    def submit():
        return harness.dispatcher.submit_result(WORKER_ID, response)

    first, second = race(submit, submit)

    assert isinstance(first, ResultReceipt)
    assert first == second == harness.attempts.get_receipt(offer.attempt_id)
    current = harness.tasks.get_task(running.task_id)
    assert current.status is TaskStatus.COMPLETED
    assert current.task_version == running.task_version + 1


@pytest.mark.parametrize("due", [False, True], ids=["before-deadline", "at-deadline"])
def test_concurrent_expiry_and_result_respect_deadline(harness, due):
    running, offer = harness.started()
    harness.clock.now = offer.expires_at if due else offer.expires_at - timedelta(microseconds=1)
    response = response_for(offer)

    expired, receipt = race(
        harness.dispatcher.expire_attempts,
        lambda: harness.dispatcher.submit_result(WORKER_ID, response),
        expected_errors=(AttemptExpired,),
    )

    current = harness.tasks.get_task(running.task_id)
    attempt = harness.attempts.get_attempt(offer.attempt_id)
    assert current.task_version == running.task_version + 1
    if due:
        assert isinstance(receipt, AttemptExpired)
        assert expired in ([], [attempt])
        assert current.status is TaskStatus.FAILED
        assert current.error_code == "execution_timeout"
        assert attempt.status is AttemptStatus.EXPIRED
        assert harness.attempts.get_receipt(offer.attempt_id) is None
    else:
        assert isinstance(receipt, ResultReceipt)
        assert expired == []
        assert current.status is TaskStatus.COMPLETED
        assert attempt.status is AttemptStatus.COMPLETED
        assert harness.attempts.get_receipt(offer.attempt_id) == receipt


class ObservedLock:
    """Signal a confirmed wait on a real lock without relying on scheduling delays."""

    def __init__(self, lock):
        self.lock = lock
        self.waiting = Event()

    def __enter__(self):
        if not self.lock.acquire(blocking=False):
            self.waiting.set()
            assert self.lock.acquire(timeout=CONCURRENCY_TIMEOUT)
        return self

    def __exit__(self, *exc):
        self.lock.release()


def pause_after_task_commit(harness, monkeypatch, status):
    task_committed = Event()
    resume_attempt_publication = Event()
    transition = harness.tasks._transition_execution_task

    def paused_transition(task_id, expected_version, target_status, **changes):
        updated = transition(task_id, expected_version, target_status, **changes)
        if target_status is status:
            task_committed.set()
            assert resume_attempt_publication.wait(CONCURRENCY_TIMEOUT)
        return updated

    monkeypatch.setattr(harness.tasks, "_transition_execution_task", paused_transition)
    return task_committed, resume_attempt_publication


def ordered_execution_race(harness, monkeypatch, first_status, first, second):
    committed, resume = pause_after_task_commit(harness, monkeypatch, first_status)
    attempt_lock = ObservedLock(harness.attempts._lock)
    monkeypatch.setattr(harness.attempts, "_lock", attempt_lock)
    with ThreadPoolExecutor(max_workers=2) as workers:
        first_future = workers.submit(first)
        try:
            assert committed.wait(CONCURRENCY_TIMEOUT)
            second_future = workers.submit(second)
            assert attempt_lock.waiting.wait(CONCURRENCY_TIMEOUT)
        finally:
            resume.set()
    return first_future, second_future


def revoke_selected_worker(harness, offer):
    return harness.nodes.revoke_node(
        offer.worker_id,
        expected_version=offer.selected_trust_version,
        revoked_by="test-admin",
        reason="revoked during authorization",
    )


def test_revocation_finishes_before_start_enters_trust_gate(harness, monkeypatch):
    scheduled, offer = harness.scheduled_offer()
    at_gate = Event()
    enter_gate = Event()
    authorize_execution = harness.nodes.authorize_execution

    def paused_authorization(node_id, authorize):
        at_gate.set()
        assert enter_gate.wait(CONCURRENCY_TIMEOUT)
        return authorize_execution(node_id, authorize)

    monkeypatch.setattr(harness.nodes, "authorize_execution", paused_authorization)
    with ThreadPoolExecutor(max_workers=2) as workers:
        grant = workers.submit(start, harness, offer)
        try:
            assert at_gate.wait(CONCURRENCY_TIMEOUT)
            revocation = workers.submit(revoke_selected_worker, harness, offer)
            assert revocation.result(timeout=CONCURRENCY_TIMEOUT).trust.status is TrustStatus.REVOKED
        finally:
            enter_gate.set()
        with pytest.raises(ExecutionDenied, match="trust_status_not_trusted"):
            grant.result(timeout=CONCURRENCY_TIMEOUT)

    snapshot = harness.dispatcher.get_execution_snapshot(scheduled.task_id)
    assert snapshot.task == scheduled
    assert snapshot.attempt.status is AttemptStatus.OFFERED
    assert snapshot.receipt is None


def test_grant_publication_precedes_contending_revocation(harness, monkeypatch):
    scheduled, offer = harness.scheduled_offer()
    task_committed, resume = pause_after_task_commit(harness, monkeypatch, TaskStatus.RUNNING)
    node_lock = ObservedLock(harness.nodes._trust_locks[offer.worker_id])
    monkeypatch.setitem(harness.nodes._trust_locks, offer.worker_id, node_lock)
    attempt_published = Event()
    start_attempt = harness.attempts.start_attempt
    revoke = harness.nodes._trust_manager.revoke

    def observe_attempt_publication(*args, **kwargs):
        attempt = start_attempt(*args, **kwargs)
        assert attempt.status is AttemptStatus.RUNNING
        attempt_published.set()
        return attempt

    def revoke_after_publication(*args, **kwargs):
        assert attempt_published.is_set()
        return revoke(*args, **kwargs)

    monkeypatch.setattr(harness.attempts, "start_attempt", observe_attempt_publication)
    monkeypatch.setattr(harness.nodes._trust_manager, "revoke", revoke_after_publication)
    with ThreadPoolExecutor(max_workers=2) as workers:
        granting = workers.submit(start, harness, offer)
        try:
            assert task_committed.wait(CONCURRENCY_TIMEOUT)
            revoking = workers.submit(revoke_selected_worker, harness, offer)
            assert node_lock.waiting.wait(CONCURRENCY_TIMEOUT)
            assert harness.nodes.get(offer.worker_id).trust.status is TrustStatus.TRUSTED
        finally:
            resume.set()
        grant = granting.result(timeout=CONCURRENCY_TIMEOUT)
        revoked = revoking.result(timeout=CONCURRENCY_TIMEOUT)

    assert grant.request.payload == {"items": ["sample"]}
    assert revoked.trust.status is TrustStatus.REVOKED
    snapshot = harness.dispatcher.get_execution_snapshot(scheduled.task_id)
    assert snapshot.task.status is TaskStatus.RUNNING
    assert snapshot.attempt.status is AttemptStatus.RUNNING
    assert snapshot.task.task_version == scheduled.task_version + 1


@pytest.mark.parametrize("first_status", [TaskStatus.RUNNING, TaskStatus.CANCELLED])
def test_start_and_cancellation_preserve_each_winner_order(harness, monkeypatch, first_status):
    scheduled, offer = harness.scheduled_offer()

    def grant():
        return start(harness, offer)

    def cancel():
        return harness.dispatcher.cancel(scheduled.task_id, scheduled.task_version)

    if first_status is TaskStatus.RUNNING:
        first, second = ordered_execution_race(harness, monkeypatch, first_status, grant, cancel)
        assert first.result(timeout=CONCURRENCY_TIMEOUT).request.payload == {"items": ["sample"]}
        with pytest.raises(TaskVersionConflict):
            second.result(timeout=CONCURRENCY_TIMEOUT)
        expected_attempt = AttemptStatus.RUNNING
    else:
        first, second = ordered_execution_race(harness, monkeypatch, first_status, cancel, grant)
        assert first.result(timeout=CONCURRENCY_TIMEOUT).status is TaskStatus.CANCELLED
        with pytest.raises(ExecutionDenied, match="attempt_not_offered"):
            second.result(timeout=CONCURRENCY_TIMEOUT)
        expected_attempt = AttemptStatus.CANCELLED

    snapshot = harness.dispatcher.get_execution_snapshot(scheduled.task_id)
    assert snapshot.task.status is first_status
    assert snapshot.task.task_version == scheduled.task_version + 1
    assert snapshot.attempt.status is expected_attempt
    assert snapshot.receipt is None


@pytest.mark.parametrize("first_status", [TaskStatus.COMPLETED, TaskStatus.CANCELLED])
def test_result_and_cancellation_preserve_one_terminal_outcome(harness, monkeypatch, first_status):
    running, offer = harness.started()
    response = response_for(offer)

    def submit():
        return harness.dispatcher.submit_result(offer.worker_id, response)

    def cancel():
        return harness.dispatcher.cancel(running.task_id, running.task_version)

    if first_status is TaskStatus.COMPLETED:
        first, second = ordered_execution_race(harness, monkeypatch, first_status, submit, cancel)
        receipt = first.result(timeout=CONCURRENCY_TIMEOUT)
        assert isinstance(receipt, ResultReceipt)
        with pytest.raises(TaskVersionConflict):
            second.result(timeout=CONCURRENCY_TIMEOUT)
        expected_attempt = AttemptStatus.COMPLETED
    else:
        first, second = ordered_execution_race(harness, monkeypatch, first_status, cancel, submit)
        assert first.result(timeout=CONCURRENCY_TIMEOUT).status is TaskStatus.CANCELLED
        with pytest.raises(ExecutionDenied, match="attempt_not_running"):
            second.result(timeout=CONCURRENCY_TIMEOUT)
        receipt = None
        expected_attempt = AttemptStatus.CANCELLED

    snapshot = harness.dispatcher.get_execution_snapshot(running.task_id)
    assert snapshot.task.status is first_status
    assert snapshot.task.task_version == running.task_version + 1
    assert snapshot.attempt.status is expected_attempt
    assert snapshot.receipt == receipt


def test_paired_snapshot_waits_between_task_and_attempt_publication(harness, monkeypatch):
    scheduled, offer = harness.scheduled_offer()
    offered_attempt = harness.attempts.get_attempt(offer.attempt_id)
    committed, resume = pause_after_task_commit(harness, monkeypatch, TaskStatus.RUNNING)
    attempt_lock = ObservedLock(harness.attempts._lock)
    monkeypatch.setattr(harness.attempts, "_lock", attempt_lock)

    with ThreadPoolExecutor(max_workers=2) as workers:
        grant = workers.submit(start, harness, offer)
        try:
            assert committed.wait(CONCURRENCY_TIMEOUT)
            direct_task = harness.registry.get_task(scheduled.task_id)
            assert direct_task.status is TaskStatus.RUNNING
            assert offered_attempt.status is AttemptStatus.OFFERED
            with pytest.raises(TaskExecutionOwned):
                harness.tasks.cancel_task(scheduled.task_id, direct_task.task_version)
            paired = workers.submit(harness.dispatcher.get_execution_snapshot, scheduled.task_id)
            assert attempt_lock.waiting.wait(CONCURRENCY_TIMEOUT)
        finally:
            resume.set()
        assert grant.result(timeout=CONCURRENCY_TIMEOUT).offer == offer
        snapshot = paired.result(timeout=CONCURRENCY_TIMEOUT)

    assert snapshot.task == direct_task
    assert snapshot.attempt.status is AttemptStatus.RUNNING
    assert snapshot.receipt is None


def test_paired_result_snapshot_is_detached(harness):
    running, offer = harness.started()
    response = response_for(offer, output={"labels": [1]})
    receipt = harness.dispatcher.submit_result(offer.worker_id, response)
    snapshot = harness.dispatcher.get_execution_snapshot(running.task_id)

    assert snapshot.task.status is TaskStatus.COMPLETED
    assert snapshot.attempt.status is AttemptStatus.COMPLETED
    assert snapshot.attempt.attempt_id == snapshot.receipt.attempt_id == offer.attempt_id
    assert snapshot.receipt == receipt
    assert snapshot.receipt.task_version == snapshot.task.task_version
    snapshot.task.request.payload["items"].append("modified")
    snapshot.task.result.output["labels"].append(2)

    fresh = harness.dispatcher.get_execution_snapshot(running.task_id)
    assert fresh.task.request.payload == {"items": ["sample"]}
    assert fresh.task.result.output == {"labels": [1]}
    assert fresh.attempt is not snapshot.attempt
    assert fresh.receipt is not snapshot.receipt


def test_direct_writers_cannot_change_execution_owned_fields(harness):
    scheduled, offer = harness.scheduled_offer()
    with pytest.raises(TaskExecutionOwned):
        harness.tasks.cancel_task(scheduled.task_id, scheduled.task_version)
    with pytest.raises(TaskExecutionOwned):
        harness.registry.transition_task(scheduled.task_id, scheduled.task_version, TaskStatus.RUNNING)
    with pytest.raises(TaskExecutionOwned):
        harness.registry.update_task(
            scheduled.task_id, scheduled.task_version, selected_node_id="other-worker",
        )

    unchanged = harness.dispatcher.get_execution_snapshot(scheduled.task_id)
    assert unchanged.task == scheduled
    assert unchanged.attempt.status is AttemptStatus.OFFERED
    start(harness, offer)
    receipt = harness.dispatcher.submit_result(offer.worker_id, response_for(offer))

    with pytest.raises(TaskExecutionOwned):
        harness.registry.update_task(scheduled.task_id, receipt.task_version, result=None)
    assert harness.dispatcher.get_execution_snapshot(scheduled.task_id).receipt == receipt


def test_task_without_attempt_allows_ordinary_cancellation(harness):
    queued = harness.enqueue()
    cancelled = harness.tasks.cancel_task(queued.task_id, queued.task_version)
    snapshot = harness.dispatcher.get_execution_snapshot(queued.task_id)

    assert snapshot.task == cancelled
    assert snapshot.task.status is TaskStatus.CANCELLED
    assert snapshot.attempt is None
    assert snapshot.receipt is None


@pytest.mark.parametrize("trust_expires_first", [True, False], ids=["trust", "attempt"])
def test_start_checks_deadlines_after_waiting_for_trust_lock(harness, monkeypatch, trust_expires_first):
    node = harness.register_worker()
    if trust_expires_first:
        harness.clock.now = node.trust.expires_at - timedelta(seconds=1)
    queued = harness.enqueue()
    scheduled = harness.dispatcher.schedule_next()
    assert scheduled.status is TaskStatus.SCHEDULED
    offer = harness.dispatcher.get_offer(queued.task_id)
    assert offer is not None

    node_lock = ObservedLock(harness.nodes._trust_locks[offer.worker_id])
    monkeypatch.setitem(harness.nodes._trust_locks, offer.worker_id, node_lock)
    holding_trust = Event()
    release_trust = Event()

    def hold_trust(_):
        holding_trust.set()
        assert release_trust.wait(CONCURRENCY_TIMEOUT)

    with ThreadPoolExecutor(max_workers=2) as workers:
        holder = workers.submit(harness.nodes.authorize_execution, offer.worker_id, hold_trust)
        try:
            assert holding_trust.wait(CONCURRENCY_TIMEOUT)
            granting = workers.submit(start, harness, offer)
            assert node_lock.waiting.wait(CONCURRENCY_TIMEOUT)
            harness.clock.now = node.trust.expires_at if trust_expires_first else offer.expires_at
        finally:
            release_trust.set()

        holder.result(timeout=CONCURRENCY_TIMEOUT)
        expected_error = ExecutionDenied if trust_expires_first else AttemptExpired
        with pytest.raises(expected_error) as denied:
            granting.result(timeout=CONCURRENCY_TIMEOUT)

    snapshot = harness.dispatcher.get_execution_snapshot(queued.task_id)
    assert harness.nodes.get(offer.worker_id).trust.version == offer.selected_trust_version
    assert snapshot.receipt is None
    if trust_expires_first:
        assert denied.value.reason_code == "trust_expired"
        assert snapshot.task == scheduled
        assert snapshot.attempt.status is AttemptStatus.OFFERED
    else:
        assert snapshot.task.status is TaskStatus.FAILED
        assert snapshot.task.error_code == "execution_timeout"
        assert snapshot.attempt.status is AttemptStatus.EXPIRED
