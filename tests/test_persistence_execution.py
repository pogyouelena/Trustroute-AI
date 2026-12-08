"""Focused tests for Stage 4.6.4 Attempt and Receipt persistence."""

import sqlite3
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from threading import Barrier
from uuid import UUID, uuid4

import pytest
from fastapi.testclient import TestClient

from backend.audit.audit_logger import JSONLAuditLogger
from backend.database.db import DatabaseTransactionError
from backend.database.repository import (
    RepositoryAttemptStateConflict,
    RepositoryDataError,
    RepositoryError,
    RepositoryDuplicateAttempt,
    RepositoryDuplicateReceipt,
    RepositoryTaskVersionConflict,
    SQLiteRepository,
)
from backend.models.execution import (
    AttemptStatus,
    ExecutionAttempt,
    ExecutionResponse,
    ResultReceipt,
)
from backend.models.identity import NodeIdentity, NodeType
from backend.models.node import ComputeNode
from backend.models.result import TaskResult
from backend.models.runtime_state import ResourceSnapshot
from backend.models.task import TaskRequest, TaskStatus, TaskType
from backend.models.task_record import TaskRecord
from backend.models.trust_state import DataClassification, TrustStatus
from backend.main import create_app
from backend.nodes.registry import NodeRegistry
from backend.scheduler.engine import SchedulerEngine
from backend.scheduler.router import SchedulerRouter
from backend.scheduler.scorer import SchedulerScorer
from backend.security.task_encryption import (
    TASK_ENCRYPTION_KEY_ENV,
    TaskCipher,
    generate_task_encryption_key,
)
from backend.services.attempt_registry import (
    AttemptExpired,
    AttemptRegistry,
    ExecutionPublicationError,
    ResultConflict,
)
from backend.services.execution import ExecutionDenied, ExecutionDispatcher
from backend.services.resource_reservations import ResourceReservationRegistry
from backend.tasks.registry import TaskRegistry, TaskVersionConflict
from backend.tasks.service import TaskService
from backend.tasks.state_machine import InvalidTaskTransition
from backend.tasks.task_queue import TaskQueue


WORKER_ID = "worker-persist"
INTERNAL = DataClassification.INTERNAL
ATTEMPT_TTL = timedelta(minutes=5)


class Clock:
    def __init__(self, now: datetime):
        self.now = now

    def __call__(self) -> datetime:
        return self.now


class RecordingReservations(ResourceReservationRegistry):
    def __init__(self):
        super().__init__()
        self.releases: list[UUID] = []

    def release(self, attempt_id: UUID) -> bool:
        self.releases.append(attempt_id)
        return super().release(attempt_id)


@dataclass
class PersistentHarness:
    repository: SQLiteRepository
    tasks: TaskService
    nodes: NodeRegistry
    attempts: AttemptRegistry
    dispatcher: ExecutionDispatcher
    clock: Clock
    reservations: RecordingReservations
    cipher: TaskCipher

    def register_worker(
        self,
        worker_id: str = WORKER_ID,
        *,
        capability: str = "classification",
    ):
        node = self.nodes.register(NodeIdentity(
            node_id=worker_id,
            name="Persistent Worker",
            node_type=NodeType.EDGE_WORKER,
            endpoint="http://127.0.0.1:9702",
            capabilities=[capability],
            created_at=self.clock.now,
        ))
        node = self.nodes.approve_node(
            worker_id,
            expected_version=node.trust.version,
            approved_by="persistence-admin",
            allowed_data_classes=[INTERNAL],
            expires_at=self.clock.now + timedelta(hours=1),
        )
        return self.nodes.update_runtime(
            worker_id,
            ResourceSnapshot(
                gpu_metrics_available=False,
                cpu_usage=10,
                memory_usage=20,
                latency_ms=5,
                collected_at=self.clock.now,
            ),
        )

    def enqueue(self, task_id: str | None = None, *, payload_marker="hello"):
        task_id = task_id or f"task-{uuid4()}"
        return self.tasks.submit_task(TaskRequest(
            task_id=task_id,
            task_type=TaskType.CLASSIFICATION,
            data_class=INTERNAL,
            required_capabilities=["classification"],
            payload={"text": payload_marker},
            created_at=self.clock.now,
        ))

    def schedule(self, task_id: str | None = None):
        task = self.enqueue(task_id)
        scheduled = self.dispatcher.schedule_next()
        assert scheduled is not None
        assert scheduled.task_id == task.task_id
        offer = self.dispatcher.get_offer(task.task_id)
        assert offer is not None
        return scheduled, offer

    def start(self, offer):
        self.dispatcher.start(offer.task_id, offer.attempt_id, offer.worker_id)
        attempt = self.attempts.get_attempt(offer.attempt_id)
        task = self.tasks.get_task(offer.task_id)
        return task, attempt


def make_cipher(key: str) -> TaskCipher:
    return TaskCipher.from_env({TASK_ENCRYPTION_KEY_ENV: key})


def make_repository(
    tmp_path: Path,
    cipher: TaskCipher,
    *,
    name: str = "execution.db",
) -> SQLiteRepository:
    repository = SQLiteRepository.from_url(
        f"sqlite:///{(tmp_path / name).as_posix()}",
        task_cipher=cipher,
    )
    repository.initialize()
    return repository


def seed_node(
    repository: SQLiteRepository,
    node_id: str = WORKER_ID,
) -> ComputeNode:
    node = ComputeNode(identity=NodeIdentity(
        node_id=node_id,
        name="Seed Worker",
        node_type=NodeType.EDGE_WORKER,
        endpoint="http://127.0.0.1:9703",
        capabilities=["classification"],
        created_at=NOW,
    ))
    repository.save_node(node)
    return node


def seed_task(
    repository: SQLiteRepository,
    *,
    task_id: str = "task-seed",
    status: TaskStatus = TaskStatus.QUEUED,
    selected_node_id: str | None = None,
    selected_trust_version: int | None = None,
    task_version: int = 0,
) -> TaskRecord:
    record = TaskRecord(
        request=TaskRequest(
            task_id=task_id,
            task_type=TaskType.CLASSIFICATION,
            data_class=INTERNAL,
            required_capabilities=["classification"],
            payload={"text": "seed"},
            created_at=NOW,
        ),
        status=status,
        task_version=task_version,
        selected_node_id=selected_node_id,
        selected_trust_version=selected_trust_version,
    )
    if status is TaskStatus.QUEUED:
        repository.save_task_with_queue_entry(record, sequence=0)
    else:
        repository.save_task(record)
    return record


def make_attempt(
    task_id: str,
    *,
    worker_id: str = WORKER_ID,
    status: AttemptStatus = AttemptStatus.OFFERED,
    created_at: datetime | None = None,
) -> ExecutionAttempt:
    created = created_at or NOW
    attempt = ExecutionAttempt(
        task_id=task_id,
        worker_id=worker_id,
        selected_trust_version=0,
        controller_epoch=uuid4(),
        created_at=created,
        expires_at=created + ATTEMPT_TTL,
    )
    if status is not AttemptStatus.OFFERED:
        attempt = attempt.with_updates(
            status=status,
            started_at=created + timedelta(seconds=1),
        )
    return attempt


NOW = datetime.now(timezone.utc).replace(microsecond=0)


@pytest.fixture
def direct_repository(tmp_path):
    key = generate_task_encryption_key()
    cipher = make_cipher(key)
    repository = make_repository(tmp_path, cipher, name="direct.db")
    try:
        yield repository, cipher, key
    finally:
        repository.close()


@pytest.fixture
def harness(tmp_path) -> PersistentHarness:
    key = generate_task_encryption_key()
    cipher = make_cipher(key)
    repository = make_repository(tmp_path, cipher)
    clock = Clock(NOW)
    nodes = NodeRegistry(repository=repository, clock=lambda: 0.0)
    tasks = TaskService(
        TaskRegistry(repository=repository),
        TaskQueue(),
        repository=repository,
    )
    attempts = AttemptRegistry(repository=repository)
    reservations = RecordingReservations()
    dispatcher = ExecutionDispatcher(
        task_service=tasks,
        node_registry=nodes,
        scheduler_engine=SchedulerEngine(),
        scheduler_scorer=SchedulerScorer(),
        scheduler_router=SchedulerRouter(),
        attempt_registry=attempts,
        clock=clock,
        attempt_ttl=ATTEMPT_TTL,
        resource_reservations=reservations,
        repository=repository,
    )
    persistent = PersistentHarness(
        repository, tasks, nodes, attempts, dispatcher, clock,
        reservations, cipher,
    )
    persistent.register_worker()
    try:
        yield persistent
    finally:
        repository.close()


def response_for(
    offer,
    *,
    success: bool = True,
    output=None,
    error_code: str | None = None,
) -> ExecutionResponse:
    return ExecutionResponse(
        attempt_id=offer.attempt_id,
        task_id=offer.task_id,
        controller_epoch=offer.controller_epoch,
        success=success,
        output=(
            output
            if output is not None
            else ({"answer": "ok"} if success else None)
        ),
        latency_ms=4,
        error_code=error_code,
    )


# ======================================
# A. Repository round-trips and validation
# ======================================


def test_attempt_repository_round_trip(direct_repository):
    repository, _, _ = direct_repository
    seed_node(repository)
    seed_task(repository)
    attempt = make_attempt("task-seed")

    saved = repository.save_attempt(attempt)
    loaded = repository.get_attempt(attempt.attempt_id)

    assert saved == loaded
    assert loaded.status is AttemptStatus.OFFERED
    assert loaded.task_id == "task-seed"
    assert loaded.worker_id == WORKER_ID
    assert loaded.controller_epoch == attempt.controller_epoch
    assert loaded.selected_trust_version == 0
    assert loaded.created_at == attempt.created_at
    assert loaded.expires_at == attempt.expires_at
    assert repository.list_attempts() == [loaded]
    assert repository.load_attempts() == [loaded]
    assert repository.list_attempts(status=AttemptStatus.OFFERED) == [loaded]
    assert repository.list_attempts(task_id="task-seed") == [loaded]


def test_attempt_duplicate_and_corrupt_records_are_rejected(direct_repository):
    repository, _, _ = direct_repository
    seed_node(repository)
    seed_task(repository)
    attempt = make_attempt("task-seed")
    repository.save_attempt(attempt)

    with pytest.raises(RepositoryDuplicateAttempt):
        repository.save_attempt(attempt)

    repository.execute(
        "UPDATE attempts SET created_at = ? WHERE attempt_id = ?",
        ("not-a-timestamp", str(attempt.attempt_id)),
    )
    with pytest.raises(RepositoryDataError):
        repository.get_attempt(attempt.attempt_id)


def test_attempt_rejects_illegal_lifecycle_transitions(direct_repository):
    repository, _, _ = direct_repository
    seed_node(repository)
    seed_task(repository)
    attempt = make_attempt("task-seed")
    repository.save_attempt(attempt)

    running = attempt.with_updates(
        status=AttemptStatus.RUNNING,
        started_at=attempt.created_at + timedelta(seconds=1),
    )
    repository.update_attempt(running, expected_status=AttemptStatus.OFFERED)

    with pytest.raises(RepositoryAttemptStateConflict):
        repository.update_attempt(
            running, expected_status=AttemptStatus.OFFERED,
        )

    # OFFERED -> COMPLETED is not a legal direct result transition.
    illegal = attempt.with_updates(
        status=AttemptStatus.COMPLETED,
        started_at=attempt.created_at + timedelta(seconds=1),
        finished_at=attempt.created_at + timedelta(seconds=2),
        result_digest="a" * 64,
    )
    with pytest.raises(RepositoryAttemptStateConflict):
        repository.update_attempt(illegal, expected_status=AttemptStatus.OFFERED)


def test_receipt_repository_round_trip_and_uniqueness(direct_repository):
    repository, _, _ = direct_repository
    seed_node(repository)
    task = seed_task(
        repository, status=TaskStatus.RUNNING,
        selected_node_id=WORKER_ID, selected_trust_version=0,
    ).with_updates(started_at=NOW + timedelta(seconds=1))
    attempt = make_attempt(task.task_id, status=AttemptStatus.RUNNING)
    repository.save_attempt(attempt)
    completed, terminal_attempt, receipt = completed_execution_snapshots(
        task, attempt, "b" * 64, NOW + timedelta(seconds=2),
    )
    repository.update_attempt(terminal_attempt, expected_status=AttemptStatus.RUNNING)
    repository.update_task(completed, expected_version=task.task_version)

    saved = repository.save_receipt(receipt)

    assert saved == receipt
    assert repository.get_receipt(attempt.attempt_id) == receipt
    assert repository.get_receipt_by_attempt(attempt.attempt_id) == receipt
    assert repository.list_receipts() == [receipt]
    assert repository.list_receipts(task_id=attempt.task_id) == [receipt]

    with pytest.raises(RepositoryDuplicateReceipt):
        repository.save_receipt(receipt)

    repository.execute(
        "UPDATE receipts SET accepted_at = ? WHERE attempt_id = ?",
        ("not-a-timestamp", str(attempt.attempt_id)),
    )
    with pytest.raises(RepositoryDataError):
        repository.get_receipt(attempt.attempt_id)


def test_receipt_requires_matching_attempt_binding(direct_repository):
    repository, _, _ = direct_repository
    seed_node(repository)
    seed_task(repository)
    attempt = make_attempt("task-seed")
    repository.save_attempt(attempt)
    receipt = ResultReceipt(
        attempt_id=attempt.attempt_id,
        task_id="other-task",
        worker_id=attempt.worker_id,
        controller_epoch=attempt.controller_epoch,
        status=TaskStatus.COMPLETED,
        task_version=1,
        result_digest="c" * 64,
        accepted_at=NOW + timedelta(seconds=1),
    )

    with pytest.raises(RepositoryDataError):
        repository.save_receipt(receipt)
    assert repository.get_receipt(attempt.attempt_id) is None


def test_terminal_attempt_cannot_become_running_again(direct_repository):
    repository, _, _ = direct_repository
    seed_node(repository)
    seed_task(repository)
    attempt = make_attempt("task-seed")
    repository.save_attempt(attempt)
    running = attempt.with_updates(
        status=AttemptStatus.RUNNING,
        started_at=attempt.created_at + timedelta(seconds=1),
    )
    repository.update_attempt(running, expected_status=AttemptStatus.OFFERED)
    terminal = running.with_updates(
        status=AttemptStatus.COMPLETED,
        finished_at=attempt.created_at + timedelta(seconds=2),
        result_digest="e" * 64,
    )
    repository.update_attempt(terminal, expected_status=AttemptStatus.RUNNING)

    restart_candidate = terminal.with_updates(
        status=AttemptStatus.RUNNING,
        finished_at=None,
        result_digest=None,
    )
    with pytest.raises(RepositoryAttemptStateConflict):
        repository.update_attempt(
            restart_candidate, expected_status=AttemptStatus.COMPLETED,
        )
    assert repository.get_attempt(
        attempt.attempt_id
    ).status is AttemptStatus.COMPLETED


def test_attempt_and_receipt_survive_reopen(tmp_path):
    key = generate_task_encryption_key()
    cipher = make_cipher(key)
    repository = make_repository(tmp_path, cipher, name="reopen.db")
    try:
        seed_node(repository)
        task = seed_task(
            repository, status=TaskStatus.RUNNING,
            selected_node_id=WORKER_ID, selected_trust_version=0,
        ).with_updates(started_at=NOW + timedelta(seconds=1))
        attempt = make_attempt(task.task_id, status=AttemptStatus.RUNNING)
        repository.save_attempt(attempt)
        completed, terminal_attempt, receipt = completed_execution_snapshots(
            task, attempt, "f" * 64, NOW + timedelta(seconds=2),
        )
        repository.finalize_result_with_task(
            receipt, terminal_attempt, completed,
            expected_task_version=task.task_version,
        )
    finally:
        repository.close()

    reopened = make_repository(tmp_path, cipher, name="reopen.db")
    try:
        loaded = reopened.get_attempt(attempt.attempt_id)
        assert loaded == terminal_attempt
        assert reopened.get_task(task.task_id) == completed
        assert reopened.load_attempts() == [loaded]
        assert reopened.get_receipt_by_attempt(attempt.attempt_id) == receipt
        assert reopened.list_receipts() == [receipt]
    finally:
        reopened.close()


def test_start_rejects_expired_attempt_and_fails_task(harness):
    scheduled, offer = harness.schedule("task-start-expired")
    harness.clock.now = harness.clock.now + ATTEMPT_TTL + timedelta(seconds=1)

    with pytest.raises(AttemptExpired):
        harness.dispatcher.start(
            offer.task_id, offer.attempt_id, offer.worker_id,
        )

    assert harness.repository.get_attempt(
        offer.attempt_id
    ).status is AttemptStatus.EXPIRED
    assert harness.repository.get_task(
        scheduled.task_id
    ).status is TaskStatus.FAILED
    assert len(harness.reservations) == 0
    assert harness.reservations.releases == [offer.attempt_id]


# ======================================
# B. Transactions and rollback
# ======================================


def test_scheduling_transaction_rolls_back_attempt_on_stale_task(
    direct_repository,
):
    repository, _, _ = direct_repository
    seed_node(repository)
    task = seed_task(repository)
    attempt = make_attempt(task.task_id)
    scheduled = task.with_updates(
        status=TaskStatus.SCHEDULED,
        task_version=1,
        selected_node_id=WORKER_ID,
        selected_trust_version=0,
    )

    with pytest.raises(RepositoryTaskVersionConflict):
        repository.save_attempt_with_task(
            attempt, scheduled, expected_task_version=99,
        )

    assert repository.get_attempt(attempt.attempt_id) is None
    assert repository.get_task(task.task_id).status is TaskStatus.QUEUED
    assert len(repository.list_queue_entries()) == 1


def test_result_transaction_rolls_back_receipt_attempt_and_task(
    harness,
):
    scheduled, offer = harness.schedule()
    running_task, running_attempt = harness.start(offer)
    completed_task = running_task.with_updates(
        status=TaskStatus.COMPLETED,
        task_version=running_task.task_version + 1,
        result=TaskResult(
            task_id=running_task.task_id,
            node_id=WORKER_ID,
            status=TaskStatus.COMPLETED,
            success=True,
            output={"answer": "rollback"},
        ),
        finished_at=NOW + timedelta(seconds=2),
    )
    terminal_attempt = running_attempt.with_updates(
        status=AttemptStatus.COMPLETED,
        finished_at=NOW + timedelta(seconds=2),
        result_digest="d" * 64,
    )
    receipt = ResultReceipt(
        attempt_id=offer.attempt_id,
        task_id=offer.task_id,
        worker_id=offer.worker_id,
        controller_epoch=offer.controller_epoch,
        status=TaskStatus.COMPLETED,
        task_version=completed_task.task_version,
        result_digest="d" * 64,
        accepted_at=NOW + timedelta(seconds=2),
    )

    with pytest.raises(RepositoryTaskVersionConflict):
        harness.repository.finalize_result_with_task(
            receipt,
            terminal_attempt,
            completed_task,
            expected_task_version=running_task.task_version + 10,
        )

    assert harness.repository.get_receipt(offer.attempt_id) is None
    assert harness.repository.get_attempt(
        offer.attempt_id
    ).status is AttemptStatus.RUNNING
    assert harness.repository.get_task(
        scheduled.task_id
    ).status is TaskStatus.RUNNING


def test_repeated_repository_close_is_idempotent(harness):
    scheduled, offer = harness.schedule()
    task = harness.tasks.get_task(scheduled.task_id)
    attempt = harness.attempts.get_attempt(offer.attempt_id)
    cancelled_attempt = attempt.with_updates(
        status=AttemptStatus.CANCELLED,
        finished_at=NOW + timedelta(seconds=1),
    )
    cancelled_task = task.with_updates(
        status=TaskStatus.CANCELLED,
        task_version=task.task_version + 1,
        finished_at=NOW + timedelta(seconds=1),
    )

    first = harness.repository.close_attempt_with_task(
        cancelled_attempt,
        cancelled_task,
        expected_task_version=task.task_version,
        expected_attempt_status=AttemptStatus.OFFERED,
    )
    second = harness.repository.close_attempt_with_task(
        cancelled_attempt,
        cancelled_task,
        expected_task_version=task.task_version,
        expected_attempt_status=AttemptStatus.OFFERED,
    )

    assert first.status is AttemptStatus.CANCELLED
    assert second.status is AttemptStatus.CANCELLED
    assert harness.repository.get_task(
        scheduled.task_id
    ).status is TaskStatus.CANCELLED


def test_schedule_commit_failure_rolls_back_attempt_and_task(
    harness, monkeypatch,
):
    task = harness.enqueue("task-schedule-commit-failure")
    original_write = harness.repository._write_task_update

    def write_then_fail(record, *args, **kwargs):
        if record.status is TaskStatus.SCHEDULED:
            original_write(record, *args, **kwargs)
            raise RepositoryError("simulated scheduling commit failure")
        return original_write(record, *args, **kwargs)

    monkeypatch.setattr(
        harness.repository, "_write_task_update", write_then_fail,
    )
    with pytest.raises(RepositoryError):
        harness.dispatcher.schedule_next()

    assert harness.attempts.get_for_task(task.task_id) is None
    assert harness.repository.list_attempts() == []
    assert harness.repository.get_task(task.task_id).status is TaskStatus.FAILED
    assert len(harness.reservations) == 0


def test_result_commit_failure_rolls_back_all_records(
    harness, monkeypatch,
):
    scheduled, offer = harness.schedule("task-result-commit-failure")
    running_task, running_attempt = harness.start(offer)
    reservation = harness.reservations.get(offer.attempt_id)
    assert reservation is not None
    original_write = harness.repository._write_task_update

    def write_then_fail(*args, **kwargs):
        original_write(*args, **kwargs)
        raise RepositoryError("simulated result commit failure")

    monkeypatch.setattr(
        harness.repository, "_write_task_update", write_then_fail,
    )
    with pytest.raises(RepositoryError):
        harness.dispatcher.submit_result(WORKER_ID, response_for(offer))

    assert harness.attempts.get_receipt(offer.attempt_id) is None
    assert harness.attempts.get_attempt(
        offer.attempt_id
    ).status is AttemptStatus.RUNNING
    assert harness.repository.get_receipt(offer.attempt_id) is None
    assert harness.repository.get_attempt(
        offer.attempt_id
    ).status is AttemptStatus.RUNNING
    assert harness.repository.get_task(
        scheduled.task_id
    ).status is TaskStatus.RUNNING
    assert len(harness.reservations) == 1
    assert harness.tasks.get_task(scheduled.task_id) == running_task
    assert harness.attempts.get_attempt(offer.attempt_id) == running_attempt
    assert harness.reservations.get(offer.attempt_id) == reservation
    assert harness.reservations.releases == []


# ======================================
# D. Dispatcher integration and reservation safety
# ======================================


def test_schedule_persists_attempt_task_and_queue(harness):
    task = harness.enqueue("task-schedule")
    scheduled = harness.dispatcher.schedule_next()
    offer = harness.dispatcher.get_offer(task.task_id)
    attempt = harness.attempts.get_for_task(task.task_id)

    assert scheduled.status is TaskStatus.SCHEDULED
    assert offer is not None
    assert attempt is not None
    assert attempt.status is AttemptStatus.OFFERED
    assert harness.repository.get_task(task.task_id).status is TaskStatus.SCHEDULED
    assert harness.repository.get_attempt(attempt.attempt_id).status is (
        AttemptStatus.OFFERED
    )
    assert harness.repository.get_task(task.task_id).selected_node_id == WORKER_ID
    assert harness.repository.get_attempt(
        attempt.attempt_id
    ).selected_trust_version == attempt.selected_trust_version
    assert harness.repository.list_queue_entries() == []
    assert len(harness.reservations) == 1
    assert harness.reservations.releases == []


def test_schedule_persistence_failure_releases_reservation(harness, monkeypatch):
    task = harness.enqueue("task-schedule-failure")

    def fail(*args, **kwargs):
        raise RepositoryError("simulated scheduling persistence failure")

    monkeypatch.setattr(harness.repository, "save_attempt_with_task", fail)
    with pytest.raises(RepositoryError):
        harness.dispatcher.schedule_next()

    assert harness.attempts.get_for_task(task.task_id) is None
    assert harness.repository.list_attempts() == []
    assert len(harness.reservations) == 0
    assert harness.repository.get_task(task.task_id).status is TaskStatus.FAILED


def test_start_persists_running_attempt_and_task(harness):
    scheduled, offer = harness.schedule("task-start")
    task, attempt = harness.start(offer)

    assert task.status is TaskStatus.RUNNING
    assert attempt.status is AttemptStatus.RUNNING
    persisted_task = harness.repository.get_task(scheduled.task_id)
    persisted_attempt = harness.repository.get_attempt(offer.attempt_id)
    assert persisted_task.status is TaskStatus.RUNNING
    assert persisted_attempt.status is AttemptStatus.RUNNING
    assert persisted_attempt.started_at == attempt.started_at
    assert len(harness.reservations) == 1
    assert harness.reservations.get(offer.attempt_id) is not None


def test_start_persistence_failure_does_not_publish_or_release(
    harness, monkeypatch,
):
    scheduled, offer = harness.schedule("task-start-failure")
    before_task = harness.tasks.get_task(scheduled.task_id)
    before_attempt = harness.attempts.get_attempt(offer.attempt_id)

    def fail(*args, **kwargs):
        raise RepositoryError("simulated start persistence failure")

    monkeypatch.setattr(harness.repository, "start_attempt_with_task", fail)
    with pytest.raises(RepositoryError):
        harness.dispatcher.start(
            offer.task_id, offer.attempt_id, offer.worker_id,
        )

    current_task = harness.tasks.get_task(scheduled.task_id)
    current_attempt = harness.attempts.get_attempt(offer.attempt_id)
    assert current_task.status is TaskStatus.SCHEDULED
    assert current_attempt.status is AttemptStatus.OFFERED
    assert current_task.task_version == before_task.task_version
    assert current_attempt == before_attempt
    assert harness.repository.get_task(
        scheduled.task_id
    ).status is TaskStatus.SCHEDULED
    assert harness.repository.get_attempt(
        offer.attempt_id
    ).status is AttemptStatus.OFFERED
    assert len(harness.reservations) == 1
    assert harness.reservations.releases == []


def test_successful_result_persists_receipt_and_encrypted_result(harness):
    scheduled, offer = harness.schedule("task-result")
    harness.start(offer)
    marker = "RESULT-PLAINTEXT-MARKER-4.6.4"
    response = response_for(offer, output={"answer": marker})

    receipt = harness.dispatcher.submit_result(WORKER_ID, response)

    assert receipt.status is TaskStatus.COMPLETED
    persisted_receipt = harness.repository.get_receipt(offer.attempt_id)
    assert persisted_receipt == receipt
    assert harness.repository.get_attempt(
        offer.attempt_id
    ).status is AttemptStatus.COMPLETED
    persisted_task = harness.repository.get_task(scheduled.task_id)
    assert persisted_task.status is TaskStatus.COMPLETED
    assert persisted_task.result.output == {"answer": marker}
    assert persisted_task.task_version == receipt.task_version
    assert len(harness.repository.list_receipts()) == 1
    assert len(harness.reservations) == 0
    assert harness.reservations.releases == [offer.attempt_id]

    data = (tmp_path_database(harness)).read_bytes()
    assert marker.encode() not in data


def tmp_path_database(harness: PersistentHarness) -> Path:
    return Path(harness.repository.database.path)


def test_failed_result_persists_failed_attempt_task_and_receipt(harness):
    scheduled, offer = harness.schedule("task-failed-result")
    harness.start(offer)
    response = response_for(
        offer, success=False, output=None, error_code="worker_failed",
    )

    receipt = harness.dispatcher.submit_result(WORKER_ID, response)

    assert receipt.status is TaskStatus.FAILED
    assert harness.repository.get_attempt(
        offer.attempt_id
    ).status is AttemptStatus.FAILED
    persisted_task = harness.repository.get_task(scheduled.task_id)
    assert persisted_task.status is TaskStatus.FAILED
    assert persisted_task.error_code == "worker_execution_failed"
    assert persisted_task.result.success is False
    assert harness.repository.get_receipt(
        offer.attempt_id
    ).status is TaskStatus.FAILED
    assert len(harness.reservations) == 0


def test_result_persistence_failure_keeps_running_state_and_reservation(
    harness, monkeypatch,
):
    scheduled, offer = harness.schedule("task-result-failure")
    harness.start(offer)

    def fail(*args, **kwargs):
        raise RepositoryError("simulated result persistence failure")

    monkeypatch.setattr(harness.repository, "finalize_result_with_task", fail)
    with pytest.raises(RepositoryError):
        harness.dispatcher.submit_result(
            WORKER_ID, response_for(offer),
        )

    assert harness.attempts.get_receipt(offer.attempt_id) is None
    assert harness.attempts.get_attempt(
        offer.attempt_id
    ).status is AttemptStatus.RUNNING
    assert harness.tasks.get_task(scheduled.task_id).status is TaskStatus.RUNNING
    assert harness.repository.get_receipt(offer.attempt_id) is None
    assert harness.repository.get_attempt(
        offer.attempt_id
    ).status is AttemptStatus.RUNNING
    assert harness.repository.get_task(
        scheduled.task_id
    ).status is TaskStatus.RUNNING
    assert len(harness.reservations) == 1
    assert harness.reservations.releases == []


def test_cancel_persists_terminal_state_and_releases_reservation(harness):
    scheduled, offer = harness.schedule("task-cancel")
    task = harness.tasks.get_task(scheduled.task_id)

    cancelled = harness.dispatcher.cancel(task.task_id, task.task_version)

    assert cancelled.status is TaskStatus.CANCELLED
    assert harness.repository.get_attempt(
        offer.attempt_id
    ).status is AttemptStatus.CANCELLED
    assert harness.repository.get_task(task.task_id).status is TaskStatus.CANCELLED
    assert harness.repository.get_receipt(offer.attempt_id) is None
    assert len(harness.reservations) == 0
    assert harness.reservations.releases == [offer.attempt_id]


def test_cancel_persistence_failure_keeps_active_state_and_reservation(
    harness, monkeypatch,
):
    scheduled, offer = harness.schedule("task-cancel-failure")
    task = harness.tasks.get_task(scheduled.task_id)

    def fail(*args, **kwargs):
        raise RepositoryError("simulated cancellation persistence failure")

    monkeypatch.setattr(harness.repository, "close_attempt_with_task", fail)
    with pytest.raises(RepositoryError):
        harness.dispatcher.cancel(task.task_id, task.task_version)

    assert harness.tasks.get_task(task.task_id).status is TaskStatus.SCHEDULED
    assert harness.attempts.get_attempt(
        offer.attempt_id
    ).status is AttemptStatus.OFFERED
    assert harness.repository.get_task(
        task.task_id
    ).status is TaskStatus.SCHEDULED
    assert len(harness.reservations) == 1
    assert harness.reservations.releases == []


def test_expiry_persists_terminal_state_and_releases_reservation(harness):
    scheduled, offer = harness.schedule("task-expire")
    harness.clock.now = harness.clock.now + ATTEMPT_TTL + timedelta(seconds=1)

    expired = harness.dispatcher.expire_attempts()

    assert [attempt.status for attempt in expired] == [AttemptStatus.EXPIRED]
    assert harness.repository.get_attempt(
        offer.attempt_id
    ).status is AttemptStatus.EXPIRED
    persisted_task = harness.repository.get_task(scheduled.task_id)
    assert persisted_task.status is TaskStatus.FAILED
    assert persisted_task.error_code == "execution_timeout"
    assert len(harness.reservations) == 0
    assert harness.reservations.releases == [offer.attempt_id]


def test_expiry_persistence_failure_keeps_active_state_and_reservation(
    harness, monkeypatch,
):
    scheduled, offer = harness.schedule("task-expire-failure")
    harness.clock.now = harness.clock.now + ATTEMPT_TTL + timedelta(seconds=1)

    def fail(*args, **kwargs):
        raise RepositoryError("simulated expiry persistence failure")

    monkeypatch.setattr(harness.repository, "close_attempt_with_task", fail)
    with pytest.raises(RepositoryError):
        harness.dispatcher.expire_attempts()

    assert harness.attempts.get_attempt(
        offer.attempt_id
    ).status is AttemptStatus.OFFERED
    assert harness.tasks.get_task(scheduled.task_id).status is TaskStatus.SCHEDULED
    assert harness.repository.get_task(
        scheduled.task_id
    ).status is TaskStatus.SCHEDULED
    assert len(harness.reservations) == 1
    assert harness.reservations.releases == []


def test_start_with_database_unavailable_fails_closed(harness):
    scheduled, offer = harness.schedule("task-db-unavailable")
    harness.repository.close()

    with pytest.raises(Exception):
        harness.dispatcher.start(
            offer.task_id, offer.attempt_id, offer.worker_id,
        )

    assert harness.tasks.get_task(scheduled.task_id).status is TaskStatus.SCHEDULED
    assert harness.attempts.get_attempt(
        offer.attempt_id
    ).status is AttemptStatus.OFFERED
    assert len(harness.reservations) == 1


# ======================================
# C. Idempotency and duplicate prevention
# ======================================


def test_matching_duplicate_result_returns_original_receipt(harness):
    scheduled, offer = harness.schedule("task-duplicate-result")
    harness.start(offer)
    response = response_for(offer, output={"answer": "same"})

    first = harness.dispatcher.submit_result(WORKER_ID, response)
    second = harness.dispatcher.submit_result(WORKER_ID, response)

    assert first == second
    assert len(harness.repository.list_receipts()) == 1
    assert harness.repository.get_receipt(offer.attempt_id) == first
    assert harness.repository.get_task(
        scheduled.task_id
    ).status is TaskStatus.COMPLETED
    assert len(harness.reservations) == 0
    assert harness.reservations.releases == [offer.attempt_id]


def test_conflicting_duplicate_result_is_rejected(harness):
    scheduled, offer = harness.schedule("task-conflicting-result")
    harness.start(offer)
    first = harness.dispatcher.submit_result(
        WORKER_ID, response_for(offer, output={"answer": "first"}),
    )

    with pytest.raises(ResultConflict):
        harness.dispatcher.submit_result(
            WORKER_ID, response_for(offer, output={"answer": "second"}),
        )

    assert harness.repository.get_receipt(offer.attempt_id) == first
    assert len(harness.repository.list_receipts()) == 1
    assert harness.repository.get_task(
        scheduled.task_id
    ).result.output == {"answer": "first"}


def test_concurrent_result_submissions_have_one_accepted_winner(harness):
    scheduled, offer = harness.schedule("task-concurrent-result")
    harness.start(offer)
    response = response_for(offer, output={"answer": "concurrent"})
    barrier = Barrier(2)

    def submit():
        barrier.wait(timeout=5)
        return harness.dispatcher.submit_result(WORKER_ID, response)

    with ThreadPoolExecutor(max_workers=2) as pool:
        futures = [pool.submit(submit) for _ in range(2)]
        receipts = [future.result(timeout=5) for future in futures]

    assert receipts[0] == receipts[1]
    assert len(harness.repository.list_receipts()) == 1
    assert harness.repository.get_task(
        scheduled.task_id
    ).status is TaskStatus.COMPLETED
    assert len(harness.reservations) == 0


def test_stale_task_version_prevents_start_overwrite(harness):
    scheduled, offer = harness.schedule("task-stale")
    harness.repository.execute(
        "UPDATE tasks SET task_version = task_version + 10 WHERE task_id = ?",
        (scheduled.task_id,),
    )

    with pytest.raises(Exception):
        harness.dispatcher.start(
            offer.task_id, offer.attempt_id, offer.worker_id,
        )

    assert harness.tasks.get_task(scheduled.task_id).status is TaskStatus.SCHEDULED
    assert harness.attempts.get_attempt(
        offer.attempt_id
    ).status is AttemptStatus.OFFERED
    assert harness.repository.get_attempt(
        offer.attempt_id
    ).status is AttemptStatus.OFFERED
    assert len(harness.reservations) == 1


def test_cancelled_attempt_cannot_accept_result(harness):
    scheduled, offer = harness.schedule("task-cancelled-result")
    task = harness.tasks.get_task(scheduled.task_id)
    harness.dispatcher.cancel(task.task_id, task.task_version)

    with pytest.raises(ExecutionDenied):
        harness.dispatcher.submit_result(WORKER_ID, response_for(offer))

    assert harness.repository.get_receipt(offer.attempt_id) is None
    assert harness.repository.get_attempt(
        offer.attempt_id
    ).status is AttemptStatus.CANCELLED


def test_expired_attempt_cannot_accept_result(harness):
    scheduled, offer = harness.schedule("task-expired-result")
    harness.clock.now = harness.clock.now + ATTEMPT_TTL + timedelta(seconds=1)

    from backend.services.attempt_registry import AttemptExpired

    with pytest.raises(AttemptExpired):
        harness.dispatcher.submit_result(WORKER_ID, response_for(offer))

    assert harness.repository.get_receipt(offer.attempt_id) is None
    assert harness.repository.get_attempt(
        offer.attempt_id
    ).status is AttemptStatus.EXPIRED
    assert harness.tasks.get_task(scheduled.task_id).status is TaskStatus.FAILED


def test_application_dispatcher_persists_attempt_and_receipt(
    tmp_path, monkeypatch,
):
    key = generate_task_encryption_key()
    monkeypatch.setenv(
        "DATABASE_URL",
        f"sqlite:///{(tmp_path / 'app-execution.db').as_posix()}",
    )
    monkeypatch.setenv(TASK_ENCRYPTION_KEY_ENV, key)
    app = create_app(
        node_secrets={},
        audit_logger=JSONLAuditLogger(
            tmp_path / "audit.jsonl",
            fsync=False,
            env_file=tmp_path / ".env",
        ),
        execution_tick_interval=3600.0,
    )
    now = datetime.now(timezone.utc)
    with TestClient(app):
        nodes = app.state.node_registry
        node = nodes.register(NodeIdentity(
            node_id="app-worker",
            name="App Worker",
            node_type=NodeType.EDGE_WORKER,
            endpoint="http://127.0.0.1:9704",
            capabilities=["classification"],
            created_at=now,
        ))
        nodes.approve_node(
            "app-worker",
            expected_version=node.trust.version,
            approved_by="persistence-admin",
            allowed_data_classes=[INTERNAL],
            expires_at=now + timedelta(hours=1),
        )
        nodes.update_runtime("app-worker", ResourceSnapshot(
            gpu_metrics_available=False,
            cpu_usage=8,
            memory_usage=12,
            latency_ms=3,
            collected_at=now,
        ))
        tasks = app.state.task_service
        dispatcher = app.state.execution_dispatcher
        task = tasks.submit_task(TaskRequest(
            task_type=TaskType.CLASSIFICATION,
            data_class=INTERNAL,
            required_capabilities=["classification"],
            payload={"text": "app persistence"},
        ))
        scheduled = dispatcher.schedule_next()
        offer = dispatcher.get_offer(task.task_id)
        assert scheduled is not None and offer is not None
        dispatcher.start(offer.task_id, offer.attempt_id, offer.worker_id)
        receipt = dispatcher.submit_result(
            "app-worker",
            ExecutionResponse(
                attempt_id=offer.attempt_id,
                task_id=offer.task_id,
                controller_epoch=offer.controller_epoch,
                success=True,
                output={"answer": "app-ok"},
            ),
        )

        repository = app.state.repository
        assert repository.get_attempt(
            offer.attempt_id
        ).status is AttemptStatus.COMPLETED
        assert repository.get_receipt(offer.attempt_id) == receipt
        assert repository.get_task(task.task_id).status is TaskStatus.COMPLETED

    assert app.state.database.connected is False

# Stage 4.6.4.1 — durable receipt and registry lifecycle invariants


def completed_execution_snapshots(
    running_task: TaskRecord,
    running_attempt: ExecutionAttempt,
    digest: str,
    accepted_at: datetime,
) -> tuple[TaskRecord, ExecutionAttempt, ResultReceipt]:
    task = running_task.with_updates(
        status=TaskStatus.COMPLETED,
        task_version=running_task.task_version + 1,
        finished_at=accepted_at,
        result=TaskResult(
            task_id=running_task.task_id,
            node_id=running_attempt.worker_id,
            status=TaskStatus.COMPLETED,
            success=True,
            output={"answer": "ok"},
            created_at=accepted_at,
        ),
    )
    attempt = running_attempt.with_updates(
        status=AttemptStatus.COMPLETED,
        finished_at=accepted_at,
        result_digest=digest,
    )
    receipt = ResultReceipt(
        attempt_id=attempt.attempt_id,
        task_id=attempt.task_id,
        worker_id=attempt.worker_id,
        controller_epoch=attempt.controller_epoch,
        status=TaskStatus.COMPLETED,
        task_version=task.task_version,
        result_digest=digest,
        accepted_at=accepted_at,
    )
    return task, attempt, receipt


@pytest.mark.parametrize("status", [AttemptStatus.OFFERED, AttemptStatus.RUNNING])
def test_repository_rejects_standalone_receipt_for_active_attempt(harness, status):
    scheduled, offer = harness.schedule()
    if status is AttemptStatus.RUNNING:
        task, attempt = harness.start(offer)
    else:
        task = scheduled
        attempt = harness.attempts.get_attempt(offer.attempt_id)
    receipt = ResultReceipt(
        attempt_id=attempt.attempt_id,
        task_id=attempt.task_id,
        worker_id=attempt.worker_id,
        controller_epoch=attempt.controller_epoch,
        status=TaskStatus.COMPLETED,
        task_version=task.task_version + 1,
        result_digest=response_for(offer).result_digest(),
        accepted_at=harness.clock.now,
    )

    with pytest.raises(RepositoryDataError):
        harness.repository.save_receipt(receipt)

    assert harness.repository.get_attempt(attempt.attempt_id) == attempt
    assert harness.repository.get_task(task.task_id) == task
    assert harness.repository.get_receipt(attempt.attempt_id) is None


@pytest.mark.parametrize("task_change", ["status", "version", "selection", "result"])
def test_repository_rejects_receipt_with_inconsistent_terminal_task(harness, task_change):
    _, offer = harness.schedule()
    running_task, running_attempt = harness.start(offer)
    task, attempt, receipt = completed_execution_snapshots(
        running_task, running_attempt, response_for(offer).result_digest(),
        harness.clock.now,
    )
    match task_change:
        case "status":
            task = task.with_updates(status=TaskStatus.RUNNING, finished_at=None, result=None)
        case "version":
            task = task.with_updates(task_version=task.task_version + 1)
        case "selection":
            task = task.with_updates(selected_trust_version=task.selected_trust_version + 1)
        case "result":
            task = task.with_updates(result=None)
    harness.repository.update_attempt(attempt, expected_status=AttemptStatus.RUNNING)
    harness.repository.update_task(task, running_task.task_version)

    with pytest.raises(RepositoryDataError):
        harness.repository.save_receipt(receipt)

    assert harness.repository.get_attempt(attempt.attempt_id) == attempt
    assert harness.repository.get_task(task.task_id) == task
    assert harness.repository.get_receipt(attempt.attempt_id) is None


@pytest.mark.parametrize("terminal_attempt", [False, True])
def test_matching_orphan_receipt_does_not_publish_a_result(harness, terminal_attempt):
    from backend.services.attempt_registry import ExecutionPublicationError

    _, offer = harness.schedule()
    running_task, running_attempt = harness.start(offer)
    response = response_for(offer)
    _, attempt, receipt = completed_execution_snapshots(
        running_task, running_attempt, response.result_digest(), harness.clock.now,
    )
    reservation = harness.reservations.get(attempt.attempt_id)
    assert reservation is not None
    if terminal_attempt:
        harness.repository.update_attempt(attempt, expected_status=AttemptStatus.RUNNING)

    # Simulate a legacy row written without a matching terminal transaction.
    harness.repository.execute(
        """INSERT INTO receipts (attempt_id, task_id, worker_id, controller_epoch,
        status, task_version, result_digest, accepted_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
        (
            str(receipt.attempt_id), receipt.task_id, receipt.worker_id,
            str(receipt.controller_epoch), receipt.status.value, receipt.task_version,
            receipt.result_digest, receipt.accepted_at.isoformat(),
        ),
    )

    expected_error = ExecutionPublicationError if terminal_attempt else RepositoryDataError
    with pytest.raises(expected_error):
        harness.dispatcher.submit_result(WORKER_ID, response)

    assert harness.repository.get_receipt(attempt.attempt_id) == receipt
    expected_attempt = attempt if terminal_attempt else running_attempt
    assert harness.repository.get_attempt(attempt.attempt_id) == expected_attempt
    assert harness.repository.get_task(running_task.task_id) == running_task
    assert harness.attempts.get_receipt(attempt.attempt_id) is None
    assert harness.attempts.get_attempt(attempt.attempt_id) == running_attempt
    assert harness.tasks.get_task(running_task.task_id) == running_task
    assert harness.reservations.get(attempt.attempt_id) == reservation
    assert harness.reservations.releases == []


def test_repository_receipt_retry_is_read_only_and_rejects_conflicting_digest(harness):
    from backend.database.repository import RepositoryResultConflict

    _, offer = harness.schedule()
    running_task, running_attempt = harness.start(offer)
    response = response_for(offer)
    task, attempt, receipt = completed_execution_snapshots(
        running_task, running_attempt, response.result_digest(), harness.clock.now,
    )
    expected_version = running_task.task_version
    first = harness.repository.finalize_result_with_task(
        receipt, attempt, task, expected_task_version=expected_version,
    )

    later = harness.clock.now + timedelta(seconds=1)
    retry_task, retry_attempt, retry_receipt = completed_execution_snapshots(
        running_task, running_attempt, response.result_digest(), later,
    )
    assert harness.repository.finalize_result_with_task(
        retry_receipt, retry_attempt, retry_task, expected_task_version=expected_version,
    ) == first == receipt

    changed_digest = response_for(offer, output={"answer": "different"}).result_digest()
    retry_task, retry_attempt, retry_receipt = completed_execution_snapshots(
        running_task, running_attempt, changed_digest, later,
    )
    with pytest.raises(RepositoryResultConflict):
        harness.repository.finalize_result_with_task(
            retry_receipt, retry_attempt, retry_task, expected_task_version=expected_version,
        )
    assert harness.repository.get_task(task.task_id) == task
    assert harness.repository.get_attempt(attempt.attempt_id) == attempt
    assert harness.repository.list_receipts() == [first]


def test_cached_receipt_requires_consistent_durable_records(harness):
    _, offer = harness.schedule()
    harness.start(offer)
    response = response_for(offer)
    accepted = harness.dispatcher.submit_result(WORKER_ID, response)
    completed_task = harness.tasks.get_task(offer.task_id)
    completed_attempt = harness.attempts.get_attempt(offer.attempt_id)
    harness.repository.execute(
        "UPDATE tasks SET task_version = task_version + 1 WHERE task_id = ?",
        (offer.task_id,),
    )

    with pytest.raises(RepositoryDataError):
        harness.dispatcher.submit_result(WORKER_ID, response)

    assert harness.attempts.get_receipt(offer.attempt_id) == accepted
    assert harness.tasks.get_task(offer.task_id) == completed_task
    assert harness.attempts.get_attempt(offer.attempt_id) == completed_attempt
    assert harness.repository.get_receipt(offer.attempt_id) == accepted
    assert harness.reservations.releases == [offer.attempt_id]


def test_durable_duplicate_cannot_publish_different_terminal_snapshots(harness):
    from backend.services.attempt_registry import ExecutionPublicationError

    _, offer = harness.schedule()
    running_task, running_attempt = harness.start(offer)
    response = response_for(offer)
    task, attempt, receipt = completed_execution_snapshots(
        running_task, running_attempt, response.result_digest(), harness.clock.now,
    )
    reservation = harness.reservations.get(offer.attempt_id)
    assert reservation is not None
    harness.repository.finalize_result_with_task(
        receipt, attempt, task, expected_task_version=running_task.task_version,
    )
    harness.clock.now += timedelta(seconds=1)

    with pytest.raises(ExecutionPublicationError):
        harness.dispatcher.submit_result(WORKER_ID, response)

    assert harness.repository.get_receipt(offer.attempt_id) == receipt
    assert harness.repository.get_attempt(offer.attempt_id) == attempt
    assert harness.repository.get_task(offer.task_id) == task
    assert harness.attempts.get_receipt(offer.attempt_id) is None
    assert harness.attempts.get_attempt(offer.attempt_id) == running_attempt
    assert harness.tasks.get_task(offer.task_id) == running_task
    assert harness.reservations.get(offer.attempt_id) == reservation
    assert harness.reservations.releases == []


@pytest.mark.parametrize("operation", ["create", "start", "close", "finalize"])
@pytest.mark.parametrize("callback_kind", ["missing", "commit_only"])
def test_persistent_attempt_operations_require_a_persistence_callback(
    harness, operation, callback_kind,
):
    callback_calls = []
    kwargs = {}
    if callback_kind == "commit_only":
        kwargs["commit"] = lambda: callback_calls.append(operation)
    if operation == "create":
        task = harness.enqueue()
        attempt = make_attempt(task.task_id).with_updates(
            controller_epoch=harness.attempts.controller_epoch,
        )
    else:
        task, offer = harness.schedule()
        attempt = harness.attempts.get_attempt(offer.attempt_id)
        if operation == "finalize":
            task, attempt = harness.start(offer)
            _, _, receipt = completed_execution_snapshots(
                task, attempt, response_for(offer).result_digest(), harness.clock.now,
            )
    with pytest.raises(ValueError, match="requires a persistence callback"):
        if operation == "create":
            harness.attempts.create_attempt(attempt, **kwargs)
        elif operation == "start":
            harness.attempts.start_attempt(attempt.attempt_id, harness.clock.now, **kwargs)
        elif operation == "close":
            harness.attempts.close_attempt(
                attempt.attempt_id, AttemptStatus.CANCELLED, harness.clock.now, **kwargs,
            )
        else:
            harness.attempts.finalize_result(receipt, **kwargs)

    assert callback_calls == []
    expected = None if operation == "create" else attempt
    assert harness.attempts.get_for_task(task.task_id) == expected
    assert harness.repository.get_attempt(attempt.attempt_id) == expected
    assert harness.attempts.get_receipt(attempt.attempt_id) is None
    assert harness.repository.get_receipt(attempt.attempt_id) is None
    assert harness.tasks.get_task(task.task_id) == task
    assert harness.repository.get_task(task.task_id) == task


def test_dispatcher_persistence_callbacks_write_each_lifecycle_change_once(
    harness, monkeypatch,
):
    from unittest.mock import Mock

    writes = {}
    for name in (
        "_insert_attempt_row", "_update_attempt_row", "_insert_receipt_row",
        "_write_task_update",
    ):
        writes[name] = Mock(wraps=getattr(harness.repository, name))
        monkeypatch.setattr(harness.repository, name, writes[name])

    _, offer = harness.schedule()
    harness.start(offer)
    response = response_for(offer)
    accepted = harness.dispatcher.submit_result(WORKER_ID, response)
    assert harness.dispatcher.submit_result(WORKER_ID, response) == accepted

    assert writes["_insert_attempt_row"].call_count == 1
    assert writes["_update_attempt_row"].call_count == 2
    assert writes["_insert_receipt_row"].call_count == 1
    statuses = [call.args[0].status for call in writes["_write_task_update"].call_args_list]
    assert statuses == [
        TaskStatus.FILTERING, TaskStatus.SCHEDULED, TaskStatus.RUNNING,
        TaskStatus.COMPLETED,
    ]
    assert harness.attempts.get_receipt(offer.attempt_id) == accepted
    assert harness.repository.get_receipt(offer.attempt_id) == accepted
    assert harness.reservations.releases == [offer.attempt_id]


# Persistence integrity hardening: authorization ordering and cancellation


def _gpu_heartbeat(harness, worker_id, *, cpu_usage=10):
    return harness.nodes.update_runtime(
        worker_id,
        ResourceSnapshot(
            gpu_metrics_available=True,
            gpu_usage=10,
            gpu_memory_total_mib=8192,
            gpu_memory_used_mib=1024,
            cpu_usage=cpu_usage,
            memory_usage=20,
            latency_ms=5,
            collected_at=harness.clock.now,
        ),
    )


def _enqueue_gpu_task(harness, task_id, worker_id):
    registered = harness.nodes.register(NodeIdentity(
        node_id=worker_id,
        name="Persistent GPU Worker",
        node_type=NodeType.LOCAL_GPU,
        endpoint="http://127.0.0.1:9704",
        capabilities=["classification"],
        created_at=harness.clock.now,
    ))
    harness.nodes.approve_node(
        worker_id,
        expected_version=registered.trust.version,
        approved_by="persistence-admin",
        allowed_data_classes=[INTERNAL],
        expires_at=harness.clock.now + timedelta(hours=1),
    )
    _gpu_heartbeat(harness, worker_id)
    return harness.tasks.submit_task(TaskRequest(
        task_id=task_id,
        task_type=TaskType.CLASSIFICATION,
        data_class=INTERNAL,
        required_capabilities=["classification"],
        requires_gpu=True,
        min_gpu_memory_gb=2,
        payload={"text": "persistent GPU execution"},
        created_at=harness.clock.now,
    ))


def _schedule_gpu_task(harness, task_id, worker_id="worker-persist-gpu"):
    _enqueue_gpu_task(harness, task_id, worker_id)
    scheduled = harness.dispatcher.schedule_next()
    assert scheduled.task_id == task_id
    offer = harness.dispatcher.get_offer(task_id)
    assert offer is not None
    assert offer.worker_id == worker_id
    assert harness.reservations.reserved_gpu_memory_gb(worker_id) == 2
    return scheduled, offer


def _start_over_wire(harness, offer):
    return harness.dispatcher.start_http(
        offer.task_id, offer.attempt_id, offer.worker_id,
        controller_epoch=offer.controller_epoch,
    )


def test_persistent_start_bounded_by_sqlite_writer_timeout(harness):
    task, offer = _schedule_gpu_task(harness, "task-db-writer-timeout")
    before = harness.dispatcher.get_execution_snapshot(task.task_id)
    db = harness.repository.database
    db.execute("PRAGMA busy_timeout = 25")

    blocker = sqlite3.connect(db.path)
    try:
        blocker.execute("BEGIN IMMEDIATE")
        with ThreadPoolExecutor(max_workers=1) as pool:
            start = pool.submit(_start_over_wire, harness, offer)
            try:
                with pytest.raises(DatabaseTransactionError, match="begin"):
                    start.result(timeout=3)
            finally:
                blocker.rollback()
    finally:
        blocker.close()

    current = harness.dispatcher.get_execution_snapshot(task.task_id)
    assert current == before
    assert harness.repository.get_task(task.task_id) == before.task
    assert harness.repository.get_attempt(offer.attempt_id) == before.attempt
    assert harness.reservations.reserved_gpu_memory_gb(offer.worker_id) == 2
    assert harness.reservations.releases == []

    assert _start_over_wire(harness, offer)
    running = harness.dispatcher.get_execution_snapshot(task.task_id)
    assert running.task.status is TaskStatus.RUNNING
    assert running.attempt.status is AttemptStatus.RUNNING
    assert harness.repository.get_task(task.task_id) == running.task
    assert harness.repository.get_attempt(offer.attempt_id) == running.attempt


def test_persistent_runtime_trust_start_and_cancel_race(harness):
    for round_number in range(8):
        task, offer = _schedule_gpu_task(
            harness, f"task-coordination-{round_number}",
            f"worker-coordination-{round_number}",
        )
        gate = Barrier(4, timeout=5)

        def start():
            gate.wait()
            try:
                return _start_over_wire(harness, offer)
            except ExecutionDenied as error:
                return error

        def cancel():
            gate.wait()
            try:
                return harness.dispatcher.cancel(task.task_id, task.task_version)
            except TaskVersionConflict as error:
                return error

        def heartbeat():
            gate.wait()
            return _gpu_heartbeat(harness, offer.worker_id, cpu_usage=17)

        def revoke():
            gate.wait()
            return harness.nodes.revoke_node(
                offer.worker_id,
                expected_version=offer.selected_trust_version,
                revoked_by="persistence-admin",
                reason="concurrent persistence integrity test",
            )

        with ThreadPoolExecutor(max_workers=4) as pool:
            futures = [pool.submit(operation) for operation in (start, cancel, heartbeat, revoke)]
            granted, cancelled, heartbeat_node, revoked_node = (
                future.result(timeout=5) for future in futures
            )

        node = harness.nodes.get(offer.worker_id)
        assert node.trust.status is TrustStatus.REVOKED
        assert node.trust.version == offer.selected_trust_version + 1
        assert node.trust == revoked_node.trust
        assert node.runtime == heartbeat_node.runtime
        assert node.runtime.cpu_usage == 17
        assert harness.repository.get_node(offer.worker_id) == node

        if isinstance(granted, ExecutionDenied):
            assert granted.reason_code in {"attempt_not_offered", "trust_status_not_trusted"}
            assert cancelled.status is TaskStatus.CANCELLED
            assert cancelled.started_at is None
            assert cancelled.task_version == task.task_version + 1
        else:
            assert isinstance(granted, bytes)
            assert isinstance(cancelled, TaskVersionConflict)
            running = harness.dispatcher.get_execution_snapshot(task.task_id)
            assert running.task.status is TaskStatus.RUNNING
            assert running.task.task_version == task.task_version + 1
            assert running.attempt.status is AttemptStatus.RUNNING
            assert harness.reservations.reserved_gpu_memory_gb(offer.worker_id) == 2
            cancelled = harness.dispatcher.cancel(task.task_id, running.task.task_version)
            assert cancelled.started_at == running.task.started_at
            assert cancelled.task_version == task.task_version + 2

        with pytest.raises(ExecutionDenied):
            _start_over_wire(harness, offer)
        terminal = harness.dispatcher.get_execution_snapshot(task.task_id)
        assert terminal.task == cancelled == harness.repository.get_task(task.task_id)
        assert terminal.attempt.status is AttemptStatus.CANCELLED
        assert terminal.attempt == harness.repository.get_attempt(offer.attempt_id)
        assert harness.reservations.get(offer.attempt_id) is None
        assert harness.reservations.releases.count(offer.attempt_id) == 1


def test_persistent_revocation_blocks_start_of_still_offered_attempt(harness):
    task, offer = _schedule_gpu_task(harness, "task-revoked-while-offered")
    before = harness.dispatcher.get_execution_snapshot(task.task_id)
    revoked = harness.nodes.revoke_node(
        offer.worker_id,
        expected_version=offer.selected_trust_version,
        revoked_by="persistence-admin",
        reason="revoked before Start",
    )
    assert harness.repository.get_node(offer.worker_id).trust == revoked.trust

    with pytest.raises(ExecutionDenied, match="trust_status_not_trusted"):
        _start_over_wire(harness, offer)

    assert harness.dispatcher.get_execution_snapshot(task.task_id) == before
    assert harness.repository.get_task(task.task_id) == before.task
    assert harness.repository.get_attempt(offer.attempt_id) == before.attempt
    assert harness.reservations.reserved_gpu_memory_gb(offer.worker_id) == 2
    assert harness.reservations.releases == []


def test_persistent_repeated_cancel_returns_original_snapshot(harness):
    task, offer = _schedule_gpu_task(harness, "task-repeat-cancel")
    cancelled = harness.dispatcher.cancel(task.task_id, task.task_version)
    attempt = harness.attempts.get_attempt(offer.attempt_id)
    assert cancelled.status is TaskStatus.CANCELLED
    assert cancelled.task_version == task.task_version + 1
    assert attempt.status is AttemptStatus.CANCELLED

    harness.clock.now += timedelta(seconds=1)
    assert harness.dispatcher.cancel(task.task_id, task.task_version) == cancelled
    assert harness.dispatcher.cancel(task.task_id, cancelled.task_version) == cancelled
    assert harness.tasks.get_task(task.task_id) == harness.repository.get_task(task.task_id) == cancelled
    assert harness.attempts.get_attempt(offer.attempt_id) == harness.repository.get_attempt(offer.attempt_id) == attempt
    assert harness.reservations.releases == [offer.attempt_id]


def test_persistent_repeated_queued_cancel_returns_original_snapshot(harness):
    queued = harness.enqueue("task-repeat-queued-cancel")

    cancelled = harness.dispatcher.cancel(queued.task_id, queued.task_version)
    again = harness.dispatcher.cancel(queued.task_id, queued.task_version)

    assert again == cancelled == harness.repository.get_task(queued.task_id)
    assert again.status is TaskStatus.CANCELLED
    assert again.task_version == queued.task_version + 1
    assert harness.attempts.get_for_task(queued.task_id) is None
    assert harness.repository.list_queue_entries() == []
    assert harness.reservations.releases == []


def test_persistent_concurrent_cancel_commits_once(harness, monkeypatch):
    task, offer = _schedule_gpu_task(harness, "task-concurrent-cancel")
    gate = Barrier(4, timeout=5)
    commits = []
    persist = harness.repository.close_attempt_with_task

    def count_commit(*args, **kwargs):
        result = persist(*args, **kwargs)
        commits.append(result)
        return result

    def cancel():
        gate.wait()
        return harness.dispatcher.cancel(task.task_id, task.task_version)

    monkeypatch.setattr(harness.repository, "close_attempt_with_task", count_commit)
    with ThreadPoolExecutor(max_workers=4) as pool:
        futures = [pool.submit(cancel) for _ in range(4)]
        snapshots = [t.result(timeout=5) for t in futures]

    current = harness.dispatcher.get_execution_snapshot(task.task_id)
    assert snapshots == [current.task] * 4
    assert current.task.status is TaskStatus.CANCELLED
    assert current.task.task_version == task.task_version + 1
    assert current.attempt.status is AttemptStatus.CANCELLED
    assert harness.repository.get_task(task.task_id) == current.task
    assert harness.repository.get_attempt(offer.attempt_id) == current.attempt
    assert len(commits) == 1
    assert harness.reservations.releases == [offer.attempt_id]


@pytest.mark.parametrize("terminal_status", [
    AttemptStatus.COMPLETED, AttemptStatus.FAILED, AttemptStatus.EXPIRED,
])
def test_persistent_cancel_preserves_other_terminal_states(harness, terminal_status):
    task, offer = harness.schedule("task-terminal-cancel")
    if terminal_status is AttemptStatus.EXPIRED:
        harness.clock.now += ATTEMPT_TTL + timedelta(seconds=1)
        harness.dispatcher.expire_attempts()
    else:
        harness.start(offer)
        successful = terminal_status is AttemptStatus.COMPLETED
        harness.dispatcher.submit_result(offer.worker_id, response_for(
            offer, success=successful,
            error_code=None if successful else "handler_failed",
        ))
    before = harness.dispatcher.get_execution_snapshot(task.task_id)
    assert before.attempt.status is terminal_status

    with pytest.raises(InvalidTaskTransition):
        harness.dispatcher.cancel(task.task_id, before.task.task_version)

    assert harness.dispatcher.get_execution_snapshot(task.task_id) == before
    assert harness.repository.get_task(task.task_id) == before.task
    assert harness.repository.get_attempt(offer.attempt_id) == before.attempt
    assert harness.repository.get_receipt(offer.attempt_id) == before.receipt
    assert harness.reservations.releases == [offer.attempt_id]


class _FailNextAttemptPublication(dict):
    def __init__(self, current, on_failure):
        super().__init__(current)
        self.on_failure = on_failure

    def __setitem__(self, attempt_id, attempt):
        if self.on_failure is not None:
            on_failure = self.on_failure
            self.on_failure = None
            on_failure(attempt)
            raise RuntimeError("simulated attempt publication failure")
        super().__setitem__(attempt_id, attempt)


def _assert_quarantined_schedule_keeps_next_task_queued(harness, attempt):
    with pytest.raises(ExecutionPublicationError):
        harness.dispatcher.get_execution_snapshot(attempt.task_id)
    with pytest.raises(ExecutionPublicationError):
        harness.dispatcher.get_offer_for_worker(attempt.worker_id)
    with pytest.raises(ExecutionPublicationError):
        harness.dispatcher.start(attempt.task_id, attempt.attempt_id, attempt.worker_id)

    next_task = harness.enqueue("task-queued-after-publication-failure")
    with pytest.raises(ExecutionPublicationError):
        harness.dispatcher.schedule_next()
    assert harness.tasks.get_task(next_task.task_id) == next_task
    assert harness.repository.get_task(next_task.task_id) == next_task


@pytest.mark.parametrize("fault", ["attempt_publication", "repository_return"])
def test_persistent_schedule_after_commit_failure_retains_gpu_reservation(
    harness, monkeypatch, fault,
):
    worker_id = "worker-persist-gpu"
    task = _enqueue_gpu_task(harness, "task-schedule-post-commit", worker_id)
    observed = []

    def capture_committed_rows(attempt):
        observed.append((
            harness.repository.get_task(attempt.task_id),
            harness.repository.get_attempt(attempt.attempt_id),
        ))

    if fault == "attempt_publication":
        monkeypatch.setattr(harness.attempts, "_attempts", _FailNextAttemptPublication(
            harness.attempts._attempts, capture_committed_rows,
        ))
    else:
        persist = harness.repository.save_attempt_with_task

        def persist_and_fail(attempt, *args, **kwargs):
            persist(attempt, *args, **kwargs)
            capture_committed_rows(attempt)
            raise RuntimeError("simulated failure after schedule transaction committed")

        monkeypatch.setattr(harness.repository, "save_attempt_with_task", persist_and_fail)

    with pytest.raises(ExecutionPublicationError):
        harness.dispatcher.schedule_next()

    [(durable_task, durable_attempt)] = observed
    assert durable_task.status is TaskStatus.SCHEDULED
    assert durable_task.selected_node_id == durable_attempt.worker_id == worker_id
    assert durable_task.selected_trust_version == durable_attempt.selected_trust_version
    assert durable_attempt.status is AttemptStatus.OFFERED
    assert harness.reservations.reserved_gpu_memory_gb(worker_id) == 2
    assert harness.reservations.releases == []
    _assert_quarantined_schedule_keeps_next_task_queued(harness, durable_attempt)
    assert harness.repository.get_task(task.task_id) == durable_task
    assert harness.repository.get_attempt(durable_attempt.attempt_id) == durable_attempt


def test_persistent_result_after_commit_failure_quarantines_execution(
    harness, monkeypatch,
):
    task, offer = _schedule_gpu_task(harness, "task-result-post-commit")
    harness.start(offer)
    response = response_for(offer)
    observed = []

    def capture_committed_rows(attempt):
        observed.append((
            harness.repository.get_task(attempt.task_id),
            harness.repository.get_attempt(attempt.attempt_id),
            harness.repository.get_receipt(attempt.attempt_id),
        ))

    monkeypatch.setattr(harness.attempts, "_attempts", _FailNextAttemptPublication(
        harness.attempts._attempts, capture_committed_rows,
    ))
    with pytest.raises(ExecutionPublicationError):
        harness.dispatcher.submit_result(offer.worker_id, response)

    [(durable_task, durable_attempt, durable_receipt)] = observed
    assert durable_task.status is TaskStatus.COMPLETED
    assert durable_attempt.status is AttemptStatus.COMPLETED
    assert durable_receipt.status is TaskStatus.COMPLETED
    assert durable_receipt.result_digest == durable_attempt.result_digest
    assert harness.reservations.reserved_gpu_memory_gb(offer.worker_id) == 2
    assert harness.reservations.releases == []

    with pytest.raises(ExecutionPublicationError):
        harness.dispatcher.submit_result(offer.worker_id, response)
    with pytest.raises(ExecutionPublicationError):
        harness.dispatcher.cancel(task.task_id, durable_task.task_version)
    _assert_quarantined_schedule_keeps_next_task_queued(harness, durable_attempt)
    assert harness.repository.get_task(task.task_id) == durable_task
    assert harness.repository.get_attempt(offer.attempt_id) == durable_attempt
    assert harness.repository.get_receipt(offer.attempt_id) == durable_receipt
