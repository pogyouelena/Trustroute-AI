"""Focused tests for Stage 4.6.5.2 atomic Controller recovery."""

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from uuid import UUID, uuid4

import pytest

from backend.database.db import DatabaseTransactionError
from backend.database.repository import (
    CONTROLLER_RESTART_EXECUTION_STATE_UNKNOWN,
    ControllerRecoveryCommitUncertain,
    ControllerRecoverySnapshot,
    RepositoryDataError,
    RepositoryError,
    SQLiteRepository,
)
from backend.models.execution import (
    AttemptStatus,
    ExecutionAttempt,
    ExecutionResponse,
    ResultReceipt,
)
from backend.models.identity import NodeIdentity, NodeType
from backend.models.result import TaskResult
from backend.models.runtime_state import ResourceSnapshot
from backend.models.task import TaskRequest, TaskStatus, TaskType
from backend.models.task_record import TaskRecord
from backend.models.trust_state import DataClassification
from backend.nodes.registry import NodeRegistry
from backend.scheduler.engine import SchedulerEngine
from backend.scheduler.router import SchedulerRouter
from backend.scheduler.scorer import SchedulerScorer
from backend.security.task_encryption import (
    TASK_ENCRYPTION_KEY_ENV,
    TaskCipher,
    generate_task_encryption_key,
)
from backend.services.attempt_registry import AttemptRegistry
from backend.services.execution import ExecutionDispatcher
from backend.tasks.registry import TaskRegistry
from backend.tasks.service import TaskService
from backend.tasks.task_queue import TaskQueue


WORKER_ID = "worker-recovery"
INTERNAL = DataClassification.INTERNAL
NOW = datetime.now(timezone.utc).replace(microsecond=0)
ATTEMPT_TTL = timedelta(minutes=5)


class Clock:
    def __init__(self, now: datetime):
        self.now = now

    def __call__(self) -> datetime:
        return self.now


@dataclass
class RecoveryHarness:
    repository: SQLiteRepository
    tasks: TaskService
    nodes: NodeRegistry
    attempts: AttemptRegistry
    dispatcher: ExecutionDispatcher
    clock: Clock
    cipher: TaskCipher
    key: str

    def register_worker(self, worker_id: str = WORKER_ID):
        node = self.nodes.register(NodeIdentity(
            node_id=worker_id,
            name="Recovery Worker",
            node_type=NodeType.EDGE_WORKER,
            endpoint="http://127.0.0.1:9710",
            capabilities=["classification"],
            created_at=self.clock.now,
        ))
        node = self.nodes.approve_node(
            worker_id,
            expected_version=node.trust.version,
            approved_by="recovery-admin",
            allowed_data_classes=[INTERNAL],
            expires_at=self.clock.now + timedelta(hours=1),
        )
        return self.nodes.update_runtime(
            worker_id,
            ResourceSnapshot(
                gpu_metrics_available=False,
                cpu_usage=9,
                memory_usage=15,
                latency_ms=4,
                collected_at=self.clock.now,
            ),
        )

    def submit(
        self,
        task_id: str,
        *,
        priority: int = 5,
        payload_marker: str = "payload",
    ) -> TaskRecord:
        return self.tasks.submit_task(TaskRequest(
            task_id=task_id,
            task_type=TaskType.CLASSIFICATION,
            data_class=INTERNAL,
            required_capabilities=["classification"],
            priority=priority,
            payload={"text": payload_marker},
            created_at=self.clock.now,
        ))

    def schedule(self, task_id: str, *, priority: int = 5):
        task = self.submit(task_id, priority=priority)
        scheduled = self.dispatcher.schedule_next()
        assert scheduled is not None
        offer = self.dispatcher.get_offer(task.task_id)
        assert offer is not None
        return task, scheduled, offer

    def start(self, task_id: str, *, priority: int = 5):
        task, scheduled, offer = self.schedule(
            task_id, priority=priority,
        )
        self.dispatcher.start(offer.task_id, offer.attempt_id, offer.worker_id)
        return task, scheduled, offer

    def result(
        self,
        offer,
        *,
        success: bool = True,
        output=None,
        error_code: str | None = None,
    ) -> ResultReceipt:
        return self.dispatcher.submit_result(
            offer.worker_id,
            ExecutionResponse(
                attempt_id=offer.attempt_id,
                task_id=offer.task_id,
                controller_epoch=offer.controller_epoch,
                success=success,
                output=(
                    output
                    if output is not None
                    else ({"answer": "ok"} if success else None)
                ),
                latency_ms=5,
                error_code=error_code,
            ),
        )


@pytest.fixture
def harness(tmp_path) -> RecoveryHarness:
    key = generate_task_encryption_key()
    cipher = TaskCipher.from_env({TASK_ENCRYPTION_KEY_ENV: key})
    database_url = f"sqlite:///{(tmp_path / 'recovery.db').as_posix()}"
    repository = SQLiteRepository.from_url(
        database_url, task_cipher=cipher,
    )
    repository.initialize()
    clock = Clock(NOW)
    nodes = NodeRegistry(repository=repository, clock=lambda: 0.0)
    tasks = TaskService(
        TaskRegistry(repository=repository),
        TaskQueue(),
        repository=repository,
    )
    attempts = AttemptRegistry(repository=repository)
    dispatcher = ExecutionDispatcher(
        task_service=tasks,
        node_registry=nodes,
        scheduler_engine=SchedulerEngine(),
        scheduler_scorer=SchedulerScorer(),
        scheduler_router=SchedulerRouter(),
        attempt_registry=attempts,
        clock=clock,
        attempt_ttl=ATTEMPT_TTL,
        repository=repository,
    )
    persistent = RecoveryHarness(
        repository, tasks, nodes, attempts, dispatcher, clock, cipher, key,
    )
    persistent.register_worker()
    try:
        yield persistent
    finally:
        repository.close()


def terminal_result(
    task_id: str,
    *,
    status: TaskStatus = TaskStatus.COMPLETED,
    node_id: str | None = None,
) -> TaskResult:
    return TaskResult(
        task_id=task_id,
        node_id=node_id,
        status=status,
        success=status is TaskStatus.COMPLETED,
        output={"answer": "historical"},
        created_at=NOW + timedelta(seconds=1),
    )


def save_terminal_task(
    repository: SQLiteRepository,
    task_id: str,
    status: TaskStatus,
    *,
    result: TaskResult | None = None,
    error_code: str | None = None,
    task_version: int = 1,
) -> TaskRecord:
    record = TaskRecord(
        request=TaskRequest(
            task_id=task_id,
            task_type=TaskType.CLASSIFICATION,
            data_class=INTERNAL,
            required_capabilities=["classification"],
            payload={"text": "historical"},
            created_at=NOW,
        ),
        status=status,
        created_at=NOW,
        updated_at=NOW + timedelta(seconds=1),
        finished_at=NOW + timedelta(seconds=2),
        result=result,
        error_code=error_code,
        task_version=task_version,
    )
    repository.save_task(record)
    return record


def persisted_state(repository: SQLiteRepository):
    return (
        tuple(
            task.model_dump(mode="json")
            for task in repository.load_tasks()
        ),
        tuple(
            (entry.task_id, entry.priority, entry.sequence,
             entry.enqueued_at.isoformat())
            for entry in repository.load_pending_queue()
        ),
        tuple(
            attempt.model_dump(mode="json")
            for attempt in repository.load_attempts()
        ),
        tuple(
            receipt.model_dump(mode="json")
            for receipt in repository.list_receipts()
        ),
        repository.get_controller_state(),
    )


def raw_attempt_values(
    task_id: str,
    *,
    attempt_id: UUID | None = None,
    worker_id: str = WORKER_ID,
    controller_epoch: UUID | None = None,
    status: str = "offered",
    created_at: str | None = None,
    started_at: str | None = None,
    finished_at: str | None = None,
    expires_at: str | None = None,
    result_digest: str | None = None,
) -> tuple:
    return (
        str(attempt_id or uuid4()),
        task_id,
        worker_id,
        str(controller_epoch or uuid4()),
        0,
        status,
        created_at or (NOW + timedelta(seconds=3)).isoformat(),
        started_at,
        finished_at,
        expires_at or (NOW + timedelta(minutes=5)).isoformat(),
        result_digest,
    )


def insert_raw_attempt(
    repository: SQLiteRepository,
    values: tuple,
) -> UUID:
    repository.execute(
        """
        INSERT INTO attempts (
            attempt_id, task_id, worker_id, controller_epoch,
            selected_trust_version, status, created_at, started_at,
            finished_at, expires_at, result_digest
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        values,
    )
    return UUID(values[0])


def expect_integrity_failure(harness: RecoveryHarness):
    with pytest.raises(RepositoryDataError):
        harness.repository.recover_controller_state()
    assert harness.repository.get_controller_state() is None


# ======================================
# A. Epoch and transaction
# ======================================


def test_first_recovery_creates_one_epoch(harness):
    snapshot = harness.repository.recover_controller_state()

    state = harness.repository.get_controller_state()
    assert isinstance(snapshot, ControllerRecoverySnapshot)
    assert snapshot.previous_controller_epoch is None
    assert snapshot.controller_epoch == state.epoch
    assert snapshot.recovered_at == state.started_at
    assert harness.repository.fetchall(
        "SELECT id, epoch, started_at, previous_epoch FROM controller_state"
    ) == [(1, str(state.epoch), state.started_at.isoformat(), None)]
    assert snapshot.tasks == ()
    assert snapshot.queue_entries == ()
    assert snapshot.recovered_queued_task_count == 0
    assert snapshot.failed_interrupted_task_count == 0
    assert snapshot.closed_active_attempt_count == 0


def test_recovery_with_existing_epoch_preserves_previous_chain(harness):
    initial = harness.repository.initialize_controller_epoch()

    first = harness.repository.recover_controller_state()
    first_state = harness.repository.get_controller_state()
    assert first.previous_controller_epoch == initial.epoch
    assert first_state.previous_epoch == initial.epoch
    assert first_state.epoch != initial.epoch

    second = harness.repository.recover_controller_state()
    second_state = harness.repository.get_controller_state()
    assert second.previous_controller_epoch == first_state.epoch
    assert second_state.previous_epoch == first_state.epoch
    assert second_state.epoch != first_state.epoch
    assert harness.repository.fetchall(
        "SELECT COUNT(*) FROM controller_state"
    ) == [(1,)]


def test_recovery_rejects_nested_transaction(harness):
    with harness.repository.transaction():
        with pytest.raises(DatabaseTransactionError):
            harness.repository.recover_controller_state()
        assert harness.repository.get_controller_state() is None

    assert harness.repository.get_controller_state() is None


def test_first_upgrade_without_epoch_reconciles_existing_running_state(harness):
    task, scheduled, offer = harness.start("upgrade-running")
    attempt_before = harness.repository.get_attempt(offer.attempt_id)

    snapshot = harness.repository.recover_controller_state()

    assert snapshot.previous_controller_epoch is None
    assert snapshot.failed_interrupted_task_count == 1
    assert snapshot.closed_active_attempt_count == 1
    assert harness.repository.get_task(task.task_id).status is TaskStatus.FAILED
    assert harness.repository.get_attempt(
        offer.attempt_id
    ).status is AttemptStatus.CANCELLED
    assert harness.repository.get_attempt(
        offer.attempt_id
    ).controller_epoch == attempt_before.controller_epoch


def test_recovery_timestamps_handle_clock_rollback(harness):
    initial = harness.repository.initialize_controller_epoch()
    future = NOW + timedelta(hours=6)
    task = TaskRecord(
        request=TaskRequest(
            task_id="future-running",
            task_type=TaskType.CLASSIFICATION,
            data_class=INTERNAL,
            required_capabilities=["classification"],
            payload={"text": "future"},
            created_at=future,
        ),
        status=TaskStatus.RUNNING,
        created_at=future,
        updated_at=future + timedelta(seconds=1),
        started_at=future + timedelta(seconds=2),
        selected_node_id=WORKER_ID,
        selected_trust_version=1,
        task_version=1,
    )
    harness.repository.save_task(task)
    attempt = ExecutionAttempt(
        task_id=task.task_id,
        worker_id=WORKER_ID,
        selected_trust_version=1,
        controller_epoch=uuid4(),
        created_at=future + timedelta(seconds=3),
        expires_at=future + ATTEMPT_TTL,
    ).with_updates(
        status=AttemptStatus.RUNNING,
        started_at=future + timedelta(seconds=4),
    )
    harness.repository.save_attempt(attempt)

    snapshot = harness.repository.recover_controller_state()

    recovered_task = harness.repository.get_task(task.task_id)
    recovered_attempt = harness.repository.get_attempt(attempt.attempt_id)
    state = harness.repository.get_controller_state()
    assert recovered_task.status is TaskStatus.FAILED
    assert recovered_task.finished_at >= recovered_task.started_at
    assert recovered_attempt.status is AttemptStatus.CANCELLED
    assert recovered_attempt.finished_at >= recovered_attempt.started_at
    assert snapshot.recovered_at >= recovered_attempt.started_at
    assert state.started_at >= initial.started_at


# ======================================
# B. Safe queue recovery
# ======================================


def test_safe_queued_tasks_preserved_exactly(harness):
    first = harness.submit("safe-a", priority=2, payload_marker="A")
    second = harness.submit("safe-b", priority=9, payload_marker="B")
    third = harness.submit("safe-c", priority=5, payload_marker="C")
    queue_before = harness.repository.load_pending_queue()
    tasks_before = {
        task.task_id: task for task in harness.repository.load_tasks()
    }

    snapshot = harness.repository.recover_controller_state()

    assert snapshot.recovered_queued_task_count == 3
    assert snapshot.failed_interrupted_task_count == 0
    assert snapshot.closed_active_attempt_count == 0
    assert [
        entry.task_id for entry in snapshot.queue_entries
    ] == [entry.task_id for entry in queue_before]
    assert snapshot.queue_entries == tuple(queue_before)
    for task_id in (first.task_id, second.task_id, third.task_id):
        recovered = next(
            task for task in snapshot.tasks if task.task_id == task_id
        )
        assert recovered.status is TaskStatus.QUEUED
        assert recovered.task_version == tasks_before[task_id].task_version
        assert recovered.created_at == tasks_before[task_id].created_at
        assert recovered.updated_at == tasks_before[task_id].updated_at
        assert recovered.request.payload == tasks_before[task_id].request.payload


def test_queued_task_with_attempt_evidence_is_not_restored(harness):
    task = harness.submit("queued-evidence")
    attempt = ExecutionAttempt(
        task_id=task.task_id,
        worker_id=WORKER_ID,
        selected_trust_version=1,
        controller_epoch=uuid4(),
        created_at=NOW + timedelta(seconds=3),
        expires_at=NOW + ATTEMPT_TTL,
    )
    harness.repository.save_attempt(attempt)

    snapshot = harness.repository.recover_controller_state()

    recovered = harness.repository.get_task(task.task_id)
    assert recovered.status is TaskStatus.FAILED
    assert recovered.error_code == CONTROLLER_RESTART_EXECUTION_STATE_UNKNOWN
    assert recovered.task_version == task.task_version + 1
    assert harness.repository.get_attempt(
        attempt.attempt_id
    ).status is AttemptStatus.CANCELLED
    assert snapshot.queue_entries == ()
    assert snapshot.failed_interrupted_task_count == 1
    assert snapshot.closed_active_attempt_count == 1


def test_queued_selected_metadata_without_attempt_is_not_safe(harness):
    task = harness.submit("queued-selected")
    selected = task.with_updates(
        selected_node_id=WORKER_ID,
        selected_trust_version=1,
        updated_at=task.created_at + timedelta(seconds=1),
    )
    harness.repository.update_task(
        selected, expected_version=task.task_version,
        remove_queue_entry=False,
    )

    snapshot = harness.repository.recover_controller_state()

    assert harness.repository.get_task(
        task.task_id
    ).status is TaskStatus.FAILED
    assert snapshot.queue_entries == ()
    assert snapshot.failed_interrupted_task_count == 1
    assert snapshot.closed_active_attempt_count == 0


# ======================================
# C. Interrupted execution
# ======================================


def test_filtering_task_becomes_failed_and_obsolete_queue_is_removed(harness):
    harness.submit("filtering-task")
    filtering = harness.tasks.claim_next_task()
    assert filtering.status is TaskStatus.FILTERING
    harness.repository.enqueue_task(
        filtering.task_id, filtering.request.priority, sequence=50,
    )

    snapshot = harness.repository.recover_controller_state()

    recovered = harness.repository.get_task(filtering.task_id)
    assert recovered.status is TaskStatus.FAILED
    assert recovered.error_code == CONTROLLER_RESTART_EXECUTION_STATE_UNKNOWN
    assert recovered.task_version == filtering.task_version + 1
    assert snapshot.queue_entries == ()
    assert snapshot.failed_interrupted_task_count == 1
    assert snapshot.closed_active_attempt_count == 0


def test_scheduled_offered_attempt_becomes_failed_cancelled(harness):
    task, scheduled, offer = harness.schedule("scheduled-task")

    snapshot = harness.repository.recover_controller_state()

    recovered_task = harness.repository.get_task(task.task_id)
    recovered_attempt = harness.repository.get_attempt(offer.attempt_id)
    assert recovered_task.status is TaskStatus.FAILED
    assert recovered_task.task_version == scheduled.task_version + 1
    assert recovered_attempt.status is AttemptStatus.CANCELLED
    assert recovered_attempt.result_digest is None
    assert harness.repository.get_receipt(offer.attempt_id) is None
    assert snapshot.failed_interrupted_task_count == 1
    assert snapshot.closed_active_attempt_count == 1
    assert snapshot.interrupted_worker_ids == ()


def test_running_attempt_becomes_failed_cancelled_and_worker_is_recorded(harness):
    task, scheduled, offer = harness.start("running-task")

    snapshot = harness.repository.recover_controller_state()

    recovered_task = harness.repository.get_task(task.task_id)
    recovered_attempt = harness.repository.get_attempt(offer.attempt_id)
    assert recovered_task.status is TaskStatus.FAILED
    assert recovered_task.result is None
    assert recovered_attempt.status is AttemptStatus.CANCELLED
    assert recovered_attempt.worker_id == WORKER_ID
    assert recovered_attempt.result_digest is None
    assert recovered_attempt.selected_trust_version == offer.selected_trust_version
    assert recovered_attempt.controller_epoch == offer.controller_epoch
    assert harness.repository.get_receipt(offer.attempt_id) is None
    assert snapshot.interrupted_worker_ids == (WORKER_ID,)
    assert snapshot.attempts == (recovered_attempt,)
    assert snapshot.failed_interrupted_task_count == 1
    assert snapshot.closed_active_attempt_count == 1


def test_legacy_scheduled_and_running_tasks_without_attempts_fail(harness):
    for task_id, status in (
        ("legacy-scheduled", TaskStatus.SCHEDULED),
        ("legacy-running", TaskStatus.RUNNING),
    ):
        record = TaskRecord(
            request=TaskRequest(
                task_id=task_id,
                task_type=TaskType.CLASSIFICATION,
                data_class=INTERNAL,
                required_capabilities=["classification"],
                payload={"text": "legacy"},
                created_at=NOW,
            ),
            status=status,
            created_at=NOW,
            updated_at=NOW + timedelta(seconds=1),
            started_at=(
                NOW + timedelta(seconds=1)
                if status is TaskStatus.RUNNING else None
            ),
            selected_node_id=WORKER_ID,
            selected_trust_version=1,
            task_version=1,
        )
        harness.repository.save_task(record)

    snapshot = harness.repository.recover_controller_state()

    assert harness.repository.get_task(
        "legacy-scheduled"
    ).status is TaskStatus.FAILED
    assert harness.repository.get_task(
        "legacy-running"
    ).status is TaskStatus.FAILED
    assert snapshot.failed_interrupted_task_count == 2
    assert snapshot.closed_active_attempt_count == 0
    assert snapshot.attempts == ()


def test_legacy_restart_failed_task_with_active_attempt_preserves_task(harness):
    task, scheduled, offer = harness.schedule("case-g")
    failed_task = scheduled.with_updates(
        status=TaskStatus.FAILED,
        error_code=CONTROLLER_RESTART_EXECUTION_STATE_UNKNOWN,
        finished_at=scheduled.created_at + timedelta(seconds=10),
        updated_at=scheduled.created_at + timedelta(seconds=10),
        task_version=scheduled.task_version + 1,
    )
    harness.repository.update_task(
        failed_task, expected_version=scheduled.task_version,
        remove_queue_entry=True,
    )

    snapshot = harness.repository.recover_controller_state()

    recovered_task = harness.repository.get_task(task.task_id)
    assert recovered_task == failed_task
    assert recovered_task.task_version == failed_task.task_version
    assert recovered_task.finished_at == failed_task.finished_at
    assert harness.repository.get_attempt(
        offer.attempt_id
    ).status is AttemptStatus.CANCELLED
    assert snapshot.failed_interrupted_task_count == 0
    assert snapshot.closed_active_attempt_count == 1

    second = harness.repository.recover_controller_state()
    assert harness.repository.get_task(task.task_id) == failed_task
    assert harness.repository.get_attempt(
        offer.attempt_id
    ).status is AttemptStatus.CANCELLED
    assert second.failed_interrupted_task_count == 0
    assert second.closed_active_attempt_count == 0


# ======================================
# D. Historical execution
# ======================================


def test_completed_task_attempt_and_receipt_preserved(harness):
    task, scheduled, offer = harness.start("completed-history")
    receipt = harness.result(offer, output={"answer": "preserved"})
    task_before = harness.repository.get_task(task.task_id)
    attempt_before = harness.repository.get_attempt(offer.attempt_id)
    receipt_before = harness.repository.get_receipt(offer.attempt_id)

    snapshot = harness.repository.recover_controller_state()

    assert harness.repository.get_task(task.task_id) == task_before
    assert harness.repository.get_attempt(offer.attempt_id) == attempt_before
    assert harness.repository.get_receipt(offer.attempt_id) == receipt_before
    assert snapshot.preserved_terminal_task_count == 1
    assert snapshot.preserved_receipt_count == 1
    assert snapshot.failed_interrupted_task_count == 0
    assert snapshot.closed_active_attempt_count == 0
    assert snapshot.receipts == (receipt,)


def test_failed_result_history_preserved(harness):
    task, scheduled, offer = harness.start("failed-history")
    receipt = harness.result(
        offer, success=False, error_code="worker_failure",
    )
    task_before = harness.repository.get_task(task.task_id)
    attempt_before = harness.repository.get_attempt(offer.attempt_id)

    snapshot = harness.repository.recover_controller_state()

    assert harness.repository.get_task(task.task_id) == task_before
    assert harness.repository.get_attempt(offer.attempt_id) == attempt_before
    assert harness.repository.get_receipt(offer.attempt_id) == receipt
    assert snapshot.preserved_terminal_task_count == 1
    assert snapshot.preserved_receipt_count == 1


def test_cancelled_history_preserved(harness):
    task, scheduled, offer = harness.schedule("cancelled-history")
    harness.dispatcher.cancel(task.task_id, scheduled.task_version)
    task_before = harness.repository.get_task(task.task_id)
    attempt_before = harness.repository.get_attempt(offer.attempt_id)

    snapshot = harness.repository.recover_controller_state()

    assert task_before.status is TaskStatus.CANCELLED
    assert attempt_before.status is AttemptStatus.CANCELLED
    assert harness.repository.get_task(task.task_id) == task_before
    assert harness.repository.get_attempt(offer.attempt_id) == attempt_before
    assert snapshot.preserved_terminal_task_count == 1
    assert snapshot.preserved_receipt_count == 0


@pytest.mark.parametrize("status", [
    TaskStatus.COMPLETED,
    TaskStatus.FAILED,
    TaskStatus.CANCELLED,
    TaskStatus.REJECTED,
])
def test_pre_attempt_terminal_tasks_remain_compatible(harness, status):
    result = None
    error_code = None
    if status is TaskStatus.COMPLETED:
        result = terminal_result("historical-terminal")
    elif status is TaskStatus.FAILED:
        error_code = "legacy_failure"
    record = save_terminal_task(
        harness.repository,
        "historical-terminal",
        status,
        result=result,
        error_code=error_code,
    )

    snapshot = harness.repository.recover_controller_state()

    assert harness.repository.get_task(
        record.task_id
    ) == record
    assert harness.repository.load_attempts() == []
    assert harness.repository.list_receipts() == []
    assert snapshot.preserved_terminal_task_count == 1
    assert snapshot.preserved_receipt_count == 0


def test_pre_attempt_completed_task_without_result_is_compatible(harness):
    record = save_terminal_task(
        harness.repository,
        "legacy-completed-no-result",
        TaskStatus.COMPLETED,
        result=None,
    )

    snapshot = harness.repository.recover_controller_state()

    assert harness.repository.get_task(record.task_id) == record
    assert snapshot.preserved_terminal_task_count == 1
    assert snapshot.preserved_receipt_count == 0


def test_repeated_recovery_does_not_mutate_terminal_records(harness):
    task, scheduled, offer = harness.start("repeat-terminal")
    receipt = harness.result(offer)
    task_before = harness.repository.get_task(task.task_id)
    attempt_before = harness.repository.get_attempt(offer.attempt_id)
    receipt_before = harness.repository.get_receipt(offer.attempt_id)

    first = harness.repository.recover_controller_state()
    second = harness.repository.recover_controller_state()

    assert harness.repository.get_task(task.task_id) == task_before
    assert harness.repository.get_attempt(offer.attempt_id) == attempt_before
    assert harness.repository.get_receipt(offer.attempt_id) == receipt_before
    assert first.controller_epoch != second.controller_epoch
    assert second.previous_controller_epoch == first.controller_epoch
    assert second.failed_interrupted_task_count == 0
    assert second.closed_active_attempt_count == 0
    assert second.preserved_terminal_task_count == 1
    assert second.preserved_receipt_count == 1


# ======================================
# E. Integrity failures
# ======================================


def test_safe_queued_task_missing_queue_entry_is_rejected(harness):
    task = harness.submit("missing-queue")
    harness.repository.execute(
        "DELETE FROM queue_entries WHERE task_id = ?",
        (task.task_id,),
    )

    expect_integrity_failure(harness)


def test_terminal_task_with_queue_entry_is_rejected(harness):
    record = save_terminal_task(
        harness.repository,
        "terminal-queued",
        TaskStatus.CANCELLED,
    )
    harness.repository.enqueue_task(
        record.task_id, record.request.priority, sequence=0,
    )

    expect_integrity_failure(harness)


def test_orphaned_receipt_is_rejected(harness):
    task, scheduled, offer = harness.start("orphan-receipt")
    harness.result(offer)
    harness.repository.execute("PRAGMA foreign_keys = OFF")
    try:
        harness.repository.execute(
            "DELETE FROM attempts WHERE attempt_id = ?",
            (str(offer.attempt_id),),
        )
    finally:
        harness.repository.execute("PRAGMA foreign_keys = ON")

    expect_integrity_failure(harness)


def test_active_attempt_with_receipt_is_rejected(harness):
    task, scheduled, offer = harness.start("active-receipt")
    harness.repository.execute(
        """
        INSERT INTO receipts (
            attempt_id, task_id, worker_id, controller_epoch, status,
            task_version, result_digest, accepted_at
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            str(offer.attempt_id),
            offer.task_id,
            offer.worker_id,
            str(offer.controller_epoch),
            "completed",
            task.task_version + 1,
            "a" * 64,
            (NOW + timedelta(seconds=5)).isoformat(),
        ),
    )

    expect_integrity_failure(harness)


def test_receipt_digest_and_task_version_mismatch_are_rejected(
    harness, monkeypatch,
):
    task, scheduled, offer = harness.start("receipt-mismatch")
    harness.result(offer)

    harness.repository.execute(
        "UPDATE receipts SET result_digest = ? WHERE attempt_id = ?",
        ("0" * 64, str(offer.attempt_id)),
    )
    expect_integrity_failure(harness)

    # Restore through a fresh repository/database scenario is covered by the
    # independent task-version case below.
    harness.repository.close()
    database_url = harness.repository.database.path
    harness.repository = SQLiteRepository.from_url(
        f"sqlite:///{Path(database_url).as_posix()}",
        task_cipher=harness.cipher,
    )
    harness.repository.initialize()
    harness.repository.execute(
        "UPDATE receipts SET result_digest = ? WHERE attempt_id = ?",
        ("1" * 64, str(offer.attempt_id)),
    )
    harness.repository.execute(
        "UPDATE receipts SET task_version = task_version + 10 "
        "WHERE attempt_id = ?",
        (str(offer.attempt_id),),
    )
    with pytest.raises(RepositoryDataError):
        harness.repository.recover_controller_state()


def test_multiple_active_attempts_are_rejected(harness):
    task, scheduled, offer = harness.schedule("multiple-active")
    second = ExecutionAttempt(
        task_id=task.task_id,
        worker_id=WORKER_ID,
        selected_trust_version=1,
        controller_epoch=offer.controller_epoch,
        created_at=NOW + timedelta(seconds=4),
        expires_at=NOW + ATTEMPT_TTL,
    )
    harness.repository.save_attempt(second)

    expect_integrity_failure(harness)


def test_invalid_attempt_uuid_and_timestamp_are_rejected(harness):
    task, scheduled, offer = harness.schedule("invalid-attempt")
    harness.repository.execute(
        "UPDATE attempts SET controller_epoch = ? WHERE attempt_id = ?",
        ("not-a-uuid", str(offer.attempt_id)),
    )
    with pytest.raises(RepositoryDataError):
        harness.repository.recover_controller_state()

    harness.repository.execute(
        "UPDATE attempts SET controller_epoch = ?, created_at = ? "
        "WHERE attempt_id = ?",
        (str(uuid4()), "not-a-timestamp", str(offer.attempt_id)),
    )
    with pytest.raises(RepositoryDataError):
        harness.repository.recover_controller_state()


def test_corrupt_encrypted_request_is_rejected(harness):
    safe = harness.submit("corrupt-request")
    harness.repository.execute(
        "UPDATE tasks SET request_json = ? WHERE task_id = ?",
        ('{"corrupt": true}', safe.task_id),
    )
    with pytest.raises(RepositoryDataError):
        harness.repository.recover_controller_state()


def test_corrupt_encrypted_result_is_rejected(harness):
    task, scheduled, offer = harness.start("corrupt-result")
    harness.result(offer)
    harness.repository.execute(
        "UPDATE tasks SET result_json = ? WHERE task_id = ?",
        ('{"corrupt": true}', task.task_id),
    )
    with pytest.raises(RepositoryDataError):
        harness.repository.recover_controller_state()


def test_invalid_queue_sequence_and_priority_mismatch_are_rejected(harness):
    first = harness.submit("queue-a")
    second = harness.submit("queue-b")
    harness.repository.execute("PRAGMA ignore_check_constraints = ON")
    try:
        harness.repository.execute(
            "UPDATE queue_entries SET sequence = -1 WHERE task_id = ?",
            (first.task_id,),
        )
    finally:
        harness.repository.execute("PRAGMA ignore_check_constraints = OFF")
    with pytest.raises(RepositoryDataError):
        harness.repository.recover_controller_state()

    harness.repository.execute(
        "UPDATE queue_entries SET sequence = 0 WHERE task_id = ?",
        (first.task_id,),
    )
    harness.repository.execute(
        "UPDATE queue_entries SET priority = 9 WHERE task_id = ?",
        (second.task_id,),
    )
    with pytest.raises(RepositoryDataError):
        harness.repository.recover_controller_state()


def test_attempt_referencing_missing_task_is_rejected(harness):
    task, scheduled, offer = harness.schedule("missing-attempt-task")
    harness.repository.execute("PRAGMA foreign_keys = OFF")
    try:
        harness.repository.execute(
            "DELETE FROM tasks WHERE task_id = ?",
            (task.task_id,),
        )
    finally:
        harness.repository.execute("PRAGMA foreign_keys = ON")

    expect_integrity_failure(harness)


def test_result_bearing_attempt_without_receipt_is_rejected(harness):
    task = harness.submit("missing-receipt")
    attempt = ExecutionAttempt(
        task_id=task.task_id,
        worker_id=WORKER_ID,
        selected_trust_version=1,
        controller_epoch=uuid4(),
        created_at=NOW + timedelta(seconds=3),
        expires_at=NOW + ATTEMPT_TTL,
    )
    completed = attempt.with_updates(
        status=AttemptStatus.RUNNING,
        started_at=NOW + timedelta(seconds=4),
    ).with_updates(
        status=AttemptStatus.COMPLETED,
        finished_at=NOW + timedelta(seconds=5),
        result_digest="f" * 64,
    )
    harness.repository.save_attempt(completed)

    expect_integrity_failure(harness)


def test_integrity_failure_does_not_rotate_existing_epoch(harness):
    existing = harness.repository.initialize_controller_epoch()
    harness.submit("epoch-corrupt")
    harness.repository.execute(
        "UPDATE tasks SET request_json = ? WHERE task_id = ?",
        ('{"corrupt": true}', "epoch-corrupt"),
    )

    with pytest.raises(RepositoryDataError):
        harness.repository.recover_controller_state()

    assert harness.repository.get_controller_state() == existing


def test_receipt_mismatched_task_is_rejected(harness):
    task, scheduled, offer = harness.start("receipt-mismatch-task")
    harness.result(offer)
    other = save_terminal_task(
        harness.repository,
        "other-terminal",
        TaskStatus.CANCELLED,
    )

    harness.repository.execute(
        "UPDATE receipts SET task_id = ? WHERE attempt_id = ?",
        (other.task_id, str(offer.attempt_id)),
    )

    expect_integrity_failure(harness)


def test_attempt_task_selection_mismatch_is_rejected(harness):
    task, scheduled, offer = harness.schedule("selection-mismatch")
    harness.repository.execute(
        "UPDATE attempts SET selected_trust_version = ? "
        "WHERE attempt_id = ?",
        (2, str(offer.attempt_id)),
    )

    expect_integrity_failure(harness)


def test_orphan_queue_entry_is_rejected(harness):
    harness.repository.execute("PRAGMA foreign_keys = OFF")
    try:
        harness.repository.execute(
            """
            INSERT INTO queue_entries (
                task_id, priority, sequence, enqueued_at
            ) VALUES (?, ?, ?, ?)
            """,
            ("missing-queued-task", 5, 77, NOW.isoformat()),
        )
    finally:
        harness.repository.execute("PRAGMA foreign_keys = ON")

    expect_integrity_failure(harness)


def test_case_g_running_attempt_is_closed_and_worker_recorded(harness):
    task, scheduled, offer = harness.start("case-g-running")
    running_task = harness.repository.get_task(task.task_id)
    failed_task = running_task.with_updates(
        status=TaskStatus.FAILED,
        error_code=CONTROLLER_RESTART_EXECUTION_STATE_UNKNOWN,
        finished_at=running_task.created_at + timedelta(seconds=10),
        updated_at=running_task.created_at + timedelta(seconds=10),
        task_version=running_task.task_version + 1,
    )
    harness.repository.update_task(
        failed_task, expected_version=running_task.task_version,
        remove_queue_entry=True,
    )

    snapshot = harness.repository.recover_controller_state()

    assert harness.repository.get_task(task.task_id) == failed_task
    assert harness.repository.get_attempt(
        offer.attempt_id
    ).status is AttemptStatus.CANCELLED
    assert snapshot.interrupted_worker_ids == (WORKER_ID,)
    assert snapshot.closed_active_attempt_count == 1
    assert snapshot.failed_interrupted_task_count == 0


def test_snapshot_is_detached_and_does_not_persist_plaintext(harness):
    marker = "RECOVERY-PLAINTEXT-MARKER"
    task = harness.submit("snapshot-detached", payload_marker=marker)

    snapshot = harness.repository.recover_controller_state()

    snapshot.tasks[0].request.payload["text"] = "mutated"
    persisted = harness.repository.get_task(task.task_id)
    assert persisted.request.payload == {"text": marker}
    assert marker not in repr(snapshot)
    assert marker.encode() not in Path(
        harness.repository.database.path
    ).read_bytes()


def test_recovery_requires_task_cipher(harness):
    harness.submit("cipher-required")
    database_path = Path(harness.repository.database.path)
    harness.repository.close()
    without_cipher = SQLiteRepository.from_url(
        f"sqlite:///{database_path.as_posix()}",
    )
    without_cipher.initialize()
    try:
        with pytest.raises(RepositoryError):
            without_cipher.recover_controller_state()
        assert without_cipher.get_controller_state() is None
    finally:
        without_cipher.close()


# ======================================
# F. Atomic rollback and commit uncertainty
# ======================================


def build_rich_recovery_state(harness: RecoveryHarness):
    harness.repository.initialize_controller_epoch()
    running = harness.start("rollback-running")
    harness.submit("rollback-filtering", priority=10)
    filtering = harness.tasks.claim_next_task()
    assert filtering is not None
    harness.repository.enqueue_task(
        filtering.task_id,
        filtering.request.priority,
        sequence=50,
    )
    harness.submit("rollback-safe", priority=1)
    return running, filtering


@pytest.mark.parametrize("stage", [
    "after_read",
    "after_first_attempt_close",
    "after_first_task_update",
    "after_queue_removal",
    "before_epoch_rotation",
    "after_epoch_rotation",
])
def test_recovery_checkpoint_failure_rolls_back_everything(
    harness, monkeypatch, stage,
):
    build_rich_recovery_state(harness)
    before = persisted_state(harness.repository)

    def fail_at(checkpoint: str) -> None:
        if checkpoint == stage:
            raise RuntimeError("injected recovery failure")

    monkeypatch.setattr(harness.repository, "_recovery_checkpoint", fail_at)

    with pytest.raises(RuntimeError, match="injected recovery failure"):
        harness.repository.recover_controller_state()

    assert persisted_state(harness.repository) == before
    assert not harness.repository.database.in_transaction


def test_recovery_can_retry_after_rolled_back_failure(harness, monkeypatch):
    initial = build_rich_recovery_state(harness)[1]
    assert initial.status is TaskStatus.FILTERING

    def fail_at(checkpoint: str) -> None:
        if checkpoint == "after_epoch_rotation":
            raise RuntimeError("injected recovery failure")

    monkeypatch.setattr(harness.repository, "_recovery_checkpoint", fail_at)
    with pytest.raises(RuntimeError, match="injected recovery failure"):
        harness.repository.recover_controller_state()

    monkeypatch.setattr(
        harness.repository, "_recovery_checkpoint", lambda stage: None,
    )
    snapshot = harness.repository.recover_controller_state()

    assert snapshot.failed_interrupted_task_count == 2
    assert snapshot.closed_active_attempt_count == 1
    assert snapshot.recovered_queued_task_count == 1
    assert harness.repository.get_task(
        "rollback-filtering"
    ).status is TaskStatus.FAILED


def test_commit_failure_is_reported_uncertain_and_reopen_state_is_unchanged(
    harness,
):
    build_rich_recovery_state(harness)
    before = persisted_state(harness.repository)
    harness.repository.execute(
        "CREATE TABLE recovery_parent (id INTEGER PRIMARY KEY)"
    )
    harness.repository.execute(
        """
        CREATE TABLE recovery_child (
            parent_id INTEGER REFERENCES recovery_parent(id)
            DEFERRABLE INITIALLY DEFERRED
        )
        """
    )
    harness.repository.execute(
        """
        CREATE TRIGGER fail_recovery_commit
        AFTER UPDATE ON controller_state
        BEGIN
            INSERT INTO recovery_child VALUES (1);
        END
        """
    )

    with pytest.raises(ControllerRecoveryCommitUncertain) as raised:
        harness.repository.recover_controller_state()

    error = raised.value
    assert error.commit_uncertain is True
    assert error.requires_database_reopen is True
    assert isinstance(error, DatabaseTransactionError)
    assert persisted_state(harness.repository) == before
    assert not harness.repository.database.in_transaction


def test_recovery_snapshot_repr_does_not_expose_payload(harness):
    marker = "SNAPSHOT-SECRET-PAYLOAD-MARKER"
    harness.submit("snapshot-safe", payload_marker=marker)

    snapshot = harness.repository.recover_controller_state()

    assert marker not in repr(snapshot)
    assert "tasks=1" in repr(snapshot)
    assert snapshot.recovered_tasks == snapshot.tasks
    assert snapshot.valid_queue_entries == snapshot.queue_entries
    assert snapshot.historical_attempts == snapshot.attempts
    assert snapshot.historical_receipts == snapshot.receipts
    assert snapshot.current_epoch == snapshot.controller_epoch
    assert snapshot.interrupted_workers == snapshot.interrupted_worker_ids
