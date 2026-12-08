"""Focused tests for Stage 4.6.3 Task and Queue persistence."""

import logging
import sqlite3

from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from backend.audit.audit_logger import JSONLAuditLogger
from backend.database.repository import (
    RepositoryDataError,
    RepositoryDuplicateTask,
    RepositoryError,
    RepositoryQueueConflict,
    RepositoryTaskEncryptionRequired,
    RepositoryTaskNotFound,
    RepositoryTaskVersionConflict,
    SQLiteRepository,
)
from backend.main import create_app
from backend.models.identity import NodeIdentity, NodeType
from backend.models.node import ComputeNode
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
    TaskDecryptionError,
    TaskEncryptionConfigurationError,
    generate_task_encryption_key,
    load_task_encryption_key,
)
from backend.services.attempt_registry import AttemptRegistry
from backend.services.execution import ExecutionDispatcher
from backend.tasks.registry import TaskAlreadyExists
from backend.tasks.service import CONTROLLER_RESTART_ERROR_CODE, TaskService
from backend.tasks.task_queue import TaskQueue


ADMIN_ID = "persistence-task-admin"
ADMIN_TOKEN = "persistence-task-admin-token-0123456789abcdef"
AUTH = {"Authorization": f"Bearer {ADMIN_TOKEN}"}
TASKS = "/api/v1/tasks"
NOW = datetime.now(timezone.utc).replace(microsecond=0)


def make_key() -> str:
    return generate_task_encryption_key()


def make_cipher(key: str | None = None) -> TaskCipher:
    return TaskCipher.from_env({
        TASK_ENCRYPTION_KEY_ENV: key or make_key(),
    })


def make_repository(
    tmp_path: Path,
    *,
    cipher: TaskCipher | None = None,
    name: str = "tasks.db",
) -> SQLiteRepository:
    repository = SQLiteRepository.from_url(
        f"sqlite:///{(tmp_path / name).as_posix()}",
        task_cipher=cipher,
    )
    repository.initialize()
    return repository


def make_request(
    task_id: str = "task-0001",
    *,
    task_type: TaskType = TaskType.CLASSIFICATION,
    data_class: DataClassification = DataClassification.PUBLIC,
    payload=None,
    priority: int = 5,
    capabilities=("classification",),
    requires_gpu: bool = False,
    min_gpu_memory_gb: float | None = None,
    created_at: datetime | None = None,
) -> TaskRequest:
    return TaskRequest(
        task_id=task_id,
        task_type=task_type,
        data_class=data_class,
        required_capabilities=list(capabilities),
        requires_gpu=requires_gpu,
        min_gpu_memory_gb=min_gpu_memory_gb,
        priority=priority,
        payload=payload if payload is not None else {"text": "hello"},
        created_at=created_at or NOW,
    )


def queued_record(task_id: str = "task-0001", **kwargs) -> TaskRecord:
    return TaskRecord(request=make_request(task_id, **kwargs))


def completed_record(
    task_id: str = "task-0001",
    *,
    output=None,
) -> TaskRecord:
    record = queued_record(task_id)
    result = TaskResult(
        task_id=task_id,
        status=TaskStatus.COMPLETED,
        success=True,
        output=output if output is not None else {"answer": "ok"},
        created_at=record.created_at,
    )
    return record.with_updates(
        status=TaskStatus.COMPLETED,
        task_version=1,
        finished_at=record.created_at,
        result=result,
    )


def new_service(
    repository: SQLiteRepository | None = None,
    *,
    queue: TaskQueue | None = None,
) -> TaskService:
    from backend.tasks.registry import TaskRegistry

    return TaskService(
        TaskRegistry(repository=repository),
        queue or TaskQueue(),
        repository=repository,
    )


def reopen(
    tmp_path: Path,
    key: str,
    *,
    name: str = "tasks.db",
) -> SQLiteRepository:
    return make_repository(
        tmp_path,
        cipher=TaskCipher.from_env({TASK_ENCRYPTION_KEY_ENV: key}),
        name=name,
    )


def seed_node(repository: SQLiteRepository, node_id: str = "node-0001"):
    repository.save_node(ComputeNode(identity=NodeIdentity(
        node_id=node_id,
        name="Persistence Node",
        node_type=NodeType.EDGE_WORKER,
        endpoint="http://127.0.0.1:9301",
        capabilities=["classification"],
        created_at=NOW,
    )))


def audit_logger(tmp_path: Path) -> JSONLAuditLogger:
    return JSONLAuditLogger(
        tmp_path / "audit.jsonl",
        fsync=False,
        env_file=tmp_path / ".env",
    )


def configure_persistent_app(monkeypatch, tmp_path, key: str, name: str):
    url = f"sqlite:///{(tmp_path / name).as_posix()}"
    monkeypatch.setenv("DATABASE_URL", url)
    monkeypatch.setenv(TASK_ENCRYPTION_KEY_ENV, key)
    return url


# ======================================
# A. Task repository
# ======================================


def test_task_repository_round_trip_preserves_metadata(tmp_path):
    cipher = make_cipher()
    repository = make_repository(tmp_path, cipher=cipher)
    try:
        record = queued_record(
            "task-round-trip",
            data_class=DataClassification.CONFIDENTIAL,
            payload={"prompt": "round trip"},
            priority=8,
            capabilities=("classification", "cpu_compute"),
            requires_gpu=True,
            min_gpu_memory_gb=3.5,
        )
        repository.save_task_with_queue_entry(record, sequence=4)

        loaded = repository.get_task("task-round-trip")
        assert loaded is not None
        assert loaded.request == record.request
        assert loaded.status is TaskStatus.QUEUED
        assert loaded.task_version == 0
        assert loaded.request.priority == 8
        assert loaded.request.required_capabilities == [
            "classification", "cpu_compute",
        ]
        assert loaded.request.data_class is DataClassification.CONFIDENTIAL
        assert loaded.request.requires_gpu is True
        assert loaded.request.min_gpu_memory_gb == 3.5
        assert repository.list_tasks() == [loaded]
        assert len(repository.load_tasks()) == 1
        assert [entry.sequence for entry in repository.list_queue_entries()] == [4]
    finally:
        repository.close()


def test_duplicate_task_id_is_rejected(tmp_path):
    cipher = make_cipher()
    repository = make_repository(tmp_path, cipher=cipher)
    try:
        record = queued_record("task-duplicate")
        repository.save_task_with_queue_entry(record, sequence=0)

        with pytest.raises(RepositoryDuplicateTask):
            repository.save_task(queued_record("task-duplicate"))
        with pytest.raises(RepositoryDuplicateTask):
            repository.save_task_with_queue_entry(
                queued_record("task-duplicate"), sequence=1,
            )
    finally:
        repository.close()


def test_invalid_persisted_task_data_is_rejected(tmp_path):
    cipher = make_cipher()
    repository = make_repository(tmp_path, cipher=cipher)
    try:
        repository.save_task_with_queue_entry(
            queued_record("task-corrupt"), sequence=0,
        )
        repository.execute(
            "UPDATE tasks SET request_json = ? WHERE task_id = ?",
            ("{not-json", "task-corrupt"),
        )

        with pytest.raises(RepositoryDataError):
            repository.get_task("task-corrupt")
        with pytest.raises(RepositoryDataError):
            repository.list_tasks()
    finally:
        repository.close()


def test_task_status_and_version_persist_through_updates(tmp_path):
    cipher = make_cipher()
    repository = make_repository(tmp_path, cipher=cipher)
    try:
        record = queued_record("task-status")
        repository.save_task_with_queue_entry(record, sequence=0)

        filtering = record.with_updates(
            status=TaskStatus.FILTERING, task_version=1,
        )
        repository.update_task(
            filtering, expected_version=0,
        )

        loaded = repository.get_task("task-status")
        assert loaded.status is TaskStatus.FILTERING
        assert loaded.task_version == 1
        assert repository.list_queue_entries() == []

        with pytest.raises(RepositoryTaskVersionConflict):
            repository.update_task(record, expected_version=0)
        with pytest.raises(RepositoryTaskNotFound):
            repository.update_task(
                queued_record("missing-task"), expected_version=0,
            )
    finally:
        repository.close()


def test_task_result_is_persisted_with_encryption(tmp_path):
    cipher = make_cipher()
    repository = make_repository(tmp_path, cipher=cipher)
    try:
        record = completed_record(
            "task-result", output={"answer": "RESULT-PLAINTEXT-MARKER"},
        )
        repository.save_task(record)

        loaded = repository.get_task("task-result")
        assert loaded.result.output == {"answer": "RESULT-PLAINTEXT-MARKER"}
        assert loaded.status is TaskStatus.COMPLETED

        repository.close()
        data = Path(repository.database.path).read_bytes()
        assert b"RESULT-PLAINTEXT-MARKER" not in data
    finally:
        repository.close()


def test_task_persistence_requires_cipher(tmp_path):
    repository = make_repository(tmp_path)
    try:
        with pytest.raises(RepositoryTaskEncryptionRequired):
            repository.save_task_with_queue_entry(
                queued_record("task-no-cipher"), sequence=0,
            )
        assert repository.get_task("task-no-cipher") is None
    finally:
        repository.close()


# ======================================
# B. Queue persistence
# ======================================


def test_queue_entries_order_by_priority_then_sequence(tmp_path):
    cipher = make_cipher()
    repository = make_repository(tmp_path, cipher=cipher)
    try:
        repository.save_task_with_queue_entry(
            queued_record("task-low", priority=2), sequence=0,
        )
        repository.save_task_with_queue_entry(
            queued_record("task-high", priority=9), sequence=1,
        )
        repository.save_task_with_queue_entry(
            queued_record("task-high-later", priority=9), sequence=2,
        )

        entries = repository.list_queue_entries()

        assert [entry.task_id for entry in entries] == [
            "task-high", "task-high-later", "task-low",
        ]
        assert [entry.priority for entry in entries] == [9, 9, 2]
        assert [entry.sequence for entry in entries] == [1, 2, 0]
        assert repository.load_pending_queue() == entries
    finally:
        repository.close()


def test_dequeue_follows_persisted_order_and_removes_entry(tmp_path):
    cipher = make_cipher()
    repository = make_repository(tmp_path, cipher=cipher)
    try:
        for task_id, priority, sequence in (
            ("task-a", 5, 0),
            ("task-b", 10, 1),
            ("task-c", 5, 2),
        ):
            repository.save_task_with_queue_entry(
                queued_record(task_id, priority=priority),
                sequence=sequence,
            )

        assert repository.dequeue_task().task_id == "task-b"
        assert repository.dequeue_task().task_id == "task-a"
        assert repository.dequeue_task().task_id == "task-c"
        assert repository.dequeue_task() is None
        assert repository.list_queue_entries() == []
    finally:
        repository.close()


def test_duplicate_queue_sequence_is_rejected(tmp_path):
    cipher = make_cipher()
    repository = make_repository(tmp_path, cipher=cipher)
    try:
        repository.save_task_with_queue_entry(
            queued_record("task-first"), sequence=0,
        )

        with pytest.raises(RepositoryQueueConflict):
            repository.save_task_with_queue_entry(
                queued_record("task-second"), sequence=0,
            )
        assert repository.get_task("task-second") is None

        with pytest.raises(RepositoryQueueConflict):
            repository.enqueue_task("task-first", 5, 1)
    finally:
        repository.close()


def test_task_and_queue_insertion_is_atomic(tmp_path):
    cipher = make_cipher()
    repository = make_repository(tmp_path, cipher=cipher)
    try:
        repository.save_task_with_queue_entry(
            queued_record("task-existing"), sequence=0,
        )

        with pytest.raises(RepositoryQueueConflict):
            repository.save_task_with_queue_entry(
                queued_record("task-atomic"), sequence=0,
            )

        assert repository.get_task("task-atomic") is None
        assert [
            entry.task_id for entry in repository.list_queue_entries()
        ] == ["task-existing"]
    finally:
        repository.close()


def test_concurrent_submissions_get_unique_sequences(tmp_path):
    cipher = make_cipher()
    repository = make_repository(tmp_path, cipher=cipher)
    service = new_service(repository)
    try:
        def submit(index: int):
            return service.submit_task(make_request(
                f"task-concurrent-{index:02d}",
                payload={"text": f"payload-{index}"},
            ))

        with ThreadPoolExecutor(max_workers=8) as executor:
            records = list(executor.map(submit, range(16)))

        assert len(records) == 16
        assert service.queue.qsize() == 16
        entries = repository.list_queue_entries()
        assert len(entries) == 16
        assert len({entry.sequence for entry in entries}) == 16
        assert len({record.task_id for record in records}) == 16
    finally:
        repository.close()


def test_pending_task_without_queue_entry_fails_recovery(tmp_path):
    key = make_key()
    cipher = TaskCipher.from_env({TASK_ENCRYPTION_KEY_ENV: key})
    repository = make_repository(tmp_path, cipher=cipher)
    try:
        repository.save_task(queued_record("task-no-queue"))
    finally:
        repository.close()

    reopened = reopen(tmp_path, key)
    service = new_service(reopened)
    try:
        with pytest.raises(RepositoryDataError):
            service.recover_from_repository()
    finally:
        reopened.close()


def test_queue_priority_mismatch_fails_recovery(tmp_path):
    key = make_key()
    cipher = TaskCipher.from_env({TASK_ENCRYPTION_KEY_ENV: key})
    repository = make_repository(tmp_path, cipher=cipher)
    try:
        repository.save_task_with_queue_entry(
            queued_record("task-priority", priority=5), sequence=0,
        )
        repository.execute(
            "UPDATE queue_entries SET priority = ? WHERE task_id = ?",
            (9, "task-priority"),
        )
    finally:
        repository.close()

    reopened = reopen(tmp_path, key)
    service = new_service(reopened)
    try:
        with pytest.raises(RepositoryDataError):
            service.recover_from_repository()
    finally:
        reopened.close()


def test_terminal_task_in_active_queue_fails_recovery(tmp_path):
    key = make_key()
    cipher = TaskCipher.from_env({TASK_ENCRYPTION_KEY_ENV: key})
    repository = make_repository(tmp_path, cipher=cipher)
    try:
        repository.save_task(completed_record("task-terminal"))
        repository.enqueue_task("task-terminal", 5, 0)
    finally:
        repository.close()

    reopened = reopen(tmp_path, key)
    service = new_service(reopened)
    try:
        with pytest.raises(RepositoryDataError):
            service.recover_from_repository()
    finally:
        reopened.close()


def test_orphan_queue_entry_fails_recovery(tmp_path):
    key = make_key()
    cipher = TaskCipher.from_env({TASK_ENCRYPTION_KEY_ENV: key})
    repository = make_repository(tmp_path, cipher=cipher)
    path = repository.database.path
    repository.close()

    raw = sqlite3.connect(path)
    try:
        raw.execute("PRAGMA foreign_keys = OFF")
        raw.execute(
            """
            INSERT INTO queue_entries (task_id, priority, sequence, enqueued_at)
            VALUES (?, ?, ?, ?)
            """,
            ("missing-task", 5, 0, NOW.isoformat()),
        )
        raw.commit()
    finally:
        raw.close()

    reopened = reopen(tmp_path, key)
    service = new_service(reopened)
    try:
        with pytest.raises(RepositoryDataError):
            service.recover_from_repository()
    finally:
        reopened.close()


# ======================================
# C. Encryption
# ======================================


def test_cipher_round_trip_and_unique_nonces(tmp_path):
    cipher = make_cipher()
    first = cipher.encrypt(
        b"same payload", task_id="task-a", task_type="classification",
    )
    second = cipher.encrypt(
        b"same payload", task_id="task-a", task_type="classification",
    )

    assert first["nonce"] != second["nonce"]
    assert first["ciphertext"] != second["ciphertext"]
    assert first["version"] == 1
    assert first["algorithm"] == "AES-256-GCM"
    assert cipher.decrypt(
        first, task_id="task-a", task_type="classification",
    ) == b"same payload"


@pytest.mark.parametrize("data_class", [
    DataClassification.PUBLIC,
    DataClassification.RESTRICTED,
])
def test_task_payload_is_encrypted_at_rest(tmp_path, data_class):
    key = make_key()
    cipher = TaskCipher.from_env({TASK_ENCRYPTION_KEY_ENV: key})
    repository = make_repository(tmp_path, cipher=cipher)
    marker = f"PAYLOAD-PLAINTEXT-{data_class.value.upper()}-MARKER"
    try:
        service = new_service(repository)
        service.submit_task(make_request(
            f"task-encrypted-{data_class.value}",
            data_class=data_class,
            payload={"text": marker},
            task_type=TaskType.LLM_INFERENCE,
            capabilities=("llm_inference",),
        ))
        raw_request = repository.fetchone(
            "SELECT request_json FROM tasks WHERE task_id = ?",
            (f"task-encrypted-{data_class.value}",),
        )[0]
        assert marker not in raw_request
        assert '"ciphertext"' in raw_request
        assert '"version"' in raw_request
    finally:
        repository.close()

    data = Path(repository.database.path).read_bytes()
    assert marker.encode() not in data
    assert b"PAYLOAD-PLAINTEXT" not in data


def test_wrong_key_is_rejected(tmp_path):
    key = make_key()
    cipher = TaskCipher.from_env({TASK_ENCRYPTION_KEY_ENV: key})
    repository = make_repository(tmp_path, cipher=cipher)
    try:
        repository.save_task_with_queue_entry(
            queued_record("task-wrong-key", payload={"text": "secret"}), sequence=0,
        )
    finally:
        repository.close()

    wrong = reopen(tmp_path, make_key())
    try:
        with pytest.raises(RepositoryDataError):
            wrong.get_task("task-wrong-key")
    finally:
        wrong.close()


def test_missing_or_invalid_encryption_key_fails_closed():
    with pytest.raises(TaskEncryptionConfigurationError):
        load_task_encryption_key({})
    with pytest.raises(TaskEncryptionConfigurationError):
        load_task_encryption_key({TASK_ENCRYPTION_KEY_ENV: ""})
    with pytest.raises(TaskEncryptionConfigurationError):
        load_task_encryption_key({TASK_ENCRYPTION_KEY_ENV: "not-base64"})
    with pytest.raises(TaskEncryptionConfigurationError):
        load_task_encryption_key({
            TASK_ENCRYPTION_KEY_ENV: "c2hvcnQ=",
        })
    with pytest.raises(TaskEncryptionConfigurationError):
        TaskCipher(b"too-short")


def test_corrupted_ciphertext_is_rejected():
    cipher = make_cipher()
    envelope = cipher.encrypt(
        b"authenticated", task_id="task-a", task_type="classification",
    )
    envelope["ciphertext"] = "AAAA"

    with pytest.raises(TaskDecryptionError):
        cipher.decrypt(
            envelope, task_id="task-a", task_type="classification",
        )


def test_aad_identity_mismatch_is_rejected():
    cipher = make_cipher()
    envelope = cipher.encrypt(
        b"bound", task_id="task-a", task_type="classification",
    )

    with pytest.raises(TaskDecryptionError):
        cipher.decrypt(
            envelope, task_id="task-b", task_type="classification",
        )
    with pytest.raises(TaskDecryptionError):
        cipher.decrypt(
            envelope, task_id="task-a", task_type="embedding",
        )

    tampered = dict(envelope)
    tampered["task_id"] = "task-b"
    with pytest.raises(TaskDecryptionError):
        cipher.decrypt(
            tampered, task_id="task-b", task_type="classification",
        )


def test_encryption_key_is_not_stored_or_printed(tmp_path, caplog):
    key = make_key()
    cipher = TaskCipher.from_env({TASK_ENCRYPTION_KEY_ENV: key})
    repository = make_repository(tmp_path, cipher=cipher)
    try:
        with caplog.at_level(logging.DEBUG):
            repository.save_task_with_queue_entry(
                queued_record("task-key-scan"), sequence=0,
            )
            loaded = repository.get_task("task-key-scan")
            assert loaded is not None
        assert key not in repr(cipher)
        assert key not in caplog.text
        repository.close()
        data = Path(repository.database.path).read_bytes()
        assert key.encode() not in data
        assert b"TRUSTROUTE_TASK_ENCRYPTION_KEY" not in data
    finally:
        repository.close()


def test_no_plaintext_fallback_when_key_missing(tmp_path):
    repository = make_repository(tmp_path)
    service = new_service(repository)
    try:
        with pytest.raises(RepositoryTaskEncryptionRequired):
            service.submit_task(make_request("task-no-key"))
        assert service.queue.qsize() == 0
        assert service.list_tasks() == []
        assert repository.list_queue_entries() == []
    finally:
        repository.close()


# ======================================
# D. TaskService persistence
# ======================================


def test_submission_persists_before_memory_publication(tmp_path, monkeypatch):
    cipher = make_cipher()
    repository = make_repository(tmp_path, cipher=cipher)
    service = new_service(repository)
    try:
        original = service.registry.create_task

        def observed_create(record):
            assert repository.get_task(record.task_id) is not None
            return original(record)

        monkeypatch.setattr(service.registry, "create_task", observed_create)
        record = service.submit_task(make_request("task-observed"))

        assert repository.get_task(record.task_id).status is TaskStatus.QUEUED
        assert service.queue.contains(record.task_id)
    finally:
        repository.close()


def test_database_failure_prevents_memory_publication(tmp_path, monkeypatch):
    cipher = make_cipher()
    repository = make_repository(tmp_path, cipher=cipher)
    service = new_service(repository)
    try:
        def fail(*args, **kwargs):
            raise RepositoryError("simulated task persistence failure")

        monkeypatch.setattr(repository, "save_task_with_queue_entry", fail)
        with pytest.raises(RepositoryError):
            service.submit_task(make_request("task-db-failure"))

        assert service.queue.qsize() == 0
        assert service.list_tasks() == []
    finally:
        repository.close()


def test_duplicate_submission_is_rejected(tmp_path):
    cipher = make_cipher()
    repository = make_repository(tmp_path, cipher=cipher)
    service = new_service(repository)
    try:
        request = make_request("task-duplicate-submit")
        service.submit_task(request)

        with pytest.raises(TaskAlreadyExists):
            service.submit_task(request)

        assert len(service.list_tasks()) == 1
        assert service.queue.qsize() == 1
        assert len(repository.load_tasks()) == 1
        assert len(repository.list_queue_entries()) == 1
    finally:
        repository.close()


def test_classification_and_capability_requirements_persist(tmp_path):
    cipher = make_cipher()
    repository = make_repository(tmp_path, cipher=cipher)
    service = new_service(repository)
    try:
        record = service.submit_task(make_request(
            "task-classification",
            data_class=DataClassification.PUBLIC,
            payload={"password": "hunter2"},
            requires_gpu=True,
            min_gpu_memory_gb=4.0,
            capabilities=("classification", "gpu_compute"),
        ))
        assert record.request.data_class is DataClassification.RESTRICTED

        persisted = repository.get_task("task-classification")
        assert persisted.request.data_class is DataClassification.RESTRICTED
        assert persisted.request.required_capabilities == [
            "classification", "gpu_compute",
        ]
        assert persisted.request.requires_gpu is True
        assert persisted.request.min_gpu_memory_gb == 4.0
    finally:
        repository.close()


def test_cancellation_and_failure_transitions_persist(tmp_path):
    cipher = make_cipher()
    repository = make_repository(tmp_path, cipher=cipher)
    service = new_service(repository)
    try:
        cancelled = service.submit_task(make_request("task-cancel"))
        service.cancel_task(cancelled.task_id, cancelled.task_version)
        assert repository.get_task("task-cancel").status is TaskStatus.CANCELLED
        assert repository.list_queue_entries() == []

        failed = service.submit_task(make_request("task-fail"))
        claimed = service.claim_next_task()
        assert claimed.task_id == failed.task_id
        service.transition_task(
            failed.task_id,
            claimed.task_version,
            TaskStatus.FAILED,
            error_code="handled_failure",
        )
        persisted = repository.get_task("task-fail")
        assert persisted.status is TaskStatus.FAILED
        assert persisted.error_code == "handled_failure"
    finally:
        repository.close()


def test_completed_lifecycle_result_is_persisted_encrypted(tmp_path):
    key = make_key()
    cipher = TaskCipher.from_env({TASK_ENCRYPTION_KEY_ENV: key})
    repository = make_repository(tmp_path, cipher=cipher)
    try:
        seed_node(repository, "node-lifecycle")
        service = new_service(repository)
        submitted = service.submit_task(make_request("task-lifecycle-full"))

        filtering = service.claim_next_task()
        assert filtering.status is TaskStatus.FILTERING
        scheduled = service.transition_task(
            submitted.task_id,
            filtering.task_version,
            TaskStatus.SCHEDULED,
            selected_node_id="node-lifecycle",
            selected_trust_version=0,
        )
        running = service.transition_task(
            submitted.task_id,
            scheduled.task_version,
            TaskStatus.RUNNING,
        )
        completed = service.transition_task(
            submitted.task_id,
            running.task_version,
            TaskStatus.COMPLETED,
            result=TaskResult(
                task_id=submitted.task_id,
                node_id="node-lifecycle",
                status=TaskStatus.COMPLETED,
                success=True,
                output={"answer": "LIFECYCLE-OUTPUT-MARKER"},
            ),
        )

        assert completed.status is TaskStatus.COMPLETED
        persisted = repository.get_task(submitted.task_id)
        assert persisted.status is TaskStatus.COMPLETED
        assert persisted.result.output == {
            "answer": "LIFECYCLE-OUTPUT-MARKER",
        }
    finally:
        repository.close()

    data = (tmp_path / "tasks.db").read_bytes()
    assert b"LIFECYCLE-OUTPUT-MARKER" not in data

    reopened = reopen(tmp_path, key)
    restored = new_service(reopened)
    try:
        restored.recover_from_repository()
        recovered = restored.get_task(submitted.task_id)
        assert recovered.status is TaskStatus.COMPLETED
        assert recovered.result.output == {
            "answer": "LIFECYCLE-OUTPUT-MARKER",
        }
    finally:
        reopened.close()


def test_scheduler_scheduled_state_persists_and_removes_queue(tmp_path):
    key = make_key()
    cipher = TaskCipher.from_env({TASK_ENCRYPTION_KEY_ENV: key})
    repository = make_repository(tmp_path, cipher=cipher)
    try:
        nodes = NodeRegistry(repository=repository)
        nodes.register(NodeIdentity(
            node_id="node-dispatch",
            name="Dispatch Node",
            node_type=NodeType.EDGE_WORKER,
            endpoint="http://127.0.0.1:9501",
            capabilities=["classification", "cpu_compute"],
            created_at=NOW,
        ))
        real_now = datetime.now(timezone.utc)
        nodes.approve_node(
            "node-dispatch",
            expected_version=0,
            approved_by="persistence-admin",
            allowed_data_classes=[DataClassification.PUBLIC],
            expires_at=real_now + timedelta(hours=1),
        )
        nodes.update_runtime("node-dispatch", ResourceSnapshot(
            gpu_metrics_available=False,
            cpu_usage=10,
            memory_usage=20,
            latency_ms=4,
            collected_at=real_now,
        ))

        service = new_service(repository)
        submitted = service.submit_task(make_request(
            "task-scheduler-persisted",
            capabilities=("classification", "cpu_compute"),
        ))
        dispatcher = ExecutionDispatcher(
            task_service=service,
            node_registry=nodes,
            scheduler_engine=SchedulerEngine(),
            scheduler_scorer=SchedulerScorer(),
            scheduler_router=SchedulerRouter(),
            attempt_registry=AttemptRegistry(),
            clock=lambda: datetime.now(timezone.utc),
        )

        scheduled = dispatcher.schedule_next()

        assert scheduled is not None
        persisted = repository.get_task(submitted.task_id)
        assert persisted.status is TaskStatus.SCHEDULED
        assert persisted.selected_node_id == "node-dispatch"
        assert persisted.selected_trust_version == 1
        assert repository.list_queue_entries() == []
        assert service.queue.qsize() == 0
    finally:
        repository.close()


@pytest.mark.parametrize("evidence_kind", ["started", "attempt"])
def test_queued_task_with_execution_evidence_is_not_requeued(
    tmp_path, evidence_kind,
):
    key = make_key()
    cipher = TaskCipher.from_env({TASK_ENCRYPTION_KEY_ENV: key})
    repository = make_repository(tmp_path, cipher=cipher)
    task_id = f"task-evidence-{evidence_kind}"
    try:
        record = queued_record(task_id)
        repository.save_task_with_queue_entry(record, sequence=0)
        if evidence_kind == "started":
            repository.update_task(
                record.with_updates(
                    started_at=NOW, task_version=1,
                ),
                expected_version=0,
                remove_queue_entry=False,
            )
        else:
            seed_node(repository)
            repository.execute(
                """
                INSERT INTO attempts (
                    attempt_id, task_id, worker_id, controller_epoch,
                    selected_trust_version, status, created_at, expires_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    "attempt-evidence",
                    task_id,
                    "node-0001",
                    "epoch-0001",
                    0,
                    "offered",
                    NOW.isoformat(),
                    (NOW + timedelta(minutes=5)).isoformat(),
                ),
            )
    finally:
        repository.close()

    reopened = reopen(tmp_path, key)
    service = new_service(reopened)
    try:
        service.recover_from_repository()
        persisted = reopened.get_task(task_id)
        assert persisted.status is TaskStatus.FAILED
        assert persisted.error_code == CONTROLLER_RESTART_ERROR_CODE
        assert service.queue.qsize() == 0
        assert reopened.list_queue_entries() == []
    finally:
        reopened.close()


def test_queue_sequence_continues_after_restart(tmp_path):
    key = make_key()
    cipher = TaskCipher.from_env({TASK_ENCRYPTION_KEY_ENV: key})
    repository = make_repository(tmp_path, cipher=cipher)
    service = new_service(repository)
    try:
        for index in range(3):
            service.submit_task(make_request(
                f"task-sequence-{index}",
                priority=5,
                payload={"text": f"sequence-{index}"},
            ))
        original_sequences = [
            entry.sequence for entry in service.queue.snapshot()
        ]
    finally:
        repository.close()

    reopened = reopen(tmp_path, key)
    restored = new_service(reopened)
    try:
        restored.recover_from_repository()
        persisted_entries = reopened.list_queue_entries()
        assert [entry.sequence for entry in persisted_entries] == (
            original_sequences
        )
        assert [
            entry.sequence for entry in restored.queue.snapshot()
        ] == original_sequences

        restored.submit_task(make_request(
            "task-sequence-after-restart",
            payload={"text": "new"},
        ))
        all_entries = reopened.list_queue_entries()
        new_entry = next(
            entry for entry in all_entries
            if entry.task_id == "task-sequence-after-restart"
        )
        assert new_entry.sequence > max(original_sequences)
        assert len({entry.sequence for entry in all_entries}) == 4
    finally:
        reopened.close()


def test_lifecycle_database_failure_does_not_publish_transition(
    tmp_path, monkeypatch,
):
    cipher = make_cipher()
    repository = make_repository(tmp_path, cipher=cipher)
    service = new_service(repository)
    try:
        record = service.submit_task(make_request("task-transition-failure"))

        def fail_update(*args, **kwargs):
            raise RepositoryError("simulated transition failure")

        monkeypatch.setattr(repository, "update_task", fail_update)
        with pytest.raises(RepositoryError):
            service.claim_next_task()

        current = service.get_task(record.task_id)
        assert current.status is TaskStatus.QUEUED
        assert service.queue.contains(record.task_id)
        assert repository.get_task(record.task_id).status is TaskStatus.QUEUED
        assert len(repository.list_queue_entries()) == 1
    finally:
        repository.close()


def test_optimistic_task_version_conflict_preserves_memory_state(tmp_path):
    cipher = make_cipher()
    repository = make_repository(tmp_path, cipher=cipher)
    service = new_service(repository)
    try:
        record = service.submit_task(make_request("task-version-conflict"))
        repository.execute(
            "UPDATE tasks SET task_version = ? WHERE task_id = ?",
            (99, record.task_id),
        )

        with pytest.raises(Exception) as error:
            service.cancel_task(record.task_id, record.task_version)
        assert "version" in str(error.value).lower()

        current = service.get_task(record.task_id)
        assert current.status is TaskStatus.QUEUED
        assert service.queue.contains(record.task_id)
    finally:
        repository.close()


# ======================================
# E. Recovery
# ======================================


def test_pending_tasks_and_queue_order_survive_restart(tmp_path):
    key = make_key()
    cipher = TaskCipher.from_env({TASK_ENCRYPTION_KEY_ENV: key})
    repository = make_repository(tmp_path, cipher=cipher)
    service = new_service(repository)
    try:
        for index in range(4):
            service.submit_task(make_request(
                f"task-recover-{index}",
                priority=[5, 9, 5, 2][index],
                payload={"text": f"recover-{index}"},
            ))
        expected_order = [
            entry.task_id for entry in service.queue.snapshot()
        ]
    finally:
        repository.close()

    reopened = reopen(tmp_path, key)
    restored = new_service(reopened)
    try:
        recovered = restored.recover_from_repository()

        assert len(recovered) == 4
        assert all(record.status is TaskStatus.QUEUED for record in recovered)
        assert restored.queue.qsize() == 4
        assert [entry.task_id for entry in restored.queue.snapshot()] == (
            expected_order
        )
        assert [
            record.task_id for record in restored.list_tasks()
        ] == ["task-recover-0", "task-recover-1", "task-recover-2", "task-recover-3"]
    finally:
        reopened.close()


@pytest.mark.parametrize("status", [
    TaskStatus.FILTERING,
    TaskStatus.SCHEDULED,
    TaskStatus.RUNNING,
])
def test_unsafe_interrupted_tasks_are_failed_not_requeued(tmp_path, status):
    key = make_key()
    cipher = TaskCipher.from_env({TASK_ENCRYPTION_KEY_ENV: key})
    repository = make_repository(tmp_path, cipher=cipher)
    task_id = f"task-unsafe-{status.value}"
    try:
        record = queued_record(task_id)
        repository.save_task_with_queue_entry(record, sequence=0)
        interrupted = record.with_updates(
            status=status,
            task_version=1,
            started_at=NOW,
        )
        repository.update_task(
            interrupted,
            expected_version=0,
            remove_queue_entry=False,
        )
    finally:
        repository.close()

    reopened = reopen(tmp_path, key)
    service = new_service(reopened)
    try:
        recovered = service.recover_from_repository()
        assert len(recovered) == 1
        persisted = reopened.get_task(task_id)
        assert persisted.status is TaskStatus.FAILED
        assert persisted.error_code == CONTROLLER_RESTART_ERROR_CODE
        assert persisted.finished_at is not None
        assert service.queue.qsize() == 0
        assert reopened.list_queue_entries() == []
    finally:
        reopened.close()


def test_recovered_pending_task_can_be_claimed_only_once(tmp_path):
    key = make_key()
    cipher = TaskCipher.from_env({TASK_ENCRYPTION_KEY_ENV: key})
    repository = make_repository(tmp_path, cipher=cipher)
    try:
        service = new_service(repository)
        submitted = service.submit_task(make_request("task-recovered-once"))
    finally:
        repository.close()

    reopened = reopen(tmp_path, key)
    restored = new_service(reopened)
    try:
        restored.recover_from_repository()

        claimed = restored.claim_next_task()
        assert claimed is not None
        assert claimed.task_id == submitted.task_id
        assert claimed.status is TaskStatus.FILTERING
        assert restored.claim_next_task() is None
        assert restored.queue.qsize() == 0
        persisted = reopened.get_task(submitted.task_id)
        assert persisted.status is TaskStatus.FILTERING
        assert reopened.list_queue_entries() == []
    finally:
        reopened.close()


def test_recovered_unsafe_task_cannot_execute_twice(tmp_path):
    key = make_key()
    cipher = TaskCipher.from_env({TASK_ENCRYPTION_KEY_ENV: key})
    repository = make_repository(tmp_path, cipher=cipher)
    try:
        repository.save_task_with_queue_entry(
            queued_record("task-claim-once"), sequence=0,
        )
        queued = repository.get_task("task-claim-once")
        running = queued.with_updates(
            status=TaskStatus.RUNNING, task_version=1,
        )
        repository.update_task(
            running, expected_version=0, remove_queue_entry=True,
        )
    finally:
        repository.close()

    reopened = reopen(tmp_path, key)
    service = new_service(reopened)
    try:
        service.recover_from_repository()

        assert service.claim_next_task() is None
        assert service.queue.qsize() == 0
        assert reopened.get_task(
            "task-claim-once"
        ).status is TaskStatus.FAILED
    finally:
        reopened.close()


@pytest.mark.parametrize("status", [
    TaskStatus.COMPLETED,
    TaskStatus.FAILED,
    TaskStatus.CANCELLED,
    TaskStatus.REJECTED,
])
def test_terminal_tasks_are_preserved(tmp_path, status):
    key = make_key()
    cipher = TaskCipher.from_env({TASK_ENCRYPTION_KEY_ENV: key})
    repository = make_repository(tmp_path, cipher=cipher)
    task_id = f"task-terminal-{status.value}"
    try:
        record = queued_record(task_id).with_updates(
            status=status,
            task_version=1,
            finished_at=NOW,
            error_code=(
                "terminal_error"
                if status in {TaskStatus.FAILED, TaskStatus.REJECTED}
                else None
            ),
        )
        repository.save_task(record)
    finally:
        repository.close()

    reopened = reopen(tmp_path, key)
    service = new_service(reopened)
    try:
        service.recover_from_repository()
        persisted = reopened.get_task(task_id)
        assert persisted.status is status
        assert persisted.error_code == record.error_code
        assert service.queue.qsize() == 0
    finally:
        reopened.close()


def test_completed_result_survives_restart_encrypted(tmp_path):
    key = make_key()
    cipher = TaskCipher.from_env({TASK_ENCRYPTION_KEY_ENV: key})
    repository = make_repository(tmp_path, cipher=cipher)
    try:
        repository.save_task(completed_record(
            "task-result-restart",
            output={"answer": "RESTART-RESULT-MARKER"},
        ))
        repository.close()
        data = Path(repository.database.path).read_bytes()
        assert b"RESTART-RESULT-MARKER" not in data
    finally:
        repository.close()

    reopened = reopen(tmp_path, key)
    service = new_service(reopened)
    try:
        service.recover_from_repository()
        restored = service.get_task("task-result-restart")
        assert restored.status is TaskStatus.COMPLETED
        assert restored.result.output == {
            "answer": "RESTART-RESULT-MARKER",
        }
    finally:
        reopened.close()


def test_recovered_pending_task_identity_and_priority_preserved(tmp_path):
    key = make_key()
    cipher = TaskCipher.from_env({TASK_ENCRYPTION_KEY_ENV: key})
    repository = make_repository(tmp_path, cipher=cipher)
    original_created_at = NOW - timedelta(hours=2)
    try:
        service = new_service(repository)
        original = service.submit_task(make_request(
            "task-identity",
            created_at=original_created_at,
            priority=7,
            payload={"text": "identity"},
        ))
    finally:
        repository.close()

    reopened = reopen(tmp_path, key)
    service = new_service(reopened)
    try:
        service.recover_from_repository()
        restored = service.get_task("task-identity")
        assert restored.task_id == original.task_id
        assert restored.request.created_at == original_created_at
        assert restored.request.priority == 7
        assert restored.request.payload == {"text": "identity"}
        assert restored.status is TaskStatus.QUEUED
    finally:
        reopened.close()


# ======================================
# F. Application lifecycle
# ======================================


def test_no_database_preserves_in_memory_task_behavior(tmp_path, monkeypatch):
    monkeypatch.delenv("DATABASE_URL", raising=False)
    monkeypatch.delenv(TASK_ENCRYPTION_KEY_ENV, raising=False)
    monkeypatch.setattr("backend.main.load_database_url", lambda: None)

    app = create_app(
        node_secrets={},
        audit_logger=audit_logger(tmp_path),
        execution_tick_interval=3600.0,
    )
    try:
        assert app.state.repository is None
        with TestClient(app):
            service = app.state.task_service
            record = service.submit_task(make_request(
                "task-memory", payload={"text": "memory"},
            ))
            assert record.status is TaskStatus.QUEUED
            assert service.queue.qsize() == 1
    finally:
        pass


def test_persistent_startup_restores_nodes_tasks_and_queue(
    tmp_path, monkeypatch,
):
    key = make_key()
    configure_persistent_app(monkeypatch, tmp_path, key, "lifecycle.db")

    first_app = create_app(
        node_secrets={},
        audit_logger=audit_logger(tmp_path),
        execution_tick_interval=3600.0,
    )
    with TestClient(first_app):
        first_app.state.node_registry.register(NodeIdentity(
            node_id="node-lifecycle",
            name="Lifecycle Node",
            node_type=NodeType.EDGE_WORKER,
            endpoint="http://127.0.0.1:9401",
            capabilities=["classification"],
            created_at=NOW,
        ))
        service = first_app.state.task_service
        service.submit_task(make_request(
            "task-lifecycle-low", priority=3, payload={"text": "low"},
        ))
        service.submit_task(make_request(
            "task-lifecycle-high", priority=8, payload={"text": "high"},
        ))
        expected_order = [entry.task_id for entry in service.queue.snapshot()]

    second_app = create_app(
        node_secrets={},
        audit_logger=audit_logger(tmp_path),
        execution_tick_interval=3600.0,
    )
    with TestClient(second_app):
        restored_service = second_app.state.task_service
        assert restored_service.queue.qsize() == 2
        assert [
            entry.task_id for entry in restored_service.queue.snapshot()
        ] == expected_order
        assert restored_service.get_task(
            "task-lifecycle-low"
        ).status is TaskStatus.QUEUED
        node = second_app.state.node_registry.get(
            "node-lifecycle", refresh_runtime=False,
        )
        assert node is not None
        assert node.runtime.status.value == "offline"


def test_task_api_persists_status_and_auth_across_restart(
    tmp_path, monkeypatch,
):
    key = make_key()
    configure_persistent_app(monkeypatch, tmp_path, key, "task-api.db")
    monkeypatch.setenv("TRUSTROUTE_ADMIN_ID", ADMIN_ID)
    monkeypatch.setenv("TRUSTROUTE_ADMIN_TOKEN", ADMIN_TOKEN)

    marker = "TASK-API-PERSISTED-PAYLOAD-MARKER"
    body = {
        "task_type": TaskType.CLASSIFICATION.value,
        "payload": {"schema_version": 1, "text": marker},
    }

    first_app = create_app(
        node_secrets={},
        audit_logger=audit_logger(tmp_path),
        execution_tick_interval=3600.0,
    )
    with TestClient(first_app) as client:
        response = client.post(TASKS, json=body, headers=AUTH)
        assert response.status_code == 201
        task_id = response.json()["task_id"]
        assert response.json()["status"] == TaskStatus.QUEUED.value
        assert marker not in response.text

    data = (tmp_path / "task-api.db").read_bytes()
    assert marker.encode() not in data

    second_app = create_app(
        node_secrets={},
        audit_logger=audit_logger(tmp_path),
        execution_tick_interval=3600.0,
    )
    with TestClient(second_app) as client:
        response = client.get(f"{TASKS}/{task_id}", headers=AUTH)
        assert response.status_code == 200
        assert response.json()["status"] == TaskStatus.QUEUED.value
        assert marker not in response.text

        result = client.get(f"{TASKS}/{task_id}/result", headers=AUTH)
        assert result.status_code == 409


def test_completed_task_result_is_queryable_after_restart(
    tmp_path, monkeypatch,
):
    key = make_key()
    configure_persistent_app(monkeypatch, tmp_path, key, "task-result-api.db")
    monkeypatch.setenv("TRUSTROUTE_ADMIN_ID", ADMIN_ID)
    monkeypatch.setenv("TRUSTROUTE_ADMIN_TOKEN", ADMIN_TOKEN)

    cipher = TaskCipher.from_env({TASK_ENCRYPTION_KEY_ENV: key})
    repository = make_repository(
        tmp_path, cipher=cipher, name="task-result-api.db",
    )
    try:
        repository.save_task(completed_record(
            "task-result-api",
            output={"answer": "HISTORICAL-RESULT-MARKER"},
        ))
    finally:
        repository.close()

    app = create_app(
        node_secrets={},
        audit_logger=audit_logger(tmp_path),
        execution_tick_interval=3600.0,
    )
    with TestClient(app) as client:
        response = client.get(
            f"{TASKS}/task-result-api/result", headers=AUTH,
        )
        assert response.status_code == 200
        body = response.json()
        assert body["status"] == TaskStatus.COMPLETED.value
        assert body["result"]["output"] == {
            "answer": "HISTORICAL-RESULT-MARKER",
        }
        assert b"HISTORICAL-RESULT-MARKER" not in (
            tmp_path / "task-result-api.db"
        ).read_bytes()


def test_corrupt_persisted_state_fails_startup_before_runner(
    tmp_path, monkeypatch,
):
    key = make_key()
    url = configure_persistent_app(
        monkeypatch, tmp_path, key, "corrupt.db",
    )
    cipher = TaskCipher.from_env({TASK_ENCRYPTION_KEY_ENV: key})
    repository = make_repository(tmp_path, cipher=cipher, name="corrupt.db")
    try:
        repository.save_task(queued_record("task-corrupt-startup"))
    finally:
        repository.close()

    app = create_app(
        node_secrets={},
        audit_logger=audit_logger(tmp_path),
        execution_tick_interval=3600.0,
    )
    assert url.endswith("corrupt.db")
    with pytest.raises(RepositoryDataError):
        with TestClient(app):
            pass
    assert not hasattr(app.state, "execution_runner")
    assert not hasattr(app.state, "task_service")


def test_shutdown_closes_database_resources(tmp_path, monkeypatch):
    key = make_key()
    configure_persistent_app(monkeypatch, tmp_path, key, "shutdown.db")
    app = create_app(
        node_secrets={},
        audit_logger=audit_logger(tmp_path),
        execution_tick_interval=3600.0,
    )
    with TestClient(app):
        assert app.state.database.connected is True

    assert app.state.database.connected is False


def test_repeated_lifespan_entry_does_not_duplicate_tasks(
    tmp_path, monkeypatch,
):
    key = make_key()
    configure_persistent_app(monkeypatch, tmp_path, key, "reentry.db")
    app = create_app(
        node_secrets={},
        audit_logger=audit_logger(tmp_path),
        execution_tick_interval=3600.0,
    )

    with TestClient(app):
        app.state.task_service.submit_task(make_request(
            "task-reentry", payload={"text": "once"},
        ))

    with TestClient(app):
        service = app.state.task_service
        assert len(service.list_tasks()) == 1
        assert service.queue.qsize() == 1
        assert len(app.state.repository.load_tasks()) == 1
        assert len(app.state.repository.list_queue_entries()) == 1


def test_database_requires_task_encryption_key_at_startup(
    tmp_path, monkeypatch,
):
    monkeypatch.setenv(
        "DATABASE_URL",
        f"sqlite:///{(tmp_path / 'no-key.db').as_posix()}",
    )
    monkeypatch.delenv(TASK_ENCRYPTION_KEY_ENV, raising=False)
    monkeypatch.setattr(
        "backend.core.config.ENV_FILE", tmp_path / "no-key.env",
    )

    with pytest.raises(TaskEncryptionConfigurationError):
        create_app(
            node_secrets={},
            audit_logger=audit_logger(tmp_path),
        )

    monkeypatch.setenv(TASK_ENCRYPTION_KEY_ENV, "not-a-valid-key")
    with pytest.raises(TaskEncryptionConfigurationError):
        create_app(
            node_secrets={},
            audit_logger=audit_logger(tmp_path),
        )
