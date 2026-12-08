"""Focused coverage for Stage 4.6.5.3 recovery/lifecycle integration."""

from __future__ import annotations

import os
import subprocess
import sys
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from threading import Event, Thread
from uuid import uuid4

import pytest
from fastapi.testclient import TestClient

from backend.audit.audit_logger import JSONLAuditLogger
from backend.database.ownership import ControllerOwnershipError
from backend.database.repository import (
    ControllerRecoveryCommitUncertain,
    SQLiteRepository,
)
from backend.main import create_app
from backend.models.execution import (
    AttemptStatus,
    ExecutionAttempt,
    ExecutionResponse,
    ResultReceipt,
)
from backend.models.identity import NodeIdentity, NodeType
from backend.models.result import TaskResult
from backend.models.runtime_state import ResourceSnapshot, RuntimeStatus
from backend.models.task import TaskRequest, TaskStatus, TaskType
from backend.models.task_record import TaskRecord
from backend.models.trust_state import DataClassification, TrustStatus
from backend.nodes.registry import NodeRegistry
from backend.security.task_encryption import (
    TASK_ENCRYPTION_KEY_ENV,
    TaskCipher,
    generate_task_encryption_key,
)
from backend.services.attempt_registry import AttemptNotFound
from backend.services.execution_runner import ExecutionRunner
from backend.tasks.registry import TaskRegistry
from backend.tasks.task_queue import TaskQueue


WORKER_ID = "recovery-worker"
ADMIN_ID = "recovery-admin"
ADMIN_TOKEN = "recovery-admin-token-0123456789abcdef"
AUTH = {"Authorization": f"Bearer {ADMIN_TOKEN}"}
TASKS = "/api/v1/tasks"
NOW = datetime.now(timezone.utc).replace(microsecond=0)
ATTEMPT_TTL = timedelta(minutes=5)


@dataclass
class PersistentCase:
    tmp_path: Path
    url: str
    key: str


def make_case(monkeypatch, tmp_path: Path, name: str = "recovery.db") -> PersistentCase:
    key = generate_task_encryption_key()
    url = f"sqlite:///{(tmp_path / name).as_posix()}"
    monkeypatch.setenv("DATABASE_URL", url)
    monkeypatch.setenv(TASK_ENCRYPTION_KEY_ENV, key)
    monkeypatch.setenv("TRUSTROUTE_ADMIN_ID", ADMIN_ID)
    monkeypatch.setenv("TRUSTROUTE_ADMIN_TOKEN", ADMIN_TOKEN)
    return PersistentCase(tmp_path=tmp_path, url=url, key=key)


def make_repository(url: str, key: str) -> tuple[SQLiteRepository, TaskCipher]:
    cipher = TaskCipher.from_env({TASK_ENCRYPTION_KEY_ENV: key})
    repository = SQLiteRepository.from_url(url, task_cipher=cipher)
    repository.initialize()
    return repository, cipher


def make_audit_logger(tmp_path: Path) -> JSONLAuditLogger:
    return JSONLAuditLogger(
        tmp_path / "audit.jsonl",
        fsync=False,
        env_file=tmp_path / ".env",
    )


def make_app(tmp_path: Path, url: str, *, tick: float = 3600.0):
    return create_app(
        node_secrets={},
        audit_logger=make_audit_logger(tmp_path),
        execution_tick_interval=tick,
        database_url=url,
    )


def seed_node(repository: SQLiteRepository, *, online: bool = False):
    registry = NodeRegistry(repository=repository)
    registered = registry.register(NodeIdentity(
        node_id=WORKER_ID,
        name="Recovery Worker",
        node_type=NodeType.EDGE_WORKER,
        endpoint="http://127.0.0.1:9711",
        capabilities=["classification"],
        created_at=NOW,
    ))
    approved = registry.approve_node(
        WORKER_ID,
        expected_version=registered.trust.version,
        approved_by=ADMIN_ID,
        allowed_data_classes=[DataClassification.INTERNAL],
        expires_at=NOW + timedelta(hours=1),
    )
    if online:
        registry.update_runtime(WORKER_ID, ResourceSnapshot(
            gpu_metrics_available=False,
            cpu_usage=8,
            memory_usage=12,
            latency_ms=3,
            collected_at=NOW,
        ))
    return approved


def make_request(
    task_id: str,
    *,
    priority: int = 5,
    payload_marker: str = "payload",
) -> TaskRequest:
    return TaskRequest(
        task_id=task_id,
        task_type=TaskType.CLASSIFICATION,
        data_class=DataClassification.INTERNAL,
        required_capabilities=["classification"],
        priority=priority,
        payload={"text": payload_marker},
        created_at=NOW,
    )


def queued_record(task_id: str, *, priority: int = 5) -> TaskRecord:
    return TaskRecord(
        request=make_request(task_id, priority=priority),
        status=TaskStatus.QUEUED,
        created_at=NOW,
        updated_at=NOW,
        task_version=0,
    )


def seed_safe_queue(
    repository: SQLiteRepository,
    task_id: str,
    *,
    priority: int = 5,
    sequence: int = 0,
) -> TaskRecord:
    record = queued_record(task_id, priority=priority)
    repository.save_task_with_queue_entry(
        record,
        sequence=sequence,
        enqueued_at=NOW,
    )
    return record


def completed_history(
    repository: SQLiteRepository,
    task_id: str,
    *,
    output_marker: str = "HISTORICAL-RESULT",
) -> tuple[TaskRecord, ExecutionAttempt, ResultReceipt]:
    result = TaskResult(
        task_id=task_id,
        node_id=WORKER_ID,
        status=TaskStatus.COMPLETED,
        success=True,
        output={"answer": output_marker},
        created_at=NOW + timedelta(seconds=4),
    )
    task = TaskRecord(
        request=make_request(task_id),
        status=TaskStatus.COMPLETED,
        created_at=NOW,
        updated_at=NOW + timedelta(seconds=1),
        started_at=NOW + timedelta(seconds=2),
        finished_at=NOW + timedelta(seconds=4),
        selected_node_id=WORKER_ID,
        selected_trust_version=1,
        result=result,
        task_version=4,
    )
    attempt = ExecutionAttempt(
        task_id=task_id,
        worker_id=WORKER_ID,
        selected_trust_version=1,
        controller_epoch=uuid4(),
        created_at=NOW + timedelta(seconds=1),
        expires_at=NOW + ATTEMPT_TTL,
    ).with_updates(
        status=AttemptStatus.RUNNING,
        started_at=NOW + timedelta(seconds=2),
    ).with_updates(
        status=AttemptStatus.COMPLETED,
        finished_at=NOW + timedelta(seconds=4),
        result_digest="a" * 64,
    )
    receipt = ResultReceipt(
        attempt_id=attempt.attempt_id,
        task_id=task_id,
        worker_id=WORKER_ID,
        controller_epoch=attempt.controller_epoch,
        status=TaskStatus.COMPLETED,
        task_version=task.task_version,
        result_digest=attempt.result_digest,
        accepted_at=attempt.finished_at,
    )
    repository.save_task(task)
    repository.save_attempt(attempt)
    repository.save_receipt(receipt)
    return task, attempt, receipt


def interrupted_running(
    repository: SQLiteRepository,
    task_id: str,
) -> tuple[TaskRecord, ExecutionAttempt]:
    task = TaskRecord(
        request=make_request(task_id),
        status=TaskStatus.RUNNING,
        created_at=NOW,
        updated_at=NOW + timedelta(seconds=1),
        started_at=NOW + timedelta(seconds=1),
        selected_node_id=WORKER_ID,
        selected_trust_version=1,
        task_version=2,
    )
    repository.save_task(task)
    attempt = ExecutionAttempt(
        task_id=task_id,
        worker_id=WORKER_ID,
        selected_trust_version=1,
        controller_epoch=uuid4(),
        created_at=NOW,
        expires_at=NOW + ATTEMPT_TTL,
    ).with_updates(
        status=AttemptStatus.RUNNING,
        started_at=NOW + timedelta(seconds=1),
    )
    repository.save_attempt(attempt)
    return task, attempt


def legacy_completed(repository: SQLiteRepository, task_id: str) -> TaskRecord:
    task = TaskRecord(
        request=make_request(task_id),
        status=TaskStatus.COMPLETED,
        created_at=NOW,
        updated_at=NOW + timedelta(seconds=1),
        finished_at=NOW + timedelta(seconds=1),
        result=TaskResult(
            task_id=task_id,
            status=TaskStatus.COMPLETED,
            success=True,
            output={"answer": "LEGACY-RESULT"},
            created_at=NOW + timedelta(seconds=1),
        ),
        task_version=1,
    )
    repository.save_task(task)
    return task


def persisted_state(url: str, key: str):
    repository, _ = make_repository(url, key)
    try:
        return (
            tuple(task.model_dump(mode="json") for task in repository.load_tasks()),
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
    finally:
        repository.close()


def test_create_app_does_not_recover_or_reconcile(tmp_path, monkeypatch):
    case = make_case(monkeypatch, tmp_path)
    repository, _ = make_repository(case.url, case.key)
    try:
        seed_node(repository, online=True)
        task, attempt = interrupted_running(repository, "not-yet-recovered")
        before = (
            repository.get_task(task.task_id),
            attempt,
            repository.get_controller_state(),
        )
    finally:
        repository.close()

    app = make_app(tmp_path, case.url)

    assert not hasattr(app.state, "task_service")
    assert not hasattr(app.state, "execution_runner")
    assert not hasattr(app.state, "attempt_registry")
    assert app.state._execution_lifespan_state == "idle"
    check, _ = make_repository(case.url, case.key)
    try:
        assert check.load_nodes()[0].runtime.status is RuntimeStatus.ONLINE
    finally:
        check.close()
    after = persisted_state(case.url, case.key)
    assert after[0][0]["status"] == TaskStatus.RUNNING.value
    assert after[4] is None
    assert before[2] is None

    with TestClient(app):
        assert app.state.task_service.get_task(
            task.task_id
        ).status is TaskStatus.FAILED
        assert app.state.repository.get_controller_state() is not None

    assert not hasattr(app.state, "task_service")
    assert not hasattr(app.state, "execution_runner")
    assert app.state.database.connected is False
    assert app.state._execution_lifespan_state == "idle"


def test_empty_database_starts_normally_and_recovers_once(tmp_path, monkeypatch):
    case = make_case(monkeypatch, tmp_path)
    repository, _ = make_repository(case.url, case.key)
    repository.close()
    original = SQLiteRepository.recover_controller_state
    calls = []

    def counted(self):
        calls.append(self)
        return original(self)

    monkeypatch.setattr(SQLiteRepository, "recover_controller_state", counted)
    app = make_app(tmp_path, case.url)
    assert calls == []

    with TestClient(app):
        assert len(calls) == 1
        assert app.state.recovery_snapshot.tasks == ()
        assert app.state.execution_enabled is True
        assert app.state.execution_paused is False
        assert app.state.execution_started is True
        state = app.state.repository.get_controller_state()
        assert app.state.execution_dispatcher._attempts.controller_epoch == state.epoch
        assert app.state.execution_dispatcher._attempts.active_attempt_count() == 0
        assert len(app.state.resource_reservations) == 0

    assert app.state.database.connected is False


def test_existing_epoch_rotates_exactly_once_per_successful_startup(
    tmp_path, monkeypatch,
):
    case = make_case(monkeypatch, tmp_path)
    repository, _ = make_repository(case.url, case.key)
    initial = repository.initialize_controller_epoch()
    repository.close()
    original = SQLiteRepository.recover_controller_state
    calls = []

    def counted(self):
        calls.append(self)
        return original(self)

    monkeypatch.setattr(SQLiteRepository, "recover_controller_state", counted)
    app = make_app(tmp_path, case.url)

    with TestClient(app):
        assert len(calls) == 1
        first = app.state.recovery_snapshot
        assert first.previous_controller_epoch == initial.epoch
        assert first.controller_epoch != initial.epoch
        assert app.state.execution_dispatcher._attempts.controller_epoch == first.controller_epoch
        first_epoch = first.controller_epoch
        first_dispatcher = app.state.execution_dispatcher

    with TestClient(app):
        assert len(calls) == 2
        second = app.state.recovery_snapshot
        assert second.previous_controller_epoch == first_epoch
        assert second.controller_epoch != first_epoch
        assert app.state.execution_dispatcher is not first_dispatcher
        assert app.state._execution_lifespan_state == "active"

    assert app.state.database.connected is False


def test_attempt_registry_is_constructed_once_per_startup(tmp_path, monkeypatch):
    case = make_case(monkeypatch, tmp_path)
    repository, _ = make_repository(case.url, case.key)
    repository.close()
    constructions = []
    from backend.services import attempt_registry as attempt_registry_module

    class CountingAttemptRegistry(attempt_registry_module.AttemptRegistry):
        def __init__(self, *args, **kwargs):
            constructions.append(1)
            super().__init__(*args, **kwargs)

    monkeypatch.setattr("backend.main.AttemptRegistry", CountingAttemptRegistry)
    app = make_app(tmp_path, case.url)
    assert constructions == []
    with TestClient(app):
        assert len(constructions) == 1
        assert isinstance(app.state.attempt_registry, CountingAttemptRegistry)
    assert constructions == [1]


def test_runner_is_constructed_once_per_startup(tmp_path, monkeypatch):
    case = make_case(monkeypatch, tmp_path)
    repository, _ = make_repository(case.url, case.key)
    repository.close()
    constructions = []
    original_runner = ExecutionRunner

    class CountingRunner(original_runner):
        def __init__(self, *args, **kwargs):
            constructions.append(1)
            super().__init__(*args, **kwargs)

    monkeypatch.setattr("backend.main.ExecutionRunner", CountingRunner)
    app = make_app(tmp_path, case.url)
    assert constructions == []
    with TestClient(app):
        assert len(constructions) == 1
        assert isinstance(app.state.execution_runner, CountingRunner)
    assert constructions == [1]


def test_node_hydration_preserves_trust_and_forces_runtime_offline(
    tmp_path, monkeypatch,
):
    case = make_case(monkeypatch, tmp_path)
    repository, _ = make_repository(case.url, case.key)
    seed_node(repository, online=True)
    repository.close()

    app = make_app(tmp_path, case.url)
    with TestClient(app):
        node = app.state.node_registry.get(WORKER_ID, refresh_runtime=False)
        assert node is not None
        assert node.trust.status is TrustStatus.TRUSTED
        assert node.trust.version == 1
        assert node.trust.allowed_data_classes == [DataClassification.INTERNAL]
        assert node.trust.expires_at == NOW + timedelta(hours=1)
        assert node.runtime.status is RuntimeStatus.OFFLINE
        assert "Controller restart" in (node.runtime.reason or "")
        assert node.runtime.cpu_usage == 8
        assert node.runtime.memory_usage == 12
        assert node.runtime.latency_ms == 3
        assert app.state.node_registry._heartbeat_times == {}
        persisted = app.state.repository.load_nodes()
        assert persisted[0].runtime.status is RuntimeStatus.OFFLINE
        assert app.state.execution_dispatcher._nodes is app.state.node_registry


def test_task_queue_and_interruption_hydration(tmp_path, monkeypatch):
    case = make_case(monkeypatch, tmp_path)
    repository, _ = make_repository(case.url, case.key)
    seed_node(repository)
    safe_a = seed_safe_queue(
        repository, "safe-a", priority=8, sequence=0,
    )
    safe_b = seed_safe_queue(
        repository, "safe-b", priority=3, sequence=1,
    )
    interrupted_task, interrupted_attempt = interrupted_running(
        repository, "interrupted",
    )
    repository.close()

    app = make_app(tmp_path, case.url)
    with TestClient(app) as client:
        service = app.state.task_service
        interrupted_response = client.get(
            f"{TASKS}/{interrupted_task.task_id}", headers=AUTH,
        )
        assert interrupted_response.status_code == 200
        assert interrupted_response.json()["status"] == TaskStatus.FAILED.value
        assert interrupted_response.json()["error_code"] == (
            "controller_restart_execution_state_unknown"
        )
        assert [
            entry.task_id for entry in service.queue.snapshot()
        ] == ["safe-a", "safe-b"]
        assert [
            (entry.priority, entry.sequence)
            for entry in service.queue.snapshot()
        ] == [(8, 0), (3, 1)]
        assert service.queue.qsize() == 2
        assert [
            (entry.priority, entry.sequence)
            for entry in app.state.recovery_snapshot.queue_entries
        ] == [(8, 0), (3, 1)]
        assert service.get_task(safe_a.task_id).task_version == 0
        assert service.get_task(safe_b.task_id).task_version == 0
        assert service.get_task(
            safe_a.task_id
        ).created_at == safe_a.created_at
        assert service.get_task(
            safe_a.task_id
        ).request.priority == safe_a.request.priority
        assert service.get_task(
            interrupted_task.task_id
        ).status is TaskStatus.FAILED
        assert service.get_task(
            interrupted_task.task_id
        ).error_code == "controller_restart_execution_state_unknown"
        assert service.queue.contains(interrupted_task.task_id) is False
        assert app.state.recovery_snapshot.failed_interrupted_task_count == 1
        persisted = {
            task.task_id: task for task in app.state.repository.load_tasks()
        }
        assert persisted[interrupted_task.task_id] == service.get_task(
            interrupted_task.task_id
        )
        assert len(app.state.recovery_snapshot.tasks) == 3


def test_historical_attempt_and_receipt_indexes_are_separate(tmp_path, monkeypatch):
    case = make_case(monkeypatch, tmp_path)
    repository, _ = make_repository(case.url, case.key)
    seed_node(repository)
    task, attempt, receipt = completed_history(repository, "historical")
    seed_safe_queue(repository, "safe-queue")
    repository.close()

    app = make_app(tmp_path, case.url)
    with TestClient(app):
        registry = app.state.attempt_registry
        assert registry.get_for_task(task.task_id) is None
        assert registry.get_receipt(attempt.attempt_id) is None
        with pytest.raises(AttemptNotFound):
            registry.get_attempt(attempt.attempt_id)
        historical = registry.get_historical_for_task(task.task_id)
        assert historical == attempt
        assert registry.get_historical_attempt(attempt.attempt_id) == attempt
        assert registry.get_historical_receipt(attempt.attempt_id) == receipt
        assert registry.historical_attempt_count() == 1
        assert registry.historical_receipt_count() == 1
        assert registry.active_attempt_count() == 0
        assert registry.list_expired(NOW + timedelta(days=1)) == []
        assert app.state.execution_dispatcher.get_offer_for_worker(WORKER_ID) is None
        assert app.state.execution_dispatcher.get_offer(task.task_id) is None
        assert len(app.state.resource_reservations) == 0
        assert app.state.attempt_registry is not None
        assert app.state.recovery_snapshot.attempts == (attempt,)
        assert app.state.recovery_snapshot.receipts == (receipt,)


def test_administrator_historical_queries_after_restart(tmp_path, monkeypatch):
    case = make_case(monkeypatch, tmp_path)
    repository, _ = make_repository(case.url, case.key)
    seed_node(repository)
    task, attempt, receipt = completed_history(repository, "query-history")
    repository.close()

    app = make_app(tmp_path, case.url)
    with TestClient(app) as client:
        response = client.get(f"{TASKS}/{task.task_id}", headers=AUTH)
        assert response.status_code == 200
        assert response.json()["status"] == TaskStatus.COMPLETED.value
        assert response.json()["task_version"] == task.task_version

        response = client.get(f"{TASKS}/{task.task_id}/attempt", headers=AUTH)
        assert response.status_code == 200
        body = response.json()
        assert body["attempt"]["attempt_id"] == str(attempt.attempt_id)
        assert body["attempt"]["worker_id"] == WORKER_ID
        assert body["attempt"]["controller_epoch"] == str(attempt.controller_epoch)
        assert body["attempt"]["status"] == AttemptStatus.COMPLETED.value
        assert body["attempt"]["result_digest"] == attempt.result_digest
        assert body["receipt"]["result_digest"] == receipt.result_digest
        assert body["receipt"]["accepted_at"] == (
            receipt.accepted_at.isoformat().replace("+00:00", "Z")
        )

        response = client.get(f"{TASKS}/{task.task_id}/result", headers=AUTH)
        assert response.status_code == 200
        body = response.json()
        assert body["status"] == TaskStatus.COMPLETED.value
        assert body["result"]["output"] == {"answer": "HISTORICAL-RESULT"}
        assert body["receipt"]["attempt_id"] == str(attempt.attempt_id)
        assert body["receipt"]["result_digest"] == receipt.result_digest


def test_legacy_completed_task_without_receipt_remains_compatible(tmp_path, monkeypatch):
    case = make_case(monkeypatch, tmp_path)
    repository, _ = make_repository(case.url, case.key)
    seed_node(repository)
    task = legacy_completed(repository, "legacy-query")
    repository.close()

    app = make_app(tmp_path, case.url)
    with TestClient(app) as client:
        result = client.get(f"{TASKS}/{task.task_id}/result", headers=AUTH)
        assert result.status_code == 200
        assert result.json()["result"]["output"] == {"answer": "LEGACY-RESULT"}
        assert result.json()["receipt"] is None
        attempt = client.get(f"{TASKS}/{task.task_id}/attempt", headers=AUTH)
        assert attempt.status_code == 404


def test_administrator_queries_still_require_authentication(tmp_path, monkeypatch):
    case = make_case(monkeypatch, tmp_path)
    repository, _ = make_repository(case.url, case.key)
    seed_node(repository)
    completed_history(repository, "auth-history")
    repository.close()

    app = make_app(tmp_path, case.url)
    with TestClient(app) as client:
        for path in (
            f"{TASKS}/auth-history",
            f"{TASKS}/auth-history/attempt",
            f"{TASKS}/auth-history/result",
        ):
            response = client.get(path)
            assert response.status_code == 401


def test_historical_attempts_are_not_live_worker_execution_state(tmp_path, monkeypatch):
    case = make_case(monkeypatch, tmp_path)
    repository, _ = make_repository(case.url, case.key)
    seed_node(repository)
    task, attempt = interrupted_running(repository, "isolated-history")
    repository.close()

    app = make_app(tmp_path, case.url)
    with TestClient(app) as client:
        dispatcher = app.state.execution_dispatcher
        assert dispatcher.get_offer_for_worker(WORKER_ID) is None
        assert dispatcher.get_offer(task.task_id) is None
        assert dispatcher.expire_attempts() == []
        with pytest.raises(AttemptNotFound):
            dispatcher.start(task.task_id, attempt.attempt_id, WORKER_ID)
        with pytest.raises(AttemptNotFound):
            dispatcher.submit_result(
                WORKER_ID,
                ExecutionResponse(
                    attempt_id=attempt.attempt_id,
                    task_id=task.task_id,
                    controller_epoch=attempt.controller_epoch,
                    success=True,
                    output={"answer": "must-not-apply"},
                ),
            )
        historical = app.state.attempt_registry.get_historical_attempt(
            attempt.attempt_id,
        )
        assert historical is not None
        assert historical.status is AttemptStatus.CANCELLED
        assert app.state.repository.get_task(task.task_id).status is TaskStatus.FAILED
        assert app.state.repository.get_receipt(attempt.attempt_id) is None

        start = client.post(
            "/api/v1/worker/start",
            json={},
            headers={"Authorization": "Bearer " + "0" * 64},
        )
        assert start.status_code in {401, 403, 404, 409, 422}


def test_recovered_history_pauses_direct_scheduling_and_grants(tmp_path, monkeypatch):
    case = make_case(monkeypatch, tmp_path)
    repository, _ = make_repository(case.url, case.key)
    seed_node(repository)
    safe = seed_safe_queue(repository, "paused-safe")
    completed_history(repository, "paused-history")
    repository.close()

    app = make_app(tmp_path, case.url)
    with TestClient(app) as client:
        assert app.state.execution_enabled is True
        assert app.state.execution_paused is False
        assert app.state.execution_started is True
        assert app.state.execution_pause_reason is None
        assert app.state.recovery_admission.isolated_worker_ids == ()
        assert app.state.recovery_admission.status_summary(
            [WORKER_ID]
        )["awaiting_heartbeat"] == 1
        health = client.get("/health").json()
        assert health["status"] == "ok"
        assert health["execution_paused"] is False
        assert health["execution_state"] == "waiting_for_workers"
        assert health["recovery_admission"]["active"] is True
        assert health["recovery_admission"]["awaiting_heartbeat"] == 1

        service = app.state.task_service
        queue_before = service.queue.snapshot()
        assert app.state.execution_dispatcher.schedule_next() is None
        assert service.queue.snapshot() == queue_before
        assert service.get_task(safe.task_id).status is TaskStatus.QUEUED

        new_task = service.submit_task(make_request("submitted-while-paused"))
        assert service.get_task(new_task.task_id).status is TaskStatus.QUEUED
        assert service.queue.contains(new_task.task_id) is True
        assert app.state.execution_dispatcher.schedule_next() is None
        assert service.queue.contains(new_task.task_id) is True

        with pytest.raises(AttemptNotFound):
            app.state.execution_dispatcher.start(
                safe.task_id, uuid4(), WORKER_ID,
            )
        assert app.state.execution_dispatcher.execution_admission_paused is False

        assert client.get(f"{TASKS}/{safe.task_id}", headers=AUTH).status_code == 200
        assert client.get(
            f"{TASKS}/paused-history/result", headers=AUTH,
        ).status_code == 200


def test_fresh_empty_database_allows_normal_execution(tmp_path, monkeypatch):
    case = make_case(monkeypatch, tmp_path)
    repository, _ = make_repository(case.url, case.key)
    repository.close()

    app = make_app(tmp_path, case.url)
    with TestClient(app):
        assert app.state.execution_enabled is True
        assert app.state.execution_paused is False
        assert app.state.execution_started is True
        registry = app.state.node_registry
        registered = registry.register(NodeIdentity(
            node_id=WORKER_ID,
            name="Fresh Worker",
            node_type=NodeType.EDGE_WORKER,
            endpoint="http://127.0.0.1:9712",
            capabilities=["classification"],
            created_at=NOW,
        ))
        registry.approve_node(
            WORKER_ID,
            expected_version=registered.trust.version,
            approved_by=ADMIN_ID,
            allowed_data_classes=[DataClassification.INTERNAL],
            expires_at=NOW + timedelta(hours=1),
        )
        registry.update_runtime(WORKER_ID, ResourceSnapshot(
            gpu_metrics_available=False,
            cpu_usage=5,
            memory_usage=7,
            latency_ms=2,
            collected_at=NOW,
        ))
        service = app.state.task_service
        task = service.submit_task(make_request("fresh-execution"))
        scheduled = app.state.execution_dispatcher.schedule_next()
        assert scheduled is not None
        assert scheduled.task_id == task.task_id
        assert scheduled.status is TaskStatus.SCHEDULED


def test_repeated_restart_keeps_admission_paused(tmp_path, monkeypatch):
    case = make_case(monkeypatch, tmp_path)
    repository, _ = make_repository(case.url, case.key)
    seed_node(repository)
    seed_safe_queue(repository, "persistent-pause")
    repository.close()

    first_app = make_app(tmp_path, case.url)
    with TestClient(first_app):
        assert first_app.state.execution_paused is False
        assert first_app.state.execution_started is True
        assert first_app.state.recovery_admission.active is True
        assert first_app.state.recovery_admission.status_summary(
            [WORKER_ID]
        )["awaiting_heartbeat"] == 1
        assert first_app.state.execution_dispatcher.schedule_next() is None

    second_app = make_app(tmp_path, case.url)
    with TestClient(second_app):
        assert second_app.state.execution_paused is False
        assert second_app.state.execution_enabled is True
        assert second_app.state.recovery_admission.active is True
        assert second_app.state.recovery_admission.status_summary(
            [WORKER_ID]
        )["awaiting_heartbeat"] == 1
        assert second_app.state.execution_dispatcher.schedule_next() is None
        assert second_app.state.task_service.queue.qsize() == 1


def test_paused_runner_tick_does_not_consume_restored_queue(tmp_path, monkeypatch):
    case = make_case(monkeypatch, tmp_path)
    repository, _ = make_repository(case.url, case.key)
    seed_node(repository)
    seed_safe_queue(repository, "runner-pause")
    repository.close()

    app = make_app(tmp_path, case.url)
    with TestClient(app):
        service = app.state.task_service
        before = service.queue.snapshot()
        assert app.state.execution_started is True
        assert app.state.execution_dispatcher.schedule_next() is None
        assert service.queue.snapshot() == before
        assert service.get_task("runner-pause").status is TaskStatus.QUEUED


def test_repeated_restart_retains_interruption_evidence(tmp_path, monkeypatch):
    case = make_case(monkeypatch, tmp_path)
    repository, _ = make_repository(case.url, case.key)
    seed_node(repository)
    task, attempt = interrupted_running(repository, "repeat-evidence")
    repository.close()

    first_app = make_app(tmp_path, case.url)
    with TestClient(first_app):
        first_snapshot = first_app.state.recovery_snapshot
        assert first_snapshot.interrupted_worker_ids == (WORKER_ID,)
        assert first_app.state.recovery_admission.isolated_worker_ids == (
            WORKER_ID,
        )
        assert first_app.state.recovery_status[
            "current_recovery_interrupted_worker_ids"
        ] == [WORKER_ID]

    second_app = make_app(tmp_path, case.url)
    with TestClient(second_app):
        second_snapshot = second_app.state.recovery_snapshot
        assert second_snapshot.interrupted_worker_ids == ()
        assert second_snapshot.failed_interrupted_task_count == 0
        historical = second_app.state.attempt_registry.get_historical_for_task(
            task.task_id,
        )
        assert historical == attempt.with_updates(
            status=AttemptStatus.CANCELLED,
            finished_at=historical.finished_at,
        )
        assert second_app.state.recovery_admission.isolated_worker_ids == (
            WORKER_ID,
        )
        assert second_app.state.recovery_status[
            "suspected_interrupted_worker_ids"
        ] == [WORKER_ID]
        assert second_app.state.repository.get_task(
            task.task_id,
        ).error_code == "controller_restart_execution_state_unknown"


def test_controller_ownership_is_enforced_across_processes(tmp_path, monkeypatch):
    case = make_case(monkeypatch, tmp_path)
    repository, _ = make_repository(case.url, case.key)
    repository.close()
    app = make_app(tmp_path, case.url)
    project_root = Path(__file__).resolve().parents[1]
    script = (
        "from backend.database.db import Database\n"
        "from backend.database.ownership import ControllerOwnershipGuard, "
        "ControllerOwnershipError\n"
        "import sys\n"
        "db = Database.from_url(sys.argv[1])\n"
        "try:\n"
        "    guard = ControllerOwnershipGuard(db).acquire()\n"
        "    print('ACQUIRED')\n"
        "    guard.release()\n"
        "except ControllerOwnershipError:\n"
        "    print('LOCKED')\n"
        "finally:\n"
        "    db.close()\n"
    )
    environment = os.environ.copy()
    environment["PYTHONPATH"] = str(project_root)

    with TestClient(app):
        locked = subprocess.run(
            [sys.executable, "-c", script, case.url],
            cwd=project_root,
            env=environment,
            capture_output=True,
            text=True,
            timeout=30,
        )
        assert locked.returncode == 0
        assert "LOCKED" in locked.stdout

    available = subprocess.run(
        [sys.executable, "-c", script, case.url],
        cwd=project_root,
        env=environment,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert available.returncode == 0
    assert "ACQUIRED" in available.stdout


def test_shutdown_removes_all_execution_references(tmp_path, monkeypatch):
    case = make_case(monkeypatch, tmp_path)
    repository, _ = make_repository(case.url, case.key)
    repository.close()
    app = make_app(tmp_path, case.url)
    with TestClient(app):
        assert app.state.database.connected is True
        assert isinstance(app.state.attempt_registry, object)
        assert isinstance(app.state.execution_runner, ExecutionRunner)
        assert isinstance(app.state.resource_reservations, object)
    assert app.state.database.connected is False
    assert app.state._execution_lifespan_state == "idle"
    for name in (
        "task_service",
        "attempt_registry",
        "execution_dispatcher",
        "execution_runner",
        "resource_reservations",
        "recovery_snapshot",
        "recovery_admission",
        "refresh_recovery_status",
        "execution_admission",
        "execution_status",
        "recovery_status",
        "execution_paused",
        "execution_enabled",
        "execution_started",
    ):
        assert not hasattr(app.state, name)


def test_second_controller_ownership_is_rejected_then_released(tmp_path, monkeypatch):
    case = make_case(monkeypatch, tmp_path)
    repository, _ = make_repository(case.url, case.key)
    repository.close()
    first_app = make_app(tmp_path, case.url)
    second_app = make_app(tmp_path, case.url)

    with TestClient(first_app):
        with pytest.raises(ControllerOwnershipError):
            with TestClient(second_app):
                pytest.fail("second Controller must not start")

    with TestClient(second_app):
        assert second_app.state._execution_lifespan_state == "active"


def test_database_initialization_failure_cleans_up_without_publication(
    tmp_path, monkeypatch,
):
    case = make_case(monkeypatch, tmp_path)
    repository, _ = make_repository(case.url, case.key)
    repository.close()
    app = make_app(tmp_path, case.url)

    def fail_initialize():
        raise RuntimeError("injected database initialization failure")

    monkeypatch.setattr(app.state.repository, "initialize", fail_initialize)
    with pytest.raises(RuntimeError, match="database initialization failure"):
        with TestClient(app):
            pytest.fail("database initialization must fail")
    assert app.state.database.connected is False
    assert app.state._execution_lifespan_state == "idle"
    assert not hasattr(app.state, "task_service")
    monkeypatch.undo()
    with TestClient(app):
        assert app.state._execution_lifespan_state == "active"


def test_node_hydration_failure_keeps_committed_recovery_unpublished(
    tmp_path, monkeypatch,
):
    case = make_case(monkeypatch, tmp_path)
    repository, _ = make_repository(case.url, case.key)
    seed_node(repository)
    task, attempt = interrupted_running(repository, "post-commit-node-failure")
    repository.close()
    app = make_app(tmp_path, case.url)
    monkeypatch.setattr(
        NodeRegistry,
        "hydrate",
        lambda self: (_ for _ in ()).throw(
            RuntimeError("injected node hydration failure")
        ),
    )

    with pytest.raises(RuntimeError, match="node hydration failure"):
        with TestClient(app):
            pytest.fail("node hydration must fail")
    assert app.state.database.connected is False
    assert app.state._execution_lifespan_state == "idle"
    assert not hasattr(app.state, "task_service")

    check, _ = make_repository(case.url, case.key)
    try:
        assert check.get_controller_state() is not None
        assert check.get_task(task.task_id).status is TaskStatus.FAILED
        assert check.get_attempt(
            attempt.attempt_id
        ).status is AttemptStatus.CANCELLED
    finally:
        check.close()

    monkeypatch.undo()
    with TestClient(app):
        assert app.state.task_service.get_task(
            task.task_id,
        ).status is TaskStatus.FAILED


@pytest.mark.parametrize("target", [
    "recovery",
    "commit_uncertain",
    "node_hydrate",
    "task_hydrate",
    "queue_restore",
    "history_hydrate",
    "dispatcher_construct",
    "publication",
])
def test_startup_failures_cleanup_and_allow_retry(
    tmp_path, monkeypatch, target,
):
    case = make_case(monkeypatch, tmp_path)
    repository, _ = make_repository(case.url, case.key)
    seed_node(repository)
    seed_safe_queue(repository, "startup-failure")
    repository.close()
    app = make_app(tmp_path, case.url)

    patchers = []

    def raise_failure():
        raise RuntimeError("injected startup failure")

    if target == "recovery":
        original = SQLiteRepository.recover_controller_state

        def fail_recovery(self):
            raise RuntimeError("injected startup failure")

        monkeypatch.setattr(
            SQLiteRepository, "recover_controller_state", fail_recovery,
        )
        patchers.append(("recovery", original))
    elif target == "commit_uncertain":
        def fail_commit(self):
            raise ControllerRecoveryCommitUncertain()

        monkeypatch.setattr(
            SQLiteRepository, "recover_controller_state", fail_commit,
        )
    elif target == "node_hydrate":
        monkeypatch.setattr(
            NodeRegistry, "hydrate", lambda self: raise_failure(),
        )
    elif target == "task_hydrate":
        monkeypatch.setattr(
            TaskRegistry, "hydrate", lambda self, records: raise_failure(),
        )
    elif target == "queue_restore":
        monkeypatch.setattr(
            TaskQueue, "restore", lambda self, entries: raise_failure(),
        )
    elif target == "history_hydrate":
        monkeypatch.setattr(
            "backend.main.AttemptRegistry.hydrate_historical",
            lambda self, attempts, receipts: raise_failure(),
        )
    elif target == "dispatcher_construct":
        monkeypatch.setattr(
            "backend.main.ExecutionDispatcher", lambda **kwargs: raise_failure(),
        )
    elif target == "publication":
        monkeypatch.setattr(
            "backend.main._publish_runtime",
            lambda app, runtime: raise_failure(),
        )

    with pytest.raises((RuntimeError, ControllerRecoveryCommitUncertain)):
        with TestClient(app):
            pytest.fail("startup must fail")

    assert app.state.database.connected is False
    assert app.state._execution_lifespan_state == "idle"
    assert not hasattr(app.state, "task_service")
    assert not hasattr(app.state, "execution_runner")
    assert not hasattr(app.state, "attempt_registry")

    monkeypatch.undo()
    with TestClient(app):
        assert app.state._execution_lifespan_state == "active"
        assert app.state.task_service is not None


def test_runner_startup_failure_cleans_up_and_retry_succeeds(tmp_path, monkeypatch):
    case = make_case(monkeypatch, tmp_path)
    repository, _ = make_repository(case.url, case.key)
    repository.close()
    app = make_app(tmp_path, case.url)

    async def failing_run(self):
        raise RuntimeError("injected runner startup failure")

    monkeypatch.setattr(ExecutionRunner, "run", failing_run)
    with pytest.raises((RuntimeError, BaseExceptionGroup)) as raised:
        with TestClient(app):
            pytest.fail("runner startup must fail")
    assert "runner startup failure" in repr(raised.value)

    assert app.state.database.connected is False
    assert app.state._execution_lifespan_state == "idle"
    assert not hasattr(app.state, "task_service")
    assert not hasattr(app.state, "execution_runner")

    monkeypatch.undo()
    with TestClient(app):
        assert app.state._execution_lifespan_state == "active"
        assert app.state.execution_started is True


def test_startup_while_shutdown_is_active_is_rejected(tmp_path, monkeypatch):
    case = make_case(monkeypatch, tmp_path)
    repository, _ = make_repository(case.url, case.key)
    repository.close()
    app = make_app(tmp_path, case.url)
    shutdown_started = Event()
    release_shutdown = Event()
    import backend.main as main_module

    original_close = main_module._safe_close_repository

    def blocking_close(repository_to_close):
        shutdown_started.set()
        assert release_shutdown.wait(5.0)
        return original_close(repository_to_close)

    monkeypatch.setattr(
        main_module, "_safe_close_repository", blocking_close,
    )

    def run_first_lifespan():
        with TestClient(app):
            pass

    thread = Thread(target=run_first_lifespan)
    thread.start()
    try:
        assert shutdown_started.wait(5.0)
        with pytest.raises(RuntimeError, match="shutting down"):
            with TestClient(app):
                pytest.fail("startup during shutdown must fail")
    finally:
        release_shutdown.set()
        thread.join(timeout=5.0)
    assert not thread.is_alive()
    assert app.state._execution_lifespan_state == "idle"
