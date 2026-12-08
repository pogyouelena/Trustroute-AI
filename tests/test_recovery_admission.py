"""Focused coverage for Stage 4.6.5.5 Worker recovery admission."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from uuid import UUID, uuid4

import pytest
from fastapi.testclient import TestClient

from backend.audit.audit_logger import JSONLAuditLogger
from backend.database.repository import CONTROLLER_RESTART_EXECUTION_STATE_UNKNOWN
from backend.main import create_app
from backend.models.execution import (
    AttemptStatus,
    ExecutionAttempt,
    ExecutionResponse,
)
from backend.models.identity import NodeIdentity, NodeType
from backend.models.runtime_state import ResourceSnapshot
from backend.models.task import TaskRequest, TaskStatus, TaskType
from backend.models.task_record import TaskRecord
from backend.models.trust_state import DataClassification
from backend.monitoring.heartbeat import create_heartbeat
from backend.nodes.registry import NodeRegistry
from backend.security.task_encryption import TASK_ENCRYPTION_KEY_ENV
from backend.services.attempt_registry import AttemptNotFound
from backend.services.recovery_admission import (
    RecoveryAdmission,
    RecoveryAdmissionEpochMismatch,
    RecoveryAdmissionInactive,
    RecoveryAdmissionState,
)
from tests.test_recovery_lifespan import (
    AUTH,
    NOW,
    WORKER_ID,
    completed_history,
    make_case,
    make_repository,
    make_request,
    seed_safe_queue,
    seed_node,
)


HEARTBEAT_PATH = "/api/v1/runtime/heartbeat"
RUNTIME_CHALLENGE_PATH = "/api/v1/runtime/challenge"
CONFIRM_PATH = "/api/v1/recovery/workers/{worker_id}/confirm-drained"
RECOVERY_STATUS_PATH = "/api/v1/recovery/status"
TASKS = "/api/v1/tasks"
ATTEMPT_TTL = timedelta(minutes=5)


def _app(tmp_path, url, secrets, *, name="admission"):
    return create_app(
        node_secrets=secrets,
        audit_logger=JSONLAuditLogger(
            tmp_path / f"{name}.jsonl",
            fsync=False,
            env_file=tmp_path / ".env",
        ),
        execution_tick_interval=3600.0,
        database_url=url,
    )


def _seed_worker(
    repository,
    worker_id: str,
    *,
    capability: str = "classification",
    trusted: bool = True,
    capabilities: tuple[str, ...] | None = None,
):
    registry = NodeRegistry(repository=repository)
    node = registry.register(NodeIdentity(
        node_id=worker_id,
        name=f"Recovery admission {worker_id}",
        node_type=NodeType.EDGE_WORKER,
        endpoint="http://127.0.0.1:9741",
        capabilities=list(capabilities or (capability,)),
        created_at=NOW,
    ))
    if trusted:
        node = registry.approve_node(
            worker_id,
            expected_version=node.trust.version,
            approved_by="admission-admin",
            allowed_data_classes=[DataClassification.INTERNAL],
            expires_at=NOW + timedelta(hours=1),
        )
    return node


def _seed_cancelled_history(
    repository,
    task_id: str,
    *,
    started: bool,
    worker_id: str = WORKER_ID,
) -> tuple[TaskRecord, ExecutionAttempt]:
    task = TaskRecord(
        request=make_request(task_id),
        status=TaskStatus.CANCELLED,
        created_at=NOW,
        updated_at=NOW + timedelta(seconds=2),
        finished_at=NOW + timedelta(seconds=2),
        selected_node_id=worker_id,
        selected_trust_version=1,
        task_version=3,
    )
    repository.save_task(task)
    attempt = ExecutionAttempt(
        task_id=task_id,
        worker_id=worker_id,
        selected_trust_version=1,
        controller_epoch=uuid4(),
        created_at=NOW,
        expires_at=NOW + ATTEMPT_TTL,
    )
    if started:
        attempt = attempt.with_updates(
            status=AttemptStatus.RUNNING,
            started_at=NOW + timedelta(seconds=1),
        )
    attempt = attempt.with_updates(
        status=AttemptStatus.CANCELLED,
        finished_at=NOW + timedelta(seconds=2),
    )
    repository.save_attempt(attempt)
    return task, attempt


def _seed_interrupted(
    repository,
    task_id: str,
    *,
    worker_id: str = WORKER_ID,
    attempt_id: UUID | None = None,
) -> tuple[TaskRecord, ExecutionAttempt]:
    task = TaskRecord(
        request=make_request(task_id),
        status=TaskStatus.RUNNING,
        created_at=NOW,
        updated_at=NOW + timedelta(seconds=1),
        started_at=NOW + timedelta(seconds=1),
        selected_node_id=worker_id,
        selected_trust_version=1,
        task_version=2,
    )
    repository.save_task(task)
    attempt = ExecutionAttempt(
        attempt_id=attempt_id or uuid4(),
        task_id=task_id,
        worker_id=worker_id,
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


def _heartbeat(
    client: TestClient,
    worker_id: str,
    secret: str,
    *,
    cpu_usage: float = 10,
    memory_usage: float = 20,
    latency_ms: float = 5,
    gpu_metrics_available: bool = False,
    gpu_memory_total_mib: float | None = None,
    gpu_memory_used_mib: float | None = None,
    gpu_usage: float | None = None,
):
    challenge = client.post(
        RUNTIME_CHALLENGE_PATH, json={"node_id": worker_id},
    )
    assert challenge.status_code == 200, challenge.text
    nonce = challenge.json()["nonce"]
    metrics = ResourceSnapshot(
        gpu_metrics_available=gpu_metrics_available,
        gpu_memory_total_mib=gpu_memory_total_mib,
        gpu_memory_used_mib=gpu_memory_used_mib,
        gpu_usage=gpu_usage,
        cpu_usage=cpu_usage,
        memory_usage=memory_usage,
        latency_ms=latency_ms,
        collected_at=NOW,
    )
    heartbeat = create_heartbeat(worker_id, nonce, secret, metrics)
    return client.post(
        HEARTBEAT_PATH, json=heartbeat.model_dump(mode="json"),
    )


def _epoch(app) -> UUID:
    return app.state.execution_dispatcher._attempts.controller_epoch


def _confirm(client: TestClient, worker_id: str, epoch: UUID):
    return client.post(
        CONFIRM_PATH.format(worker_id=worker_id),
        json={"controller_epoch": str(epoch), "confirmed": True},
        headers=AUTH,
    )


def _admission(app, worker_id: str):
    return app.state.recovery_admission.decision(worker_id)


# ======================================
# A. Per-Worker recovery admission
# ======================================


def test_completed_history_requires_fresh_heartbeat_but_does_not_isolate(
    tmp_path, monkeypatch,
):
    case = make_case(monkeypatch, tmp_path)
    secret = "admission-secret-a"
    secrets = {WORKER_ID: secret}
    repository, _ = make_repository(case.url, case.key)
    seed_node(repository)
    completed_history(repository, "completed-admission")
    safe = seed_safe_queue(repository, "safe-admission")
    repository.close()

    app = _app(tmp_path, case.url, secrets)
    with TestClient(app) as client:
        assert app.state.execution_enabled is True
        assert app.state.execution_paused is False
        assert app.state.execution_started is True
        assert app.state.recovery_admission.active is True
        assert app.state.recovery_admission.isolated_worker_ids == ()
        assert _admission(app, WORKER_ID).state is (
            RecoveryAdmissionState.WAITING_FOR_HEARTBEAT
        )

        queue_before = app.state.task_service.queue.snapshot()
        task_before = app.state.task_service.get_task(safe.task_id)
        preview = app.state.task_service.preview_queued_head()
        assert preview.task_id == safe.task_id
        assert app.state.task_service.claim_queued_task(
            preview.task_id, preview.task_version + 1,
        ) is None
        assert app.state.task_service.queue.snapshot() == queue_before
        assert app.state.task_service.get_task(safe.task_id) == task_before
        assert app.state.execution_dispatcher.schedule_next() is None
        assert app.state.task_service.queue.snapshot() == queue_before
        assert app.state.task_service.get_task(safe.task_id) == task_before
        assert app.state.attempt_registry.active_attempt_count() == 0
        assert len(app.state.resource_reservations) == 0
        assert app.state.recovery_status["recovery_admission"][
            "awaiting_heartbeat"
        ] == 1
        assert app.state.recovery_status["queue_waiting_reason"] == (
            "recovery_waiting_for_worker_heartbeat"
        )

        assert _heartbeat(client, WORKER_ID, secret).status_code == 200
        assert _admission(app, WORKER_ID).state is RecoveryAdmissionState.ELIGIBLE
        assert app.state.recovery_status["recovery_admission"]["eligible"] == 1

        scheduled = app.state.execution_dispatcher.schedule_next()
        assert scheduled is not None
        assert scheduled.task_id == safe.task_id
        assert scheduled.status is TaskStatus.SCHEDULED
        assert app.state.task_service.queue.qsize() == 0
        attempt = app.state.attempt_registry.get_for_task(safe.task_id)
        assert attempt is not None
        assert attempt.worker_id == WORKER_ID
        assert attempt.controller_epoch == _epoch(app)
        assert len(app.state.resource_reservations) == 1
        assert app.state.execution_dispatcher.schedule_next() is None


def test_interrupted_worker_remains_isolated_after_heartbeat_and_gpu_metrics(
    tmp_path, monkeypatch,
):
    case = make_case(monkeypatch, tmp_path)
    secret = "admission-secret-b"
    repository, _ = make_repository(case.url, case.key)
    seed_node(repository)
    interrupted_task, interrupted_attempt = _seed_interrupted(
        repository, "interrupted-admission",
    )
    safe = seed_safe_queue(repository, "safe-interrupted")
    repository.close()

    app = _app(tmp_path, case.url, {WORKER_ID: secret})
    with TestClient(app) as client:
        assert app.state.recovery_admission.isolated_worker_ids == (WORKER_ID,)
        assert _admission(app, WORKER_ID).state is (
            RecoveryAdmissionState.WAITING_FOR_DRAIN_CONFIRMATION
        )
        queue_before = app.state.task_service.queue.snapshot()
        assert app.state.execution_dispatcher.schedule_next() is None

        response = _heartbeat(
            client, WORKER_ID, secret,
            gpu_metrics_available=True,
            gpu_memory_total_mib=24 * 1024,
            gpu_memory_used_mib=0,
            gpu_usage=0,
        )
        assert response.status_code == 200
        assert _admission(app, WORKER_ID).state is (
            RecoveryAdmissionState.WAITING_FOR_DRAIN_CONFIRMATION
        )
        assert app.state.task_service.queue.snapshot() == queue_before
        assert app.state.execution_dispatcher.schedule_next() is None
        assert app.state.attempt_registry.active_attempt_count() == 0
        assert len(app.state.resource_reservations) == 0
        assert app.state.task_service.get_task(safe.task_id).status is TaskStatus.QUEUED
        assert app.state.execution_dispatcher.get_offer_for_worker(
            WORKER_ID,
        ) is None
        assert app.state.execution_dispatcher.get_offer(
            "interrupted-admission",
        ) is None
        assert app.state.execution_dispatcher.expire_attempts() == []
        with pytest.raises(AttemptNotFound):
            app.state.execution_dispatcher.start(
                interrupted_task.task_id,
                interrupted_attempt.attempt_id,
                WORKER_ID,
            )


def test_registration_and_trust_approval_do_not_clear_drain_isolation(
    tmp_path, monkeypatch,
):
    case = make_case(monkeypatch, tmp_path)
    secret = "admission-secret-c"
    repository, _ = make_repository(case.url, case.key)
    node = _seed_worker(repository, WORKER_ID, trusted=False)
    _seed_interrupted(repository, "interrupted-trust")
    repository.close()

    app = _app(tmp_path, case.url, {WORKER_ID: secret})
    with TestClient(app) as client:
        assert _admission(app, WORKER_ID).state is (
            RecoveryAdmissionState.WAITING_FOR_DRAIN_CONFIRMATION
        )
        assert _heartbeat(client, WORKER_ID, secret).status_code == 200
        assert _admission(app, WORKER_ID).state is (
            RecoveryAdmissionState.WAITING_FOR_DRAIN_CONFIRMATION
        )

        registry = app.state.node_registry
        registry.approve_node(
            WORKER_ID,
            expected_version=node.trust.version,
            approved_by="admission-admin",
            allowed_data_classes=[DataClassification.INTERNAL],
            expires_at=NOW + timedelta(hours=1),
        )
        assert _heartbeat(client, WORKER_ID, secret).status_code == 200
        assert _admission(app, WORKER_ID).state is (
            RecoveryAdmissionState.WAITING_FOR_DRAIN_CONFIRMATION
        )

        reregistered = registry.register(NodeIdentity(
            node_id=WORKER_ID,
            name=f"Recovery admission {WORKER_ID}",
            node_type=NodeType.EDGE_WORKER,
            endpoint="http://127.0.0.1:9741",
            capabilities=["classification"],
            created_at=NOW + timedelta(minutes=2),
        ))
        assert reregistered.identity.node_id == WORKER_ID
        assert _admission(app, WORKER_ID).state is (
            RecoveryAdmissionState.WAITING_FOR_DRAIN_CONFIRMATION
        )


def test_legacy_interrupted_task_isolates_selected_worker_without_attempt(
    tmp_path, monkeypatch,
):
    case = make_case(monkeypatch, tmp_path)
    secret = "admission-secret-d"
    repository, _ = make_repository(case.url, case.key)
    seed_node(repository)
    task = TaskRecord(
        request=make_request("legacy-interrupted"),
        status=TaskStatus.FAILED,
        created_at=NOW,
        updated_at=NOW + timedelta(seconds=1),
        finished_at=NOW + timedelta(seconds=1),
        selected_node_id=WORKER_ID,
        selected_trust_version=1,
        error_code=CONTROLLER_RESTART_EXECUTION_STATE_UNKNOWN,
        task_version=2,
    )
    repository.save_task(task)
    seed_safe_queue(repository, "legacy-safe")
    repository.close()

    app = _app(tmp_path, case.url, {WORKER_ID: secret})
    with TestClient(app) as client:
        assert app.state.recovery_admission.isolated_worker_ids == (WORKER_ID,)
        assert _admission(app, WORKER_ID).state is (
            RecoveryAdmissionState.WAITING_FOR_DRAIN_CONFIRMATION
        )
        assert _heartbeat(client, WORKER_ID, secret).status_code == 200
        assert _admission(app, WORKER_ID).state is (
            RecoveryAdmissionState.WAITING_FOR_DRAIN_CONFIRMATION
        )
        assert app.state.execution_dispatcher.schedule_next() is None
        assert app.state.task_service.get_task("legacy-safe").status is TaskStatus.QUEUED


def test_started_attempt_without_receipt_isolates_worker(
    tmp_path, monkeypatch,
):
    case = make_case(monkeypatch, tmp_path)
    secret = "admission-secret-started"
    repository, _ = make_repository(case.url, case.key)
    seed_node(repository)
    _seed_cancelled_history(repository, "started-cancelled", started=True)
    repository.close()

    app = _app(tmp_path, case.url, {WORKER_ID: secret})
    with TestClient(app):
        assert app.state.recovery_admission.isolated_worker_ids == (WORKER_ID,)
        assert _admission(app, WORKER_ID).state is (
            RecoveryAdmissionState.WAITING_FOR_DRAIN_CONFIRMATION
        )


def test_cancelled_attempt_that_never_started_does_not_isolate_worker(
    tmp_path, monkeypatch,
):
    case = make_case(monkeypatch, tmp_path)
    secret = "admission-secret-unstarted"
    repository, _ = make_repository(case.url, case.key)
    seed_node(repository)
    _seed_cancelled_history(repository, "unstarted-cancelled", started=False)
    repository.close()

    app = _app(tmp_path, case.url, {WORKER_ID: secret})
    with TestClient(app):
        assert app.state.recovery_admission.isolated_worker_ids == ()
        assert _admission(app, WORKER_ID).state is (
            RecoveryAdmissionState.WAITING_FOR_HEARTBEAT
        )


def test_second_restart_preserves_isolation_and_discards_old_confirmation(
    tmp_path, monkeypatch,
):
    case = make_case(monkeypatch, tmp_path)
    secret = "admission-secret-e"
    repository, _ = make_repository(case.url, case.key)
    seed_node(repository)
    _seed_interrupted(repository, "repeated-isolation")
    seed_safe_queue(repository, "repeated-safe")
    repository.close()

    first_app = _app(tmp_path, case.url, {WORKER_ID: secret}, name="repeat-first")
    with TestClient(first_app) as client:
        old_epoch = _epoch(first_app)
        first_admission = first_app.state.recovery_admission
        assert _heartbeat(client, WORKER_ID, secret).status_code == 200
        confirmation = _confirm(client, WORKER_ID, old_epoch)
        assert confirmation.status_code == 200
        assert confirmation.json()["admission_state"] == (
            "waiting_for_heartbeat"
        )
    assert first_admission.active is False
    with pytest.raises(RecoveryAdmissionInactive):
        first_admission.confirm_drained(
            WORKER_ID,
            controller_epoch=old_epoch,
            has_active_execution=lambda: False,
        )

    second_app = _app(tmp_path, case.url, {WORKER_ID: secret}, name="repeat-second")
    with TestClient(second_app) as client:
        assert _epoch(second_app) != old_epoch
        assert second_app.state.recovery_admission.isolated_worker_ids == (
            WORKER_ID,
        )
        assert _admission(second_app, WORKER_ID).state is (
            RecoveryAdmissionState.WAITING_FOR_DRAIN_CONFIRMATION
        )
        assert second_app.state.execution_dispatcher.schedule_next() is None

        stale = _confirm(client, WORKER_ID, old_epoch)
        assert stale.status_code == 409

        current = _confirm(client, WORKER_ID, _epoch(second_app))
        assert current.status_code == 200
        assert current.json()["drain_confirmed"] is True
        assert current.json()["admission_state"] == "waiting_for_heartbeat"
        assert _heartbeat(client, WORKER_ID, secret).status_code == 200
        assert _admission(second_app, WORKER_ID).state is (
            RecoveryAdmissionState.ELIGIBLE
        )
        scheduled = second_app.state.execution_dispatcher.schedule_next()
        assert scheduled is not None
        assert scheduled.task_id == "repeated-safe"


# ======================================
# B. Administrator confirmation
# ======================================


def test_administrator_confirmation_validation_and_idempotency(
    tmp_path, monkeypatch,
):
    case = make_case(monkeypatch, tmp_path)
    secret = "admission-secret-f"
    unrelated_secret = "admission-secret-f-unrelated"
    repository, _ = make_repository(case.url, case.key)
    seed_node(repository)
    _seed_worker(repository, "admission-unrelated")
    _seed_interrupted(repository, "confirm-isolation")
    seed_safe_queue(repository, "confirm-safe")
    repository.close()

    app = _app(
        tmp_path, case.url,
        {WORKER_ID: secret, "admission-unrelated": unrelated_secret},
    )
    with TestClient(app) as client:
        epoch = _epoch(app)
        valid_payload = {
            "controller_epoch": str(epoch),
            "confirmed": True,
        }

        invalid = client.post(
            CONFIRM_PATH.format(worker_id=WORKER_ID),
            json={"controller_epoch": str(epoch)},
            headers=AUTH,
        )
        assert invalid.status_code == 422
        assert client.get(RECOVERY_STATUS_PATH).status_code == 401
        status_response = client.get(RECOVERY_STATUS_PATH, headers=AUTH)
        assert status_response.status_code == 200
        status_body = status_response.json()
        assert status_body["active"] is True
        assert status_body["controller_epoch"] == str(epoch)
        assert {
            worker["worker_id"] for worker in status_body["workers"]
        } == {WORKER_ID, "admission-unrelated"}
        assert status_body["recovery_admission"][
            "awaiting_drain_confirmation"
        ] == 1
        unauthorized = client.post(
            CONFIRM_PATH.format(worker_id=WORKER_ID), json=valid_payload,
        )
        assert unauthorized.status_code == 401
        worker_credential = client.post(
            CONFIRM_PATH.format(worker_id=WORKER_ID),
            json=valid_payload,
            headers={"Authorization": f"Bearer {secret}"},
        )
        assert worker_credential.status_code == 401
        unknown = client.post(
            CONFIRM_PATH.format(worker_id="unknown-worker"),
            json=valid_payload, headers=AUTH,
        )
        assert unknown.status_code == 404
        wrong_epoch = client.post(
            CONFIRM_PATH.format(worker_id=WORKER_ID),
            json={"controller_epoch": str(uuid4()), "confirmed": True},
            headers=AUTH,
        )
        assert wrong_epoch.status_code == 409
        not_isolated = client.post(
            CONFIRM_PATH.format(worker_id="admission-unrelated"),
            json=valid_payload, headers=AUTH,
        )
        assert not_isolated.status_code == 409

        with monkeypatch.context() as patch:
            patch.setattr(
                app.state.attempt_registry,
                "has_active_attempt_for_worker",
                lambda worker_id: True,
            )
            conflict = _confirm(client, WORKER_ID, epoch)
            assert conflict.status_code == 409

        assert _heartbeat(client, WORKER_ID, secret).status_code == 200
        assert _admission(app, WORKER_ID).state is (
            RecoveryAdmissionState.WAITING_FOR_DRAIN_CONFIRMATION
        )

        first = _confirm(client, WORKER_ID, epoch)
        assert first.status_code == 200
        first_body = first.json()
        assert first_body["drain_confirmed"] is True
        assert first_body["heartbeat_required"] is True
        assert first_body["admission_state"] == "waiting_for_heartbeat"
        assert _admission(app, WORKER_ID).state is (
            RecoveryAdmissionState.WAITING_FOR_HEARTBEAT
        )

        repeated = _confirm(client, WORKER_ID, epoch)
        assert repeated.status_code == 200
        assert repeated.json()["confirmed_at"] == first_body["confirmed_at"]
        assert repeated.json()["admission_state"] == "waiting_for_heartbeat"

        assert _heartbeat(client, WORKER_ID, secret).status_code == 200
        assert _admission(app, WORKER_ID).state is RecoveryAdmissionState.ELIGIBLE

        satisfied = _confirm(client, WORKER_ID, epoch)
        assert satisfied.status_code == 200
        assert satisfied.json()["confirmed_at"] == first_body["confirmed_at"]
        assert satisfied.json()["admission_state"] == "eligible"
        assert satisfied.json()["heartbeat_required"] is False

        scheduled = app.state.execution_dispatcher.schedule_next()
        assert scheduled is not None
        assert scheduled.task_id == "confirm-safe"


def test_confirmed_worker_still_subject_to_trust_revocation(
    tmp_path, monkeypatch,
):
    case = make_case(monkeypatch, tmp_path)
    secret = "admission-secret-g"
    repository, _ = make_repository(case.url, case.key)
    node = seed_node(repository)
    _seed_interrupted(repository, "revoked-isolation")
    seed_safe_queue(repository, "revoked-safe")
    repository.close()

    app = _app(tmp_path, case.url, {WORKER_ID: secret})
    with TestClient(app) as client:
        epoch = _epoch(app)
        assert _heartbeat(client, WORKER_ID, secret).status_code == 200
        assert _confirm(client, WORKER_ID, epoch).status_code == 200
        assert _heartbeat(client, WORKER_ID, secret).status_code == 200
        assert _admission(app, WORKER_ID).state is RecoveryAdmissionState.ELIGIBLE

        app.state.node_registry.revoke_node(
            WORKER_ID,
            expected_version=node.trust.version,
            revoked_by="admission-admin",
            reason="Recovery admission does not override Trust",
        )
        queue_before = app.state.task_service.queue.snapshot()
        assert app.state.execution_dispatcher.schedule_next() is None
        assert app.state.task_service.queue.snapshot() == queue_before
        assert app.state.attempt_registry.active_attempt_count() == 0
        assert len(app.state.resource_reservations) == 0


# ======================================
# C. Queue recovery admission
# ======================================


def test_queue_waits_for_recovery_eligible_trusted_compatible_worker(
    tmp_path, monkeypatch,
):
    case = make_case(monkeypatch, tmp_path)
    secrets = {
        WORKER_ID: "admission-secret-h",
        "admission-untrusted": "admission-secret-u",
        "admission-capability": "admission-secret-cap",
    }
    repository, _ = make_repository(case.url, case.key)
    seed_node(repository)
    _seed_worker(repository, "admission-untrusted", trusted=False)
    _seed_worker(
        repository, "admission-capability", capability="embedding",
        capabilities=("embedding",),
    )
    completed_history(repository, "queue-admission-history")
    seed_safe_queue(repository, "queue-admission-safe")
    repository.close()

    app = _app(tmp_path, case.url, secrets)
    with TestClient(app) as client:
        queue_before = app.state.task_service.queue.snapshot()
        task_before = app.state.task_service.get_task("queue-admission-safe")
        new_while_waiting = app.state.task_service.submit_task(
            make_request("new-while-waiting")
        )
        assert new_while_waiting.status is TaskStatus.QUEUED
        assert app.state.task_service.queue.contains(new_while_waiting.task_id)
        queue_with_new = app.state.task_service.queue.snapshot()
        assert app.state.execution_dispatcher.schedule_next() is None
        assert app.state.task_service.queue.snapshot() == queue_with_new
        assert app.state.task_service.get_task("queue-admission-safe") == task_before
        assert app.state.attempt_registry.active_attempt_count() == 0
        assert len(app.state.resource_reservations) == 0

        assert _heartbeat(
            client, "admission-untrusted", secrets["admission-untrusted"],
        ).status_code == 200
        assert app.state.execution_dispatcher.schedule_next() is None
        assert app.state.task_service.queue.snapshot() == queue_with_new

        assert _heartbeat(
            client, "admission-capability", secrets["admission-capability"],
        ).status_code == 200
        assert app.state.execution_dispatcher.schedule_next() is None
        assert app.state.task_service.queue.snapshot() == queue_with_new
        assert app.state.attempt_registry.active_attempt_count() == 0

        assert _heartbeat(
            client, WORKER_ID, secrets[WORKER_ID],
        ).status_code == 200
        scheduled = app.state.execution_dispatcher.schedule_next()
        assert scheduled is not None
        assert scheduled.task_id == "queue-admission-safe"
        assert app.state.attempt_registry.get_for_task(
            "queue-admission-safe",
        ).worker_id == WORKER_ID
        assert len(app.state.resource_reservations) == 1
        assert app.state.task_service.queue.snapshot()[0].task_id == (
            "new-while-waiting"
        )
        assert app.state.task_service.get_task(
            new_while_waiting.task_id
        ).status is TaskStatus.QUEUED


def test_priority_fifo_and_blocked_head_cancellation(tmp_path, monkeypatch):
    case = make_case(monkeypatch, tmp_path)
    secret = "admission-secret-i"
    repository, _ = make_repository(case.url, case.key)
    seed_node(repository)
    completed_history(repository, "fifo-history")
    blocked_request = TaskRequest(
        task_id="blocked-head",
        task_type=TaskType.CLASSIFICATION,
        data_class=DataClassification.INTERNAL,
        required_capabilities=["embedding"],
        priority=10,
        payload={"text": "blocked head"},
        created_at=NOW,
    )
    repository.save_task_with_queue_entry(
        TaskRecord(
            request=blocked_request,
            created_at=NOW,
            updated_at=NOW,
        ),
        sequence=0,
        enqueued_at=NOW,
    )
    seed_safe_queue(
        repository, "low-priority", priority=3, sequence=1,
    )
    seed_safe_queue(
        repository, "high-priority", priority=8, sequence=2,
    )
    repository.close()

    app = _app(tmp_path, case.url, {WORKER_ID: secret})
    with TestClient(app) as client:
        # The highest-priority Task requires an unavailable capability and
        # therefore blocks the queue head without being consumed.
        queue_before = app.state.task_service.queue.snapshot()
        assert [entry.task_id for entry in queue_before] == [
            "blocked-head", "high-priority", "low-priority",
        ]
        version_before = app.state.task_service.get_task(
            "blocked-head",
        ).task_version
        assert _heartbeat(client, WORKER_ID, secret).status_code == 200
        assert app.state.execution_dispatcher.schedule_next() is None
        assert app.state.task_service.queue.snapshot() == queue_before
        assert app.state.task_service.get_task(
            "blocked-head",
        ).task_version == version_before
        assert app.state.attempt_registry.active_attempt_count() == 0
        assert len(app.state.resource_reservations) == 0

        cancelled = app.state.execution_dispatcher.cancel(
            "blocked-head", version_before,
        )
        assert cancelled.status is TaskStatus.CANCELLED
        assert app.state.task_service.queue.snapshot() == queue_before[1:]

        scheduled = app.state.execution_dispatcher.schedule_next()
        assert scheduled is not None
        assert scheduled.task_id == "high-priority"
        assert app.state.task_service.queue.snapshot()[0].task_id == "low-priority"

        final = app.state.execution_dispatcher.schedule_next()
        assert final is not None
        assert final.task_id == "low-priority"
        assert app.state.task_service.queue.qsize() == 0
        assert app.state.attempt_registry.active_attempt_count() == 2


def test_multiple_concurrent_scheduling_calls_claim_distinct_tasks(
    tmp_path, monkeypatch,
):
    case = make_case(monkeypatch, tmp_path)
    secret = "admission-secret-j"
    repository, _ = make_repository(case.url, case.key)
    seed_node(repository)
    completed_history(repository, "concurrent-history")
    seed_safe_queue(repository, "concurrent-a", priority=8, sequence=0)
    seed_safe_queue(repository, "concurrent-b", priority=3, sequence=1)
    repository.close()

    app = _app(tmp_path, case.url, {WORKER_ID: secret})
    with TestClient(app) as client:
        assert _heartbeat(client, WORKER_ID, secret).status_code == 200
        with ThreadPoolExecutor(max_workers=2) as pool:
            results = [
                pool.submit(app.state.execution_dispatcher.schedule_next)
                for _ in range(2)
            ]
            scheduled = [future.result(timeout=5) for future in results]
        task_ids = {
            task.task_id for task in scheduled if task is not None
        }
        assert task_ids == {"concurrent-a", "concurrent-b"}
        assert app.state.task_service.queue.qsize() == 0
        assert app.state.attempt_registry.active_attempt_count() == 2


# ======================================
# D. GPU admission and integrity protection
# ======================================


def test_isolated_gpu_worker_capacity_is_excluded_and_safe_worker_reserved(
    tmp_path, monkeypatch,
):
    case = make_case(monkeypatch, tmp_path)
    isolated_worker = "admission-gpu-isolated"
    safe_worker = "admission-gpu-safe"
    secrets = {
        isolated_worker: "admission-secret-gpu-iso",
        safe_worker: "admission-secret-gpu-safe",
    }
    repository, _ = make_repository(case.url, case.key)
    _seed_worker(
        repository, isolated_worker,
        capability="embedding",
        capabilities=("embedding", "gpu_compute"),
    )
    _seed_worker(
        repository, safe_worker,
        capability="embedding",
        capabilities=("embedding", "gpu_compute"),
    )
    _seed_interrupted(
        repository, "gpu-isolated-task", worker_id=isolated_worker,
    )
    gpu_request = TaskRequest(
        task_id="gpu-admission-task",
        task_type=TaskType.EMBEDDING,
        data_class=DataClassification.INTERNAL,
        required_capabilities=["embedding", "gpu_compute"],
        requires_gpu=True,
        min_gpu_memory_gb=2.0,
        payload={"text": "gpu admission"},
        created_at=NOW,
    )
    repository.save_task_with_queue_entry(
        TaskRecord(request=gpu_request, created_at=NOW, updated_at=NOW),
        sequence=0,
        enqueued_at=NOW,
    )
    repository.close()

    app = _app(tmp_path, case.url, secrets)
    with TestClient(app) as client:
        assert app.state.recovery_admission.isolated_worker_ids == (
            isolated_worker,
        )
        isolated_heartbeat = _heartbeat(
            client, isolated_worker, secrets[isolated_worker],
            gpu_metrics_available=True,
            gpu_memory_total_mib=48 * 1024,
            gpu_memory_used_mib=0,
            gpu_usage=0,
        )
        assert isolated_heartbeat.status_code == 200
        assert app.state.execution_dispatcher.schedule_next() is None
        assert app.state.attempt_registry.active_attempt_count() == 0
        assert len(app.state.resource_reservations) == 0
        assert app.state.execution_dispatcher.get_offer_for_worker(
            isolated_worker,
        ) is None

        safe_heartbeat = _heartbeat(
            client, safe_worker, secrets[safe_worker],
            gpu_metrics_available=True,
            gpu_memory_total_mib=16 * 1024,
            gpu_memory_used_mib=0,
            gpu_usage=0,
        )
        assert safe_heartbeat.status_code == 200
        scheduled = app.state.execution_dispatcher.schedule_next()
        assert scheduled is not None
        assert scheduled.task_id == "gpu-admission-task"
        assert scheduled.selected_node_id == safe_worker
        attempt = app.state.attempt_registry.get_for_task(
            "gpu-admission-task",
        )
        assert attempt.worker_id == safe_worker
        reservations = app.state.resource_reservations.snapshot()
        assert len(reservations) == 1
        assert reservations[0].worker_id == safe_worker
        assert reservations[0].gpu_memory_gb == pytest.approx(2.0)
        assert app.state.execution_dispatcher.get_offer_for_worker(
            isolated_worker,
        ) is None


def test_heartbeat_and_confirmation_cannot_reopen_integrity_blocked_dispatcher(
    tmp_path, monkeypatch,
):
    case = make_case(monkeypatch, tmp_path)
    secret = "admission-secret-k"
    repository, _ = make_repository(case.url, case.key)
    seed_node(repository)
    _seed_interrupted(repository, "integrity-isolation")
    seed_safe_queue(repository, "integrity-safe")
    repository.close()

    app = _app(tmp_path, case.url, {WORKER_ID: secret})
    with TestClient(app) as client:
        epoch = _epoch(app)
        app.state.attempt_registry._mark_publication_failed()
        assert _heartbeat(client, WORKER_ID, secret).status_code == 200
        assert _confirm(client, WORKER_ID, epoch).status_code == 200
        assert _heartbeat(client, WORKER_ID, secret).status_code == 200
        health = client.get("/health").json()
        assert health["execution_state"] == "integrity_blocked"
        with pytest.raises(Exception):
            app.state.execution_dispatcher.schedule_next()
        with pytest.raises(Exception):
            app.state.execution_dispatcher.get_offer_for_worker(WORKER_ID)
        assert app.state.task_service.get_task(
            "integrity-safe",
        ).status is TaskStatus.QUEUED


# ======================================
# E. Fresh/non-persistent compatibility
# ======================================


def test_fresh_empty_database_keeps_normal_execution_without_admission(
    tmp_path, monkeypatch,
):
    case = make_case(monkeypatch, tmp_path)
    secret = "admission-secret-l"
    repository, _ = make_repository(case.url, case.key)
    seed_node(repository)
    repository.close()

    app = _app(tmp_path, case.url, {WORKER_ID: secret})
    with TestClient(app) as client:
        assert app.state.recovery_admission is None
        assert app.state.execution_enabled is True
        assert app.state.execution_paused is False
        assert _heartbeat(client, WORKER_ID, secret).status_code == 200
        task = app.state.task_service.submit_task(
            make_request("fresh-admission-task")
        )
        scheduled = app.state.execution_dispatcher.schedule_next()
        assert scheduled is not None
        assert scheduled.task_id == task.task_id
        assert app.state.attempt_registry.active_attempt_count() == 1


def test_current_execution_offer_start_result_after_admission(
    tmp_path, monkeypatch,
):
    case = make_case(monkeypatch, tmp_path)
    secret = "admission-secret-current"
    repository, _ = make_repository(case.url, case.key)
    seed_node(repository)
    completed_history(repository, "current-history")
    safe = seed_safe_queue(repository, "current-safe")
    repository.close()

    app = _app(tmp_path, case.url, {WORKER_ID: secret})
    with TestClient(app) as client:
        assert _heartbeat(client, WORKER_ID, secret).status_code == 200
        scheduled = app.state.execution_dispatcher.schedule_next()
        assert scheduled is not None
        offer = app.state.execution_dispatcher.get_offer_for_worker(WORKER_ID)
        assert offer is not None
        assert offer.task_id == safe.task_id
        assert offer.controller_epoch == _epoch(app)

        grant = app.state.execution_dispatcher.start(
            offer.task_id, offer.attempt_id, WORKER_ID,
        )
        assert grant.offer.attempt_id == offer.attempt_id
        receipt = app.state.execution_dispatcher.submit_result(
            WORKER_ID,
            ExecutionResponse(
                attempt_id=offer.attempt_id,
                task_id=offer.task_id,
                controller_epoch=offer.controller_epoch,
                success=True,
                output={"answer": "current-epoch"},
            ),
        )
        assert receipt.attempt_id == offer.attempt_id
        assert receipt.controller_epoch == _epoch(app)
        assert app.state.task_service.get_task(
            safe.task_id,
        ).status is TaskStatus.COMPLETED
        assert len(app.state.resource_reservations) == 0


def test_confirmed_worker_with_expired_trust_remains_ineligible(
    tmp_path, monkeypatch,
):
    case = make_case(monkeypatch, tmp_path)
    secret = "admission-secret-m"
    repository, _ = make_repository(case.url, case.key)
    seed_node(repository)
    _seed_interrupted(repository, "expired-trust-isolation")
    seed_safe_queue(repository, "expired-trust-safe")
    repository.close()

    app = _app(tmp_path, case.url, {WORKER_ID: secret})
    with TestClient(app) as client:
        epoch = _epoch(app)
        assert _heartbeat(client, WORKER_ID, secret).status_code == 200
        assert _confirm(client, WORKER_ID, epoch).status_code == 200
        assert _heartbeat(client, WORKER_ID, secret).status_code == 200
        assert _admission(app, WORKER_ID).state is RecoveryAdmissionState.ELIGIBLE

        app.state.execution_dispatcher._clock = (
            lambda: NOW + timedelta(hours=2)
        )
        queue_before = app.state.task_service.queue.snapshot()
        assert app.state.execution_dispatcher.schedule_next() is None
        assert app.state.task_service.queue.snapshot() == queue_before
        assert app.state.attempt_registry.active_attempt_count() == 0
        assert len(app.state.resource_reservations) == 0


def test_heartbeat_reserved_before_confirmation_cannot_satisfy_after(
    tmp_path, monkeypatch,
):
    case = make_case(monkeypatch, tmp_path)
    secret = "admission-secret-boundary"
    repository, _ = make_repository(case.url, case.key)
    seed_node(repository)
    _seed_interrupted(repository, "boundary-isolation")
    repository.close()

    app = _app(tmp_path, case.url, {WORKER_ID: secret})
    with TestClient(app) as client:
        # Reserve the Controller-observed heartbeat boundary before drain
        # confirmation. The completion is deliberately delayed until after
        # confirmation, and must not satisfy the post-confirmation heartbeat.
        generation = app.state.recovery_admission.begin_heartbeat(WORKER_ID)
        assert app.state.recovery_admission.is_worker_eligible(WORKER_ID) is False

        confirmation = _confirm(client, WORKER_ID, _epoch(app))
        assert confirmation.status_code == 200
        assert confirmation.json()["admission_state"] == (
            "waiting_for_heartbeat"
        )

        completed = app.state.recovery_admission.complete_heartbeat(
            WORKER_ID, generation,
        )
        assert completed.state is RecoveryAdmissionState.WAITING_FOR_HEARTBEAT
        assert _admission(app, WORKER_ID).state is (
            RecoveryAdmissionState.WAITING_FOR_HEARTBEAT
        )

        assert _heartbeat(client, WORKER_ID, secret).status_code == 200
        assert _admission(app, WORKER_ID).state is RecoveryAdmissionState.ELIGIBLE


def test_admission_component_ordering_repeat_and_shutdown_invalidation():
    epoch = uuid4()
    admission = RecoveryAdmission(
        controller_epoch=epoch,
        isolated_worker_ids=[WORKER_ID],
        recovered_worker_ids=[WORKER_ID],
        clock=lambda: NOW,
    )
    assert admission.decision(WORKER_ID).state is (
        RecoveryAdmissionState.WAITING_FOR_DRAIN_CONFIRMATION
    )

    admission.record_heartbeat(WORKER_ID)
    assert admission.decision(WORKER_ID).state is (
        RecoveryAdmissionState.WAITING_FOR_DRAIN_CONFIRMATION
    )

    first = admission.confirm_drained(
        WORKER_ID,
        controller_epoch=epoch,
        has_active_execution=lambda: False,
    )
    assert first.state is RecoveryAdmissionState.WAITING_FOR_HEARTBEAT
    confirmed_at = first.confirmed_at

    with pytest.raises(RecoveryAdmissionEpochMismatch):
        admission.confirm_drained(
            WORKER_ID,
            controller_epoch=uuid4(),
            has_active_execution=lambda: False,
        )

    repeated = admission.confirm_drained(
        WORKER_ID,
        controller_epoch=epoch,
        has_active_execution=lambda: False,
    )
    assert repeated.confirmed_at == confirmed_at
    assert repeated.state is RecoveryAdmissionState.WAITING_FOR_HEARTBEAT

    admission.record_heartbeat(WORKER_ID)
    assert admission.decision(WORKER_ID).state is (
        RecoveryAdmissionState.ELIGIBLE
    )
    satisfied = admission.confirm_drained(
        WORKER_ID,
        controller_epoch=epoch,
        has_active_execution=lambda: False,
    )
    assert satisfied.confirmed_at == confirmed_at
    assert satisfied.state is RecoveryAdmissionState.ELIGIBLE

    admission.invalidate()
    assert admission.active is False
    with pytest.raises(RecoveryAdmissionInactive):
        admission.record_heartbeat(WORKER_ID)
    with pytest.raises(RecoveryAdmissionInactive):
        admission.confirm_drained(
            WORKER_ID,
            controller_epoch=epoch,
            has_active_execution=lambda: False,
        )
