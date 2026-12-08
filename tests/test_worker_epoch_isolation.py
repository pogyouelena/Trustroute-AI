"""Focused coverage for Stage 4.6.5.4 Worker execution isolation."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from uuid import UUID, uuid4

import pytest
from fastapi.testclient import TestClient

from backend.audit.audit_logger import JSONLAuditLogger
from backend.main import create_app
from backend.models.identity import NodeIdentity, NodeType
from backend.models.runtime_state import ResourceSnapshot
from backend.models.task import TaskStatus
from backend.monitoring.heartbeat import create_heartbeat
from backend.security.execution_body import execution_body_digest
from backend.security.identity import (
    create_signature,
    generate_node_secret,
    registration_digest,
)
from backend.security.task_encryption import (
    TASK_ENCRYPTION_KEY_ENV,
    generate_task_encryption_key,
)
from backend.services.attempt_registry import AttemptNotFound
from backend.tasks.registry import TaskNotFound
from tests.test_worker_http_e2e import (
    ADMIN_ID,
    ADMIN_TOKEN,
    CHALLENGE_PATH,
    HEARTBEAT_PATH,
    POLL_PATH,
    PRIVATE_MARKER,
    REGISTRATION_CHALLENGE_PATH,
    REGISTRATION_PATH,
    RESULT_PATH,
    RUNTIME_CHALLENGE_PATH,
    START_PATH,
    WORKER_A,
    WORKER_B,
    E2EClock,
    E2EController,
    admin_credentials,
    assert_denied,
    audit_logger,
    controller,
    controller_app,
    idle_runner,
    parse_receipt,
    worker_secrets,
)


TASKS = "/api/v1/tasks"
NOW = datetime.now(timezone.utc).replace(microsecond=0)


def _configure_persistent(
    monkeypatch, tmp_path: Path, secrets: dict[str, str], name: str,
) -> str:
    url = f"sqlite:///{(tmp_path / name).as_posix()}"
    monkeypatch.setenv("DATABASE_URL", url)
    monkeypatch.setenv(
        TASK_ENCRYPTION_KEY_ENV, generate_task_encryption_key(),
    )
    monkeypatch.setenv("TRUSTROUTE_ADMIN_ID", ADMIN_ID)
    monkeypatch.setenv("TRUSTROUTE_ADMIN_TOKEN", ADMIN_TOKEN)
    return url


def _persistent_app(
    tmp_path: Path,
    url: str,
    secrets: dict[str, str],
    name: str,
):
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


def _old_registration_payload(
    client: TestClient,
    worker_id: str,
    secret: str,
) -> tuple[dict[str, object], str]:
    challenge = client.post(
        REGISTRATION_CHALLENGE_PATH, json={"node_id": worker_id},
    )
    assert challenge.status_code == 200
    nonce = challenge.json()["nonce"]
    identity = NodeIdentity(
        node_id=worker_id,
        name=f"Old lifecycle {worker_id}",
        node_type=NodeType.EDGE_WORKER,
        endpoint="http://127.0.0.1:9733",
        capabilities=["embedding"],
        created_at=NOW,
    )
    signature = create_signature(
        worker_id,
        nonce,
        secret,
        purpose="register",
        payload_digest=registration_digest(identity),
    )
    return {
        "identity": identity.model_dump(mode="json", exclude={"created_at"}),
        "nonce": nonce,
        "signature": signature,
    }, nonce


def _old_heartbeat_payload(
    client: TestClient,
    worker_id: str,
    secret: str,
    clock: E2EClock,
) -> dict[str, object]:
    challenge = client.post(
        RUNTIME_CHALLENGE_PATH, json={"node_id": worker_id},
    )
    assert challenge.status_code == 200
    nonce = challenge.json()["nonce"]
    metrics = ResourceSnapshot(
        gpu_metrics_available=False,
        cpu_usage=10,
        memory_usage=20,
        latency_ms=5,
        collected_at=clock.wall,
    )
    heartbeat = create_heartbeat(worker_id, nonce, secret, metrics)
    return heartbeat.model_dump(mode="json")


# ======================================
# A. Nonce lifecycle isolation
# ======================================


def test_authentication_cannot_issue_challenges_during_partial_startup(
    tmp_path, monkeypatch,
):
    secrets = {WORKER_A: generate_node_secret()}
    url = _configure_persistent(
        monkeypatch, tmp_path, secrets, "partial-auth.db",
    )
    app = _persistent_app(tmp_path, url, secrets, "partial-auth")
    original_recovery = type(app.state.repository).recover_controller_state

    def observed_recovery(repository):
        authenticator = app.state.identity_authenticator
        assert authenticator.active is False
        with pytest.raises(ValueError):
            authenticator.issue_challenge(WORKER_A, purpose="worker_poll")
        return original_recovery(repository)

    monkeypatch.setattr(
        type(app.state.repository),
        "recover_controller_state",
        observed_recovery,
    )
    with TestClient(app):
        assert app.state.identity_authenticator.active is True
        assert app.state.execution_paused is False


def test_old_registration_heartbeat_and_execution_challenges_die_with_lifecycle(
    controller_app, idle_runner,
):
    app, secrets, clock = controller_app
    with TestClient(app) as client:
        first = E2EController(app, client, secrets, clock)
        first.activate(WORKER_A)
        old_poll = first.poll_proof(WORKER_A)
        assert client.post(POLL_PATH, json=old_poll).status_code == 204
        old_heartbeat = _old_heartbeat_payload(
            client, WORKER_A, secrets[WORKER_A], clock,
        )
        old_registration, old_registration_nonce = _old_registration_payload(
            client, WORKER_B, secrets[WORKER_B],
        )
        old_authenticator = app.state.identity_authenticator
        assert old_authenticator.active is True

    assert old_authenticator.active is False
    old_body = {"node_id": WORKER_A, "nonce": old_poll["nonce"]}
    assert old_authenticator.verify_execution(
        WORKER_A,
        old_poll["nonce"],
        old_poll["signature"],
        purpose="worker_poll",
        body=old_body,
    ) is None
    with pytest.raises(ValueError):
        old_authenticator.issue_challenge(
            WORKER_A, purpose="worker_poll",
        )

    with TestClient(app) as client:
        second = E2EController(app, client, secrets, clock)
        current_authenticator = app.state.identity_authenticator
        assert current_authenticator is not old_authenticator
        assert current_authenticator.active is True
        assert old_authenticator.active is False

        assert_denied(
            client.post(POLL_PATH, json=old_poll), 401,
        )
        assert_denied(
            client.post(HEARTBEAT_PATH, json=old_heartbeat), 401,
        )
        old_registration_response = client.post(
            REGISTRATION_PATH, json=old_registration,
        )
        assert old_registration_response.status_code == 401
        assert old_registration_nonce not in old_registration_response.text

        assert second.heartbeat(WORKER_A).status_code == 200
        assert second.poll_empty(WORKER_A).status_code == 204
        fresh_registration = second.register_worker(WORKER_B)
        assert fresh_registration.status_code == 201

    assert app.state.identity_authenticator.active is False


def test_current_nonce_replay_and_challenge_expiration(controller):
    controller.activate(WORKER_A)
    proof = controller.poll_proof(WORKER_A)
    assert controller.client.post(POLL_PATH, json=proof).status_code == 204
    replay = controller.client.post(POLL_PATH, json=proof)
    assert_denied(replay, 401)

    expiring = controller.poll_proof(WORKER_A)
    controller.clock.nonce += 31
    expired = controller.client.post(POLL_PATH, json=expiring)
    assert_denied(expired, 401)
    controller.clock.nonce = 0.0
    assert controller.client.post(
        POLL_PATH, json=controller.poll_proof(WORKER_A),
    ).status_code == 204


def test_nonce_purpose_and_worker_bindings_cannot_be_substituted(controller):
    controller.activate(WORKER_A)
    controller.activate(WORKER_B)

    nonce = controller.challenge(WORKER_A, "worker_poll")
    start_fields = {
        "node_id": WORKER_A,
        "nonce": nonce,
        "task_id": "cross-purpose-task",
        "attempt_id": str(uuid4()),
        "controller_epoch": str(controller.attempt_registry.controller_epoch),
    }
    start_fields["signature"] = create_signature(
        WORKER_A,
        nonce,
        controller.secrets[WORKER_A],
        purpose="worker_start",
        payload_digest=execution_body_digest(start_fields),
    )
    cross_purpose = controller.client.post(START_PATH, json=start_fields)
    assert_denied(cross_purpose, 401)

    foreign_nonce = controller.challenge(WORKER_A, "worker_poll")
    foreign_fields = {"node_id": WORKER_B, "nonce": foreign_nonce}
    foreign_fields["signature"] = create_signature(
        WORKER_B,
        foreign_nonce,
        controller.secrets[WORKER_B],
        purpose="worker_poll",
        payload_digest=execution_body_digest(foreign_fields),
    )
    cross_worker = controller.client.post(POLL_PATH, json=foreign_fields)
    assert_denied(cross_worker, 401)


def test_failed_startup_leaves_no_usable_challenge_state(tmp_path, monkeypatch):
    secret = generate_node_secret()
    app = create_app(
        node_secrets={WORKER_A: secret},
        audit_logger=JSONLAuditLogger(
            tmp_path / "failed-startup.jsonl",
            fsync=False,
            env_file=tmp_path / ".env",
        ),
        execution_tick_interval=3600.0,
    )
    with TestClient(app):
        old_auth = app.state.identity_authenticator
        challenge = old_auth.issue_challenge(
            WORKER_A, purpose="worker_poll",
        )
        body = {"node_id": WORKER_A, "nonce": challenge.nonce}
        signature = create_signature(
            WORKER_A,
            challenge.nonce,
            secret,
            purpose="worker_poll",
            payload_digest=execution_body_digest(body),
        )
    assert old_auth.active is False

    def fail_publication(_app, _runtime):
        raise RuntimeError("injected service publication failure")

    monkeypatch.setattr("backend.main._publish_runtime", fail_publication)
    with pytest.raises(RuntimeError, match="service publication failure"):
        with TestClient(app):
            pytest.fail("startup must fail")

    failed_auth = app.state.identity_authenticator
    assert failed_auth.active is False
    assert failed_auth.verify_execution(
        WORKER_A,
        challenge.nonce,
        signature,
        purpose="worker_poll",
        body=body,
    ) is None
    with pytest.raises(ValueError):
        failed_auth.issue_challenge(WORKER_A, purpose="worker_poll")
    assert not hasattr(app.state, "task_service")
    assert app.state._execution_lifespan_state == "idle"

    monkeypatch.undo()
    with TestClient(app):
        recovered_auth = app.state.identity_authenticator
        assert recovered_auth.active is True
        assert recovered_auth is not failed_auth
        assert recovered_auth.verify_execution(
            WORKER_A,
            challenge.nonce,
            signature,
            purpose="worker_poll",
            body=body,
        ) is None
        fresh = recovered_auth.issue_challenge(
            WORKER_A, purpose="worker_poll",
        )
        fresh_body = {"node_id": WORKER_A, "nonce": fresh.nonce}
        fresh_signature = create_signature(
            WORKER_A,
            fresh.nonce,
            secret,
            purpose="worker_poll",
            payload_digest=execution_body_digest(fresh_body),
        )
        assert recovered_auth.verify_execution(
            WORKER_A,
            fresh.nonce,
            fresh_signature,
            purpose="worker_poll",
            body=fresh_body,
        ) == WORKER_A


# ======================================
# B. Persistent restart isolation
# ======================================


def test_persistent_restart_rejects_historical_start_and_result(
    tmp_path, monkeypatch, idle_runner,
):
    secrets = {WORKER_A: generate_node_secret()}
    url = _configure_persistent(
        monkeypatch, tmp_path, secrets, "isolation.db",
    )
    clock = E2EClock(datetime.now(timezone.utc))

    first_app = _persistent_app(tmp_path, url, secrets, "first")
    with TestClient(first_app) as client:
        first = E2EController(first_app, client, secrets, clock)
        assert first_app.state.execution_paused is False
        assert first_app.state.execution_started is True
        first.activate(WORKER_A)
        running_assignment, running_task = first.prepare_running(WORKER_A)
        completed_assignment, completed_task = first.prepare_running(WORKER_A)
        completed_receipt, _ = first.accept_result(
            completed_assignment, WORKER_A,
            output={"labels": ["historical"]},
        )
        queued_task = first.submit()

        old_epoch = first.attempt_registry.controller_epoch
        old_running_attempt_id = UUID(running_assignment["attempt_id"])
        old_completed_attempt_id = UUID(completed_assignment["attempt_id"])
        pending_start = first.proof(
            WORKER_A, "worker_start",
            first.assignment_fields(running_assignment),
        )
        pending_result = first.proof(
            WORKER_A, "worker_result",
            first.result_fields(
                running_assignment, output={"labels": ["old"]},
            ),
        )
        pending_poll = first.poll_proof(WORKER_A)

    assert first_app.state.identity_authenticator.active is False
    assert first_app.state.database.connected is False

    second_app = _persistent_app(tmp_path, url, secrets, "second")
    with TestClient(second_app) as client:
        second = E2EController(second_app, client, secrets, clock)
        assert second.attempt_registry.controller_epoch != old_epoch
        assert second_app.state.execution_paused is False
        assert second_app.state.execution_started is True
        assert second_app.state.execution_enabled is True
        assert second_app.state.recovery_admission.isolated_worker_ids == (
            WORKER_A,
        )
        assert second_app.state.recovery_admission.status_summary(
            [WORKER_A]
        )["awaiting_drain_confirmation"] == 1

        # Historical execution is separated from live execution indexes.
        with pytest.raises(AttemptNotFound):
            second.attempt_registry.get_attempt(old_running_attempt_id)
        assert second.attempt_registry.get_for_task(
            running_task.task_id,
        ) is None
        historical_running = second.attempt_registry.get_historical_attempt(
            old_running_attempt_id,
        )
        assert historical_running is not None
        assert historical_running.status.value == "cancelled"
        assert second.attempt_registry.get_receipt(
            old_completed_attempt_id,
        ) is None
        historical_receipt = second.attempt_registry.get_historical_receipt(
            old_completed_attempt_id,
        )
        assert historical_receipt == completed_receipt
        assert second.attempt_registry.active_attempt_count() == 0
        assert len(second_app.state.resource_reservations) == 0
        assert second_app.state.execution_dispatcher.get_offer_for_worker(
            WORKER_A,
        ) is None
        assert second_app.state.execution_dispatcher.get_offer(
            running_task.task_id,
        ) is None
        assert second_app.state.execution_dispatcher.expire_attempts() == []

        before_running = second.tasks.get_task(running_task.task_id)
        before_completed = second.tasks.get_task(completed_task.task_id)
        before_attempts = {
            attempt.attempt_id: attempt
            for attempt in second_app.state.repository.load_attempts()
        }
        before_receipts = {
            receipt.attempt_id: receipt
            for receipt in second_app.state.repository.list_receipts()
        }

        # Old proofs fail authentication after the lifecycle rotation.
        assert_denied(
            client.post(START_PATH, json=pending_start), 401,
        )
        assert_denied(
            client.post(RESULT_PATH, json=pending_result), 401,
        )
        assert_denied(client.post(POLL_PATH, json=pending_poll), 401)

        # Fresh proofs for historical Attempts still cannot authorize them.
        stale_start = second.start_request(running_assignment, WORKER_A)
        assert_denied(stale_start, 404)
        stale_result = second.result_request(
            running_assignment, WORKER_A,
            output={"labels": ["must-not-apply"]},
        )
        assert_denied(stale_result, 404)
        assert_denied(
            second.start_request(completed_assignment, WORKER_A), 404,
        )
        assert_denied(
            second.result_request(
                completed_assignment, WORKER_A,
                output={"labels": ["must-not-apply"]},
            ),
            404,
        )

        # Rejected historical operations changed no durable state.
        assert second.tasks.get_task(running_task.task_id) == before_running
        assert second.tasks.get_task(
            completed_task.task_id,
        ) == before_completed
        assert second_app.state.repository.get_receipt(
            old_completed_attempt_id,
        ) == completed_receipt
        assert {
            attempt.attempt_id: attempt
            for attempt in second_app.state.repository.load_attempts()
        } == before_attempts
        assert {
            receipt.attempt_id: receipt
            for receipt in second_app.state.repository.list_receipts()
        } == before_receipts
        assert len(second_app.state.resource_reservations) == 0

        # Historical administrator access is preserved.
        headers = second.admin_headers
        running_view = client.get(
            f"{TASKS}/{running_task.task_id}", headers=headers,
        )
        assert running_view.status_code == 200
        assert running_view.json()["status"] == TaskStatus.FAILED.value
        assert running_view.json()["error_code"] == (
            "controller_restart_execution_state_unknown"
        )
        completed_view = client.get(
            f"{TASKS}/{completed_task.task_id}", headers=headers,
        )
        assert completed_view.status_code == 200
        assert completed_view.json()["status"] == TaskStatus.COMPLETED.value

        running_attempt_view = client.get(
            f"{TASKS}/{running_task.task_id}/attempt", headers=headers,
        )
        assert running_attempt_view.status_code == 200
        assert running_attempt_view.json()["attempt"]["attempt_id"] == str(
            old_running_attempt_id
        )
        assert running_attempt_view.json()["attempt"]["status"] == "cancelled"

        completed_attempt_view = client.get(
            f"{TASKS}/{completed_task.task_id}/attempt", headers=headers,
        )
        assert completed_attempt_view.status_code == 200
        attempt_body = completed_attempt_view.json()
        assert attempt_body["attempt"]["attempt_id"] == str(
            old_completed_attempt_id
        )
        assert attempt_body["attempt"]["controller_epoch"] == str(old_epoch)
        assert attempt_body["attempt"]["result_digest"] == (
            completed_receipt.result_digest
        )
        assert attempt_body["receipt"]["accepted_at"] == (
            completed_receipt.accepted_at.isoformat().replace("+00:00", "Z")
        )

        completed_result_view = client.get(
            f"{TASKS}/{completed_task.task_id}/result", headers=headers,
        )
        assert completed_result_view.status_code == 200
        result_body = completed_result_view.json()
        assert result_body["result"]["output"] == {
            "labels": ["historical"],
        }
        assert result_body["receipt"]["result_digest"] == (
            completed_receipt.result_digest
        )
        assert client.get(
            f"{TASKS}/{completed_task.task_id}/attempt",
        ).status_code == 401

        # A fresh heartbeat and fresh nonce keep the isolated Worker in
        # recovery-drain waiting; the per-Worker admission gate is not removed.
        assert second_app.state.identity_authenticator.active is True
        assert second.heartbeat(WORKER_A).status_code == 200
        assert second_app.state.execution_paused is False
        assert second_app.state.recovery_admission.isolated_worker_ids == (
            WORKER_A,
        )
        assert second_app.state.recovery_admission.status_summary(
            [WORKER_A]
        )["awaiting_drain_confirmation"] == 1
        assert second_app.state.execution_dispatcher.schedule_next() is None
        health = client.get("/health").json()
        assert health["execution_paused"] is False
        assert health["recovery_admission"]["awaiting_drain_confirmation"] == 1

        # Restored QUEUED work stays queued and new work remains queued.
        assert second.tasks.get_task(
            queued_task.task_id,
        ).status == TaskStatus.QUEUED
        assert second.tasks.queue.contains(queued_task.task_id) is True
        queue_before = second.tasks.queue.snapshot()
        new_task = second.submit()
        assert second.tasks.get_task(new_task.task_id).status is TaskStatus.QUEUED
        assert second.tick() is True
        assert second.tasks.queue.contains(queued_task.task_id) is True
        assert second.tasks.queue.contains(new_task.task_id) is True
        assert len(second.tasks.queue.snapshot()) == len(queue_before) + 1

    assert second_app.state.identity_authenticator.active is False
    assert second_app.state.database.connected is False


# ======================================
# C. Current execution, epoch and ownership
# ======================================


def test_current_epoch_start_and_result_boundaries(controller):
    controller.activate(WORKER_A)
    controller.activate(WORKER_B)
    task = controller.submit()
    controller.schedule()
    assignment = controller.poll_offer(WORKER_A)
    before = controller.snapshot(task.task_id)

    wrong_epoch_start = controller.start_request(
        assignment, WORKER_A,
        changes={"controller_epoch": str(uuid4())},
    )
    assert wrong_epoch_start.status_code == 409
    wrong_worker_start = controller.start_request(assignment, WORKER_B)
    assert_denied(wrong_worker_start, 404)
    assert controller.snapshot(task.task_id) == before

    assert controller.start_request(assignment, WORKER_A).status_code == 200
    running = controller.snapshot(task.task_id)
    assert running.task.status is TaskStatus.RUNNING
    assert running.attempt.controller_epoch == (
        controller.attempt_registry.controller_epoch
    )

    wrong_epoch_result = controller.result_request(
        assignment, WORKER_A,
        output={"labels": ["wrong-epoch"]},
        changes={"controller_epoch": str(uuid4())},
    )
    assert wrong_epoch_result.status_code == 409
    wrong_worker_result = controller.result_request(
        assignment, WORKER_B,
        output={"labels": ["wrong-worker"]},
    )
    assert_denied(wrong_worker_result, 404)
    assert controller.snapshot(task.task_id) == running
    assert controller.attempt_registry.get_receipt(
        running.attempt.attempt_id,
    ) is None

    receipt, _ = controller.accept_result(
        assignment, WORKER_A, output={"labels": ["valid"]},
    )
    assert receipt.controller_epoch == controller.attempt_registry.controller_epoch
    assert receipt.worker_id == WORKER_A


def test_current_epoch_result_idempotency_and_conflict(controller):
    controller.activate(WORKER_A)
    assignment, task = controller.prepare_running(WORKER_A)

    first_response = controller.result_request(
        assignment, WORKER_A, output={"labels": ["same"]},
    )
    first_receipt = parse_receipt(first_response)
    accepted = controller.snapshot(task.task_id)

    duplicate_response = controller.result_request(
        assignment, WORKER_A, output={"labels": ["same"]},
    )
    duplicate_receipt = parse_receipt(duplicate_response)
    assert duplicate_receipt == first_receipt
    assert controller.snapshot(task.task_id) == accepted

    conflicting = controller.result_request(
        assignment, WORKER_A, output={"labels": ["different"]},
    )
    assert conflicting.status_code == 409
    assert controller.snapshot(task.task_id) == accepted
    assert controller.attempt_registry.get_receipt(
        first_receipt.attempt_id,
    ) == first_receipt


# ======================================
# D. Stale dependencies and lifecycle replacement
# ======================================


def test_stale_dependency_reference_cannot_mutate_the_new_lifecycle(
    controller_app, idle_runner,
):
    app, secrets, clock = controller_app
    with TestClient(app) as client:
        first = E2EController(app, client, secrets, clock)
        first.activate(WORKER_A)
        old_task = first.submit()
        old_dispatcher = first.dispatcher
        old_tasks = first.tasks
        old_authenticator = app.state.identity_authenticator

    with TestClient(app) as client:
        second = E2EController(app, client, secrets, clock)
        new_task = second.submit()
        queue_before = second.tasks.queue.snapshot()
        assert old_authenticator.active is False
        assert app.state.identity_authenticator is not old_authenticator
        with pytest.raises(ValueError):
            old_authenticator.issue_challenge(WORKER_A)

        old_dispatcher.schedule_next()
        assert second.tasks.get_task(new_task.task_id) == new_task
        assert second.tasks.queue.snapshot() == queue_before
        with pytest.raises(TaskNotFound):
            second.tasks.get_task(old_task.task_id)
        assert old_tasks.get_task(old_task.task_id).status is TaskStatus.QUEUED
