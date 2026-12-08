"""Stage 4.6.6 SQLite audit persistence, coverage and failure-semantics tests."""

from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timedelta, timezone
from pathlib import Path
from uuid import UUID, uuid4

import pytest
from fastapi.testclient import TestClient

from backend.audit.audit_logger import (
    AuditWriteError,
    JSONLAuditLogger,
    SQLiteAuditLogger,
)
from backend.audit.audit_models import (
    AuditAction,
    AuditActorType,
    AuditErrorCode,
    AuditEvent,
    AuditOutcome,
    AuditReason,
)
from backend.audit.audit_service import write_audit_event
from backend.database.db import SCHEMA_VERSION
from backend.database.repository import (
    RepositoryAuditEventConflict,
    RepositoryDataError,
    RepositoryError,
    SQLiteRepository,
)
from backend.main import create_app
from backend.models.identity import NodeIdentity, NodeType
from backend.models.task import TaskRequest, TaskStatus, TaskType
from backend.models.trust_state import DataClassification, TrustStatus
from backend.nodes.registry import NodeRegistry
from backend.security.task_encryption import (
    TASK_ENCRYPTION_KEY_ENV,
    TaskCipher,
    generate_task_encryption_key,
)
from backend.tasks.registry import TaskRegistry
from backend.tasks.service import TaskService
from backend.tasks.task_queue import TaskQueue
from tests.test_recovery_lifespan import (
    WORKER_ID as RECOVERY_WORKER_ID,
    interrupted_running,
    make_repository as make_recovery_repository,
    seed_node as seed_recovery_node,
)


NOW = datetime(2026, 12, 8, 12, tzinfo=timezone.utc)
INTERNAL = DataClassification.INTERNAL
ADMIN_ID = "audit-admin"
ADMIN_TOKEN = "audit-admin-token-0123456789abcdef"
AUTH = {"Authorization": f"Bearer {ADMIN_TOKEN}"}
NODE_ID = "audit-worker-01"
WORKER_SECRET = "6b" * 32


def database_url(tmp_path: Path) -> str:
    return f"sqlite:///{(tmp_path / 'audit-persistence.db').as_posix()}"


@pytest.fixture
def repository(tmp_path) -> SQLiteRepository:
    repo = SQLiteRepository.from_url(database_url(tmp_path))
    repo.initialize()
    try:
        yield repo
    finally:
        repo.close()


def approve_event(
    *,
    event_id: UUID | None = None,
    timestamp: datetime = NOW,
    actor_id: str = "verified-admin",
    node_id: str = NODE_ID,
    request_id: UUID | None = None,
) -> AuditEvent:
    return AuditEvent(
        event_id=event_id or uuid4(),
        timestamp=timestamp,
        actor_id=actor_id,
        actor_type=AuditActorType.ADMIN,
        action=AuditAction.TRUST_APPROVE,
        node_id=node_id,
        previous_status=TrustStatus.PENDING,
        new_status=TrustStatus.TRUSTED,
        previous_version=0,
        new_version=1,
        reason=AuditReason.VERIFICATION_PASSED,
        outcome=AuditOutcome.SUCCESS,
        request_id=request_id,
    )


def admin_success(
    *,
    event_id: UUID | None = None,
    timestamp: datetime = NOW,
    actor_id: str = "verified-admin",
    request_id: UUID | None = None,
) -> AuditEvent:
    return AuditEvent(
        event_id=event_id or uuid4(),
        timestamp=timestamp,
        actor_id=actor_id,
        actor_type=AuditActorType.ADMIN,
        action=AuditAction.ADMIN_SUCCESS,
        outcome=AuditOutcome.SUCCESS,
        request_id=request_id,
    )


def row_count(repository: SQLiteRepository) -> int:
    return repository.fetchone("SELECT COUNT(*) FROM audit_events")[0]


def configure_controller_environment(monkeypatch) -> str:
    for name in (
        "TRUSTROUTE_NODE_SECRETS", "WORKER_NODE_SECRET",
        "LLM_API_KEY", "OPENAI_API_KEY",
    ):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("TRUSTROUTE_ADMIN_ID", ADMIN_ID)
    monkeypatch.setenv("TRUSTROUTE_ADMIN_TOKEN", ADMIN_TOKEN)
    key = generate_task_encryption_key()
    monkeypatch.setenv(TASK_ENCRYPTION_KEY_ENV, key)
    return key


def seed_pending_node(url: str, node_id: str = NODE_ID):
    repository = SQLiteRepository.from_url(url)
    repository.initialize()
    try:
        return NodeRegistry(repository=repository).register(NodeIdentity(
            node_id=node_id,
            name=f"Audit Worker {node_id}",
            node_type=NodeType.EDGE_WORKER,
            endpoint="http://127.0.0.1:9731",
            capabilities=["classification"],
            created_at=NOW,
        ))
    finally:
        repository.close()


def read_audit_events(
    app,
    *,
    action: AuditAction | None = None,
    node_id: str | None = None,
    actor_id: str | None = None,
    outcome: AuditOutcome | None = None,
) -> list[AuditEvent]:
    return app.state.repository.list_audit_events(
        action=action,
        node_id=node_id,
        actor_id=actor_id,
        outcome=outcome,
        limit=1000,
    )


def audit_event_dumps(events: list[AuditEvent]) -> list[str]:
    return [event.model_dump_json() for event in events]


TRUST_BASE = "/api/trust/nodes"


def trust_url(node_id: str, action: str | None = None) -> str:
    base = f"{TRUST_BASE}/{node_id}"
    return base if action is None else f"{base}/{action}"


def approval_payload(expected_version: int = 0) -> dict:
    return {
        "allowed_data_classes": ["internal"],
        "expires_at": (
            datetime.now(timezone.utc) + timedelta(days=1)
        ).isoformat(),
        "reason": "verification_passed",
        "expected_version": expected_version,
    }


def make_trust_audit_app(tmp_path, monkeypatch, node_id: str = NODE_ID):
    configure_controller_environment(monkeypatch)
    url = database_url(tmp_path)
    seed_pending_node(url, node_id)
    app = create_app(
        node_secrets={},
        execution_tick_interval=3600.0,
        database_url=url,
    )
    return app, node_id


# ======================================
# A. Typed audit repository
# ======================================


def test_repository_audit_round_trip_preserves_every_field(repository):
    request_id = uuid4()
    event = approve_event(request_id=request_id)

    saved = repository.save_audit_event(event)
    loaded = repository.get_audit_event(event.event_id)

    assert saved == event
    assert loaded == event
    assert loaded.event_id == event.event_id
    assert loaded.timestamp == event.timestamp
    assert loaded.actor_id == event.actor_id
    assert loaded.actor_type is AuditActorType.ADMIN
    assert loaded.action is AuditAction.TRUST_APPROVE
    assert loaded.node_id == event.node_id
    assert loaded.previous_status is TrustStatus.PENDING
    assert loaded.new_status is TrustStatus.TRUSTED
    assert loaded.previous_version == 0
    assert loaded.new_version == 1
    assert loaded.reason is AuditReason.VERIFICATION_PASSED
    assert loaded.outcome is AuditOutcome.SUCCESS
    assert loaded.request_id == request_id


def test_audit_history_survives_database_reopen(tmp_path):
    url = database_url(tmp_path)
    first = SQLiteRepository.from_url(url)
    first.initialize()
    event = approve_event()
    first.save_audit_event(event)
    first.close()

    second = SQLiteRepository.from_url(url)
    second.initialize()
    try:
        assert second.get_audit_event(event.event_id) == event
        assert second.list_audit_events() == [event]
    finally:
        second.close()


def test_identical_duplicate_event_is_idempotent_without_overwrite(repository):
    event = approve_event()
    repository.save_audit_event(event)
    original = repository.get_audit_event(event.event_id)

    assert repository.save_audit_event(event) == original
    assert row_count(repository) == 1


def test_conflicting_duplicate_event_is_rejected_and_original_preserved(repository):
    event = approve_event()
    repository.save_audit_event(event)
    conflicting = event.model_copy(update={
        "reason": AuditReason.ADMINISTRATIVE_DECISION,
    })

    with pytest.raises(RepositoryAuditEventConflict) as raised:
        repository.save_audit_event(conflicting)

    assert row_count(repository) == 1
    assert repository.get_audit_event(event.event_id) == event
    assert event.event_id.hex not in str(raised.value)


def test_invalid_audit_events_are_rejected_before_persistence(repository):
    with pytest.raises(RepositoryDataError):
        repository.save_audit_event({"event_id": "not-an-event"})
    with pytest.raises(RepositoryDataError):
        repository.save_audit_event(None)
    assert row_count(repository) == 0


def test_bounded_listing_is_deterministic(repository):
    early = NOW
    middle = NOW + timedelta(seconds=1)
    late = NOW + timedelta(seconds=2)
    events = [
        approve_event(timestamp=late),
        approve_event(timestamp=early),
        approve_event(timestamp=middle),
    ]
    for event in events:
        repository.save_audit_event(event)

    first_page = repository.list_audit_events(limit=2)
    second_page = repository.list_audit_events(limit=2, offset=2)

    assert [event.timestamp for event in first_page] == [early, middle]
    assert [event.timestamp for event in second_page] == [late]
    with pytest.raises(RepositoryDataError):
        repository.list_audit_events(limit=0)
    with pytest.raises(RepositoryDataError):
        repository.list_audit_events(limit=1001)
    with pytest.raises(RepositoryDataError):
        repository.list_audit_events(offset=-1)


def test_equal_timestamps_order_by_event_id(repository):
    ids = [
        UUID("00000000-0000-4000-8000-000000000002"),
        UUID("00000000-0000-4000-8000-000000000001"),
    ]
    for event_id in ids:
        repository.save_audit_event(approve_event(event_id=event_id))
    assert [event.event_id for event in repository.list_audit_events()] == sorted(ids)


def test_audit_listing_filters_and_inclusive_time_range(repository):
    admin = approve_event(timestamp=NOW, actor_id="admin-a")
    other_actor = approve_event(
        timestamp=NOW + timedelta(seconds=1),
        actor_id="admin-b",
    )
    failure = AuditEvent(
        timestamp=NOW + timedelta(seconds=2),
        actor_id="admin-a",
        actor_type=AuditActorType.ADMIN,
        action=AuditAction.TRUST_TRANSITION_FAILURE,
        attempted_action=AuditAction.TRUST_APPROVE,
        node_id=NODE_ID,
        previous_status=TrustStatus.TRUSTED,
        previous_version=1,
        new_status=TrustStatus.TRUSTED,
        new_version=1,
        outcome=AuditOutcome.FAILURE,
        error_code=AuditErrorCode.INVALID_TRUST_TRANSITION,
    )
    for event in (admin, other_actor, failure):
        repository.save_audit_event(event)

    assert repository.list_audit_events(actor_id="admin-a") == [admin, failure]
    assert repository.list_audit_events(node_id=NODE_ID) == [
        admin, other_actor, failure,
    ]
    assert repository.list_audit_events(action=AuditAction.TRUST_APPROVE) == [
        admin, other_actor,
    ]
    assert repository.list_audit_events(outcome=AuditOutcome.FAILURE) == [failure]
    assert repository.list_audit_events(
        after=NOW + timedelta(seconds=1),
        before=NOW + timedelta(seconds=2),
    ) == [other_actor, failure]
    with pytest.raises(RepositoryDataError):
        repository.list_audit_events(
            after=NOW + timedelta(seconds=2),
            before=NOW,
        )
    with pytest.raises(RepositoryDataError):
        repository.list_audit_events(action="not.an.action")


def test_audit_listing_filters_actor_type_and_event_id(repository):
    system_event = AuditEvent(
        timestamp=NOW,
        actor_id="controller",
        actor_type=AuditActorType.SYSTEM,
        action=AuditAction.RECOVERY_COMPLETE,
        reason=AuditReason.SYSTEM_POLICY,
        outcome=AuditOutcome.SUCCESS,
    )
    admin_event = admin_success(timestamp=NOW + timedelta(seconds=1))
    repository.save_audit_event(system_event)
    repository.save_audit_event(admin_event)

    assert repository.list_audit_events(
        actor_type=AuditActorType.SYSTEM,
    ) == [system_event]
    assert repository.list_audit_events(actor_type="admin") == [admin_event]
    assert repository.list_audit_events(
        event_id=system_event.event_id,
    ) == [system_event]
    assert repository.list_audit_events(
        event_id=str(admin_event.event_id),
    ) == [admin_event]
    with pytest.raises(RepositoryDataError):
        repository.list_audit_events(actor_type="invalid-actor-type")
    with pytest.raises(RepositoryDataError):
        repository.list_audit_events(event_id="not-a-uuid")


def test_sqlite_write_failure_rolls_back_and_hides_internal_details(
    repository, monkeypatch,
):
    original = repository._insert_audit_event_row

    def fail_after_provisional_insert(event):
        original(event)
        raise sqlite3.OperationalError("private database path /secret.db")

    monkeypatch.setattr(
        repository, "_insert_audit_event_row", fail_after_provisional_insert,
    )

    with pytest.raises(RepositoryError) as raised:
        repository.save_audit_event(approve_event())

    message = str(raised.value)
    assert "secret.db" not in message
    assert "INSERT" not in message.upper()
    monkeypatch.undo()
    assert row_count(repository) == 0
    repository.save_audit_event(approve_event())


def test_default_audit_listing_is_bounded(repository):
    for index in range(105):
        repository.save_audit_event(admin_success(
            timestamp=NOW + timedelta(seconds=index),
        ))
    assert len(repository.list_audit_events()) == 100
    assert len(repository.list_audit_events(limit=1000)) == 105


def test_corrupt_persisted_audit_row_is_rejected_safely(repository):
    event = approve_event()
    repository.save_audit_event(event)
    repository.execute(
        "UPDATE audit_events SET actor_type = ? WHERE event_id = ?",
        ("not-an-actor-type", str(event.event_id)),
    )
    with pytest.raises(RepositoryDataError) as raised:
        repository.get_audit_event(event.event_id)
    message = str(raised.value)
    assert "not-an-actor-type" not in message
    assert "SELECT" not in message.upper()


def test_audit_repository_uses_schema_v1_without_migration(repository):
    assert repository.schema_version == SCHEMA_VERSION == 1
    columns = {
        row[1] for row in repository.fetchall(
            "PRAGMA table_info(audit_events)"
        )
    }
    assert columns == {
        "event_id", "timestamp", "actor_id", "actor_type", "action",
        "attempted_action", "node_id", "previous_status", "new_status",
        "previous_version", "new_version", "reason", "outcome",
        "error_code", "request_id",
    }


# ======================================
# B. AuditLogger SQLite integration
# ======================================


def test_sqlite_audit_logger_persists_and_controls_lifecycle(
    repository, tmp_path,
):
    logger = SQLiteAuditLogger(
        repository, env_file=tmp_path / ".env",
    )
    event = approve_event()
    logger.write(event)
    assert repository.get_audit_event(event.event_id) == event
    assert logger.active is True

    logger.invalidate()
    assert logger.active is False
    with pytest.raises(AuditWriteError):
        logger.write(admin_success())
    logger.activate()
    logger.write(admin_success())
    assert row_count(repository) == 2


def test_sqlite_audit_logger_idempotency_conflict_and_sensitive_block(
    repository, tmp_path,
):
    secret = "synthetic-audit-credential-0123456789"
    logger = SQLiteAuditLogger(
        repository,
        env_file=tmp_path / ".env",
        sensitive_values=(secret,),
    )
    event = approve_event()
    logger.write(event)
    logger.write(event)
    assert row_count(repository) == 1

    conflicting = event.model_copy(update={
        "reason": AuditReason.ADMINISTRATIVE_DECISION,
    })
    with pytest.raises(AuditWriteError) as raised:
        logger.write(conflicting)
    assert secret not in str(raised.value)

    with pytest.raises(AuditWriteError):
        logger.write(approve_event(actor_id=f"admin-{secret}"))
    assert row_count(repository) == 1
    assert secret.encode("utf-8") not in Path(
        repository.database.path
    ).read_bytes()


def test_default_persistent_controller_uses_sqlite_audit(
    tmp_path, monkeypatch,
):
    monkeypatch.setenv("TRUSTROUTE_ADMIN_ID", ADMIN_ID)
    monkeypatch.setenv("TRUSTROUTE_ADMIN_TOKEN", ADMIN_TOKEN)
    monkeypatch.setenv(TASK_ENCRYPTION_KEY_ENV, generate_task_encryption_key())
    app = create_app(
        node_secrets={},
        execution_tick_interval=3600.0,
        database_url=database_url(tmp_path),
    )
    assert isinstance(app.state.audit_logger, SQLiteAuditLogger)

    with TestClient(app):
        events = app.state.repository.list_audit_events()
        assert [event.action for event in events] == [
            AuditAction.RECOVERY_COMPLETE,
        ]
        assert events[0].actor_type is AuditActorType.SYSTEM
        assert events[0].outcome is AuditOutcome.SUCCESS
        assert app.state.audit_logger.active is True
    assert app.state.audit_logger.active is False
    assert app.state.repository.database.connected is False


def test_default_nonpersistent_controller_preserves_jsonl_backend(
    tmp_path, monkeypatch,
):
    monkeypatch.setenv("TRUSTROUTE_ADMIN_ID", ADMIN_ID)
    monkeypatch.setenv("TRUSTROUTE_ADMIN_TOKEN", ADMIN_TOKEN)
    app = create_app(node_secrets={}, execution_tick_interval=3600.0)
    assert isinstance(app.state.audit_logger, JSONLAuditLogger)
    with TestClient(app):
        assert app.state.audit_logger is not None


def test_explicit_jsonl_override_remains_authoritative_in_persistent_mode(
    tmp_path, monkeypatch,
):
    monkeypatch.setenv("TRUSTROUTE_ADMIN_ID", ADMIN_ID)
    monkeypatch.setenv("TRUSTROUTE_ADMIN_TOKEN", ADMIN_TOKEN)
    monkeypatch.setenv(TASK_ENCRYPTION_KEY_ENV, generate_task_encryption_key())
    audit_path = tmp_path / "explicit-audit.jsonl"
    explicit = JSONLAuditLogger(
        audit_path, fsync=False, env_file=tmp_path / ".env",
    )
    app = create_app(
        node_secrets={},
        audit_logger=explicit,
        execution_tick_interval=3600.0,
        database_url=database_url(tmp_path),
    )
    assert app.state.audit_logger is explicit
    with TestClient(app):
        assert app.state.repository.list_audit_events() == []
    records = [
        json.loads(line)
        for line in audit_path.read_text(encoding="utf-8").splitlines()
    ]
    assert [record["action"] for record in records] == [
        AuditAction.RECOVERY_COMPLETE.value,
    ]


def test_write_audit_event_helper_never_leaks_exception_text(
    repository, tmp_path, caplog,
):
    secret = "synthetic-bearer-token-do-not-log"
    logger = SQLiteAuditLogger(
        repository, env_file=tmp_path / ".env",
    )

    def fail(_event):
        raise AuditWriteError(f"private path {secret}")

    logger.write = fail
    assert write_audit_event(
        logger,
        actor_type=AuditActorType.ADMIN,
        actor_id="verified-admin",
        action=AuditAction.ADMIN_SUCCESS,
        outcome=AuditOutcome.SUCCESS,
    ) is False
    assert secret not in caplog.text


# ======================================
# C. Actual Trust and administrator audit coverage
# ======================================


def test_trust_and_admin_events_are_persisted_to_sqlite(
    tmp_path, monkeypatch,
):
    configure_controller_environment(monkeypatch)
    url = database_url(tmp_path)
    approve_id = "audit-worker-approve"
    reject_id = "audit-worker-reject"
    revoke_id = "audit-worker-revoke"
    for node_id in (approve_id, reject_id, revoke_id):
        seed_pending_node(url, node_id)
    app = create_app(
        node_secrets={},
        execution_tick_interval=3600.0,
        database_url=url,
    )

    with TestClient(app) as client:
        approved = client.post(
            trust_url(approve_id, "approve"),
            json=approval_payload(),
            headers=AUTH,
        )
        assert approved.status_code == 200, approved.text
        assert approved.json()["trust_status"] == TrustStatus.TRUSTED.value
        assert approved.json()["version"] == 1

        rejected = client.post(
            trust_url(reject_id, "reject"),
            json={"expected_version": 0, "reason": "Denied"},
            headers=AUTH,
        )
        assert rejected.status_code == 200, rejected.text
        reviewed = client.post(
            trust_url(reject_id, "review"),
            json={"expected_version": 1, "reason": "Re-review"},
            headers=AUTH,
        )
        assert reviewed.status_code == 200, reviewed.text
        assert reviewed.json()["trust_status"] == TrustStatus.PENDING.value

        revoke_approved = client.post(
            trust_url(revoke_id, "approve"),
            json=approval_payload(),
            headers=AUTH,
        )
        assert revoke_approved.status_code == 200, revoke_approved.text
        revoked = client.post(
            trust_url(revoke_id, "revoke"),
            json={"expected_version": 1, "reason": "Withdrawn"},
            headers=AUTH,
        )
        assert revoked.status_code == 200, revoked.text
        assert revoked.json()["trust_status"] == TrustStatus.REVOKED.value

        version_conflict = client.post(
            trust_url(approve_id, "approve"),
            json=approval_payload(expected_version=0),
            headers=AUTH,
        )
        assert version_conflict.status_code == 409
        illegal = client.post(
            trust_url(approve_id, "reject"),
            json={"expected_version": 1, "reason": "Illegal"},
            headers=AUTH,
        )
        assert illegal.status_code == 409
        unauthorized = client.get(trust_url(approve_id))
        assert unauthorized.status_code == 401

        events = read_audit_events(app)
        actions = [event.action for event in events]
        assert actions.count(AuditAction.RECOVERY_COMPLETE) == 1
        assert actions.count(AuditAction.ADMIN_SUCCESS) == 7
        assert actions.count(AuditAction.ADMIN_FAILURE) == 1
        assert actions.count(AuditAction.TRUST_APPROVE) == 2
        assert actions.count(AuditAction.TRUST_REJECT) == 1
        assert actions.count(AuditAction.TRUST_REQUEST_REVIEW) == 1
        assert actions.count(AuditAction.TRUST_REVOKE) == 1
        assert actions.count(AuditAction.TRUST_VERSION_CONFLICT) == 1
        assert actions.count(AuditAction.TRUST_TRANSITION_FAILURE) == 1

        approve_events = [
            event for event in events
            if event.action is AuditAction.TRUST_APPROVE
            and event.node_id == approve_id
        ]
        [approve_event] = approve_events
        assert approve_event.actor_id == ADMIN_ID
        assert approve_event.actor_type is AuditActorType.ADMIN
        assert approve_event.previous_status is TrustStatus.PENDING
        assert approve_event.new_status is TrustStatus.TRUSTED
        assert approve_event.previous_version == 0
        assert approve_event.new_version == 1
        assert approve_event.reason is AuditReason.VERIFICATION_PASSED
        assert approve_event.outcome is AuditOutcome.SUCCESS
        assert approve_event.request_id is not None

        auth_success_ids = {
            event.request_id for event in events
            if event.action is AuditAction.ADMIN_SUCCESS
        }
        for event in events:
            if event.action in {
                AuditAction.TRUST_APPROVE,
                AuditAction.TRUST_REJECT,
                AuditAction.TRUST_REQUEST_REVIEW,
                AuditAction.TRUST_REVOKE,
                AuditAction.TRUST_VERSION_CONFLICT,
                AuditAction.TRUST_TRANSITION_FAILURE,
            }:
                assert event.request_id in auth_success_ids
                assert event.actor_id == ADMIN_ID
        failure = next(
            event for event in events
            if event.action is AuditAction.ADMIN_FAILURE
        )
        assert failure.actor_type is AuditActorType.ANONYMOUS
        assert failure.actor_id is None
        assert failure.error_code is AuditErrorCode.INVALID_ADMIN_CREDENTIALS

        conflict_event = next(
            event for event in events
            if event.action is AuditAction.TRUST_VERSION_CONFLICT
        )
        assert conflict_event.outcome is AuditOutcome.FAILURE
        assert conflict_event.attempted_action is AuditAction.TRUST_APPROVE
        assert conflict_event.error_code is AuditErrorCode.VERSION_CONFLICT
        transition_event = next(
            event for event in events
            if event.action is AuditAction.TRUST_TRANSITION_FAILURE
        )
        assert transition_event.outcome is AuditOutcome.FAILURE
        assert transition_event.error_code is (
            AuditErrorCode.INVALID_TRUST_TRANSITION
        )

        assert app.state.node_registry.get(approve_id).trust.version == 1
        assert app.state.node_registry.get(reject_id).trust.version == 2
        assert app.state.node_registry.get(revoke_id).trust.version == 2
        assert len({event.event_id for event in events}) == len(events)


# ======================================
# D. Audit failure semantics
# ======================================


def test_audit_preflight_failure_is_fail_closed(tmp_path, monkeypatch):
    app, node_id = make_trust_audit_app(tmp_path, monkeypatch)
    with TestClient(app) as client:
        original = app.state.audit_logger.write

        def fail_preflight(event):
            if event.action is AuditAction.ADMIN_SUCCESS:
                raise AuditWriteError("private disk path /secret")
            original(event)

        monkeypatch.setattr(app.state.audit_logger, "write", fail_preflight)
        response = client.post(
            trust_url(node_id, "approve"),
            json=approval_payload(),
            headers=AUTH,
        )
        assert response.status_code == 500
        assert response.json()["detail"]["code"] == "audit_unavailable"
        assert "private disk path" not in response.text
        assert app.state.node_registry.get(node_id).trust.version == 0
        assert app.state.node_registry.get(node_id).trust.status is (
            TrustStatus.PENDING
        )
        [event] = read_audit_events(app)
        assert event.action is AuditAction.RECOVERY_COMPLETE


def test_audit_post_commit_failure_preserves_committed_trust(tmp_path, monkeypatch):
    app, node_id = make_trust_audit_app(tmp_path, monkeypatch)
    with TestClient(app) as client:
        original = app.state.audit_logger.write

        def fail_operation(event):
            if event.action is AuditAction.TRUST_APPROVE:
                raise AuditWriteError("private disk path /secret")
            original(event)

        monkeypatch.setattr(app.state.audit_logger, "write", fail_operation)
        response = client.post(
            trust_url(node_id, "approve"),
            json=approval_payload(),
            headers=AUTH,
        )
        assert response.status_code == 500
        detail = response.json()["detail"]
        assert detail["code"] == "audit_write_failed_after_commit"
        assert detail["state_committed"] is True
        assert detail["version"] == 1
        assert "private disk path" not in response.text
        node = app.state.node_registry.get(node_id)
        assert node.trust.status is TrustStatus.TRUSTED
        assert node.trust.version == 1
        events = read_audit_events(app)
        assert [event.action for event in events] == [
            AuditAction.RECOVERY_COMPLETE,
            AuditAction.ADMIN_SUCCESS,
        ]
        assert events[-1].request_id is not None


def test_failure_audit_error_preserves_primary_business_error(tmp_path, monkeypatch):
    app, method_node = make_trust_audit_app(tmp_path, monkeypatch)
    with TestClient(app) as client:
        original = app.state.audit_logger.write

        def fail_failure_event(event):
            if event.outcome is AuditOutcome.FAILURE:
                raise AuditWriteError("private disk path /secret")
            original(event)

        monkeypatch.setattr(
            app.state.audit_logger, "write", fail_failure_event,
        )
        response = client.get(
            trust_url("missing-audit-node"), headers=AUTH,
        )
        assert response.status_code == 404
        assert response.json()["detail"]["code"] == "node_not_found"
        assert "private disk path" not in response.text
        events = read_audit_events(app)
        assert [event.action for event in events] == [
            AuditAction.RECOVERY_COMPLETE,
            AuditAction.ADMIN_SUCCESS,
        ]


def test_business_failure_rolls_back_and_records_safe_failure(tmp_path, monkeypatch):
    app, node_id = make_trust_audit_app(tmp_path, monkeypatch)
    with TestClient(app) as client:
        response = client.post(
            trust_url(node_id, "approve"),
            json={
                "allowed_data_classes": ["internal"],
                "expires_at": (
                    datetime.now(timezone.utc) - timedelta(minutes=1)
                ).isoformat(),
                "reason": "Invalid expiration",
                "expected_version": 0,
            },
            headers=AUTH,
        )
        assert response.status_code == 422
        assert app.state.node_registry.get(node_id).trust.version == 0
        events = read_audit_events(app)
        failure = next(
            event for event in events
            if event.action is AuditAction.TRUST_APPROVE
        )
        assert failure.outcome is AuditOutcome.FAILURE
        assert failure.error_code is AuditErrorCode.INVALID_TRUST_CONFIGURATION
        assert failure.previous_version is None
        assert failure.new_version is None
        assert app.state.repository.get_node(node_id).trust.version == 0


def test_authentication_failure_audit_error_cannot_grant_access_or_recurse(
    tmp_path, monkeypatch, caplog,
):
    secret = "synthetic-private-audit-path"
    app, node_id = make_trust_audit_app(tmp_path, monkeypatch)
    with TestClient(app) as client:
        def fail_all(_event):
            raise AuditWriteError(secret)

        monkeypatch.setattr(app.state.audit_logger, "write", fail_all)
        response = client.get(trust_url(node_id))
        assert response.status_code == 401
        assert "WWW-Authenticate" in response.headers
        assert secret not in response.text
        assert secret not in caplog.text
        assert app.state.node_registry.get(node_id).trust.version == 0


# ======================================
# E. Recovery management audit coverage
# ======================================


def make_recovery_audit_app(tmp_path, monkeypatch):
    key = configure_controller_environment(monkeypatch)
    url = database_url(tmp_path)
    repository, _cipher = make_recovery_repository(url, key)
    seed_recovery_node(repository)
    interrupted_running(repository, "audit-interrupted")
    repository.close()
    return create_app(
        node_secrets={RECOVERY_WORKER_ID: "5c" * 32},
        execution_tick_interval=3600.0,
        database_url=url,
    )


def test_drain_confirmation_management_is_audited(tmp_path, monkeypatch):
    app = make_recovery_audit_app(tmp_path, monkeypatch)
    with TestClient(app) as client:
        status = client.get("/api/v1/recovery/status", headers=AUTH)
        assert status.status_code == 200
        epoch = status.json()["controller_epoch"]
        confirm_path = (
            f"/api/v1/recovery/workers/{RECOVERY_WORKER_ID}/confirm-drained"
        )

        unauthorized = client.post(
            confirm_path, json={"controller_epoch": epoch, "confirmed": True},
        )
        assert unauthorized.status_code == 401
        wrong_epoch = client.post(
            confirm_path,
            json={
                "controller_epoch": str(uuid4()),
                "confirmed": True,
            },
            headers=AUTH,
        )
        assert wrong_epoch.status_code == 409

        [wrong_epoch_event] = read_audit_events(
            app, action=AuditAction.RECOVERY_DRAIN_CONFIRM,
        )
        assert wrong_epoch_event.outcome is AuditOutcome.FAILURE
        assert wrong_epoch_event.error_code is (
            AuditErrorCode.RECOVERY_EPOCH_MISMATCH
        )
        assert wrong_epoch_event.node_id == RECOVERY_WORKER_ID
        assert wrong_epoch_event.actor_id == ADMIN_ID
        assert wrong_epoch_event.previous_version is None
        assert wrong_epoch_event.new_version is None
        assert wrong_epoch_event.request_id is not None
        auth_failure = next(
            event for event in read_audit_events(app)
            if event.action is AuditAction.ADMIN_FAILURE
        )
        assert auth_failure.actor_type is AuditActorType.ANONYMOUS

        # A successful admission mutation whose audit event fails must surface
        # post-commit failure without rolling back the in-memory confirmation.
        original = app.state.audit_logger.write

        def fail_drain_event(event):
            if event.action is AuditAction.RECOVERY_DRAIN_CONFIRM:
                raise AuditWriteError("private path")
            original(event)

        monkeypatch.setattr(app.state.audit_logger, "write", fail_drain_event)
        failed_audit = client.post(
            confirm_path,
            json={"controller_epoch": epoch, "confirmed": True},
            headers=AUTH,
        )
        assert failed_audit.status_code == 500
        detail = failed_audit.json()["detail"]
        assert detail["code"] == "audit_write_failed_after_commit"
        assert detail["admission_state"] == "waiting_for_heartbeat"
        assert detail["worker_id"] == RECOVERY_WORKER_ID
        assert "private path" not in failed_audit.text
        status_after = client.get("/api/v1/recovery/status", headers=AUTH)
        worker_state = next(
            worker for worker in status_after.json()["workers"]
            if worker["worker_id"] == RECOVERY_WORKER_ID
        )
        assert worker_state["admission_state"] == "waiting_for_heartbeat"
        assert worker_state["drain_confirmed"] is True

        monkeypatch.undo()
        confirmed = client.post(
            confirm_path,
            json={"controller_epoch": epoch, "confirmed": True},
            headers=AUTH,
        )
        assert confirmed.status_code == 200
        success_events = [
            event for event in read_audit_events(
                app, action=AuditAction.RECOVERY_DRAIN_CONFIRM,
            )
            if event.outcome is AuditOutcome.SUCCESS
        ]
        assert len(success_events) == 1
        success_event = success_events[0]
        assert success_event.actor_id == ADMIN_ID
        assert success_event.node_id == RECOVERY_WORKER_ID
        assert success_event.reason is AuditReason.ADMINISTRATIVE_DECISION
        assert success_event.previous_version is None
        assert success_event.new_version is None
        assert success_event.request_id is not None

        # A recovered queue head blocked by admission can be cancelled by the
        # administrator, and the operation is durably audited.
        blocked = client.post(
            "/api/v1/tasks",
            json={
                "task_type": "classification",
                "payload": {"text": "recovered-blocked-head"},
                "data_class": "internal",
                "required_capabilities": ["classification", "unavailable"],
            },
            headers=AUTH,
        )
        assert blocked.status_code == 201, blocked.text
        blocked_body = blocked.json()
        assert client.get(
            f"/api/v1/tasks/{blocked_body['task_id']}", headers=AUTH,
        ).json()["status"] == TaskStatus.QUEUED.value
        blocked_cancel = client.post(
            f"/api/v1/tasks/{blocked_body['task_id']}/cancel",
            json={"expected_version": blocked_body["task_version"]},
            headers=AUTH,
        )
        assert blocked_cancel.status_code == 200
        assert app.state.repository.get_task(
            blocked_body["task_id"],
        ).status is TaskStatus.CANCELLED
        blocked_events = [
            event for event in read_audit_events(
                app, action=AuditAction.TASK_CANCEL,
            )
        ]
        assert len(blocked_events) == 1
        assert blocked_events[0].outcome is AuditOutcome.SUCCESS
        assert blocked_events[0].node_id is None


def test_management_authentication_audit_failure_is_fail_closed(
    tmp_path, monkeypatch,
):
    app = make_recovery_audit_app(tmp_path, monkeypatch)
    with TestClient(app) as client:
        status = client.get("/api/v1/recovery/status", headers=AUTH).json()
        epoch = status["controller_epoch"]
        confirm_path = (
            f"/api/v1/recovery/workers/{RECOVERY_WORKER_ID}/confirm-drained"
        )
        original = app.state.audit_logger.write

        def fail_auth_success(event):
            if event.action is AuditAction.ADMIN_SUCCESS:
                raise AuditWriteError("private path")
            original(event)

        monkeypatch.setattr(
            app.state.audit_logger, "write", fail_auth_success,
        )
        response = client.post(
            confirm_path,
            json={"controller_epoch": epoch, "confirmed": True},
            headers=AUTH,
        )
        assert response.status_code == 500
        assert response.json()["detail"]["code"] == "audit_unavailable"
        status_after = client.get("/api/v1/recovery/status", headers=AUTH)
        worker_state = next(
            worker for worker in status_after.json()["workers"]
            if worker["worker_id"] == RECOVERY_WORKER_ID
        )
        assert worker_state["admission_state"] == (
            "waiting_for_drain_confirmation"
        )
        assert worker_state["drain_confirmed"] is False
        assert read_audit_events(
            app, action=AuditAction.RECOVERY_DRAIN_CONFIRM,
        ) == []


def test_task_cancellation_management_is_audited(tmp_path, monkeypatch):
    app, _node_id = make_trust_audit_app(tmp_path, monkeypatch)
    with TestClient(app) as client:
        first = client.post(
            "/api/v1/tasks",
            json={
                "task_type": "classification",
                "payload": {"text": "audit-cancellation-payload"},
                "data_class": "internal",
                "priority": 5,
            },
            headers=AUTH,
        )
        assert first.status_code == 201, first.text
        first_task = first.json()
        cancel_path = f"/api/v1/tasks/{first_task['task_id']}/cancel"

        unauthorized = client.post(
            cancel_path, json={"expected_version": first_task["task_version"]},
        )
        assert unauthorized.status_code == 401
        stale = client.post(
            cancel_path,
            json={"expected_version": first_task["task_version"] + 10},
            headers=AUTH,
        )
        assert stale.status_code == 409
        cancelled = client.post(
            cancel_path,
            json={"expected_version": first_task["task_version"]},
            headers=AUTH,
        )
        assert cancelled.status_code == 200, cancelled.text
        assert cancelled.json()["status"] == TaskStatus.CANCELLED.value
        duplicate = client.post(
            cancel_path,
            json={"expected_version": first_task["task_version"]},
            headers=AUTH,
        )
        assert duplicate.status_code == 200
        assert duplicate.json()["status"] == TaskStatus.CANCELLED.value

        events = read_audit_events(app, action=AuditAction.TASK_CANCEL)
        assert len(events) == 3
        stale_event = next(
            event for event in events
            if event.outcome is AuditOutcome.FAILURE
        )
        assert stale_event.error_code is (
            AuditErrorCode.TASK_CANCELLATION_CONFLICT
        )
        assert stale_event.actor_id == ADMIN_ID
        assert stale_event.node_id is None
        success_events = [
            event for event in events
            if event.outcome is AuditOutcome.SUCCESS
        ]
        assert len(success_events) == 2
        for event in success_events:
            assert event.actor_id == ADMIN_ID
            assert event.node_id is None
            assert event.previous_version is None
            assert event.new_version is None
            assert event.previous_status is None
            assert event.new_status is None
            assert event.request_id is not None
        task = app.state.repository.get_task(first_task["task_id"])
        assert task.status is TaskStatus.CANCELLED

        second = client.post(
            "/api/v1/tasks",
            json={
                "task_type": "classification",
                "payload": {"text": "post-commit-audit-failure"},
                "data_class": "internal",
            },
            headers=AUTH,
        ).json()
        original = app.state.audit_logger.write

        def fail_task_event(event):
            if event.action is AuditAction.TASK_CANCEL:
                raise AuditWriteError("private path")
            original(event)

        monkeypatch.setattr(app.state.audit_logger, "write", fail_task_event)
        post_commit = client.post(
            f"/api/v1/tasks/{second['task_id']}/cancel",
            json={"expected_version": second["task_version"]},
            headers=AUTH,
        )
        assert post_commit.status_code == 500
        detail = post_commit.json()["detail"]
        assert detail["code"] == "audit_write_failed_after_commit"
        assert detail["task_id"] == second["task_id"]
        assert detail["task_status"] == TaskStatus.CANCELLED.value
        assert "private path" not in post_commit.text
        assert app.state.repository.get_task(
            second["task_id"],
        ).status is TaskStatus.CANCELLED
        monkeypatch.undo()
        assert len(read_audit_events(
            app, action=AuditAction.TASK_CANCEL,
        )) == 3


# ======================================
# F. Sensitive information protection
# ======================================


def test_synthetic_credential_prompt_and_result_markers_are_blocked(
    repository, tmp_path,
):
    markers = {
        "admin-token": "SYNTHETIC-ADMIN-TOKEN-MARKER-0123456789",
        "worker-secret": "cd" * 32,
        "hmac-signature": "ef" * 32,
        "api-key": "SYNTHETIC-API-KEY-MARKER",
        "encryption-key": "SYNTHETIC-ENCRYPTION-KEY-MARKER",
        "prompt": "SYNTHETIC MODEL PROMPT MARKER",
        "worker-result": "SYNTHETIC WORKER RESULT MARKER",
    }
    logger = SQLiteAuditLogger(
        repository,
        env_file=tmp_path / ".env",
        sensitive_values=tuple(markers.values()),
    )
    for label, marker in markers.items():
        event = approve_event(actor_id=f"unsafe-{label}-{marker}")
        with pytest.raises(AuditWriteError) as raised:
            logger.write(event)
        assert marker not in str(raised.value)
    assert row_count(repository) == 0
    database_bytes = Path(repository.database.path).read_bytes()
    for marker in markers.values():
        assert marker.encode("utf-8") not in database_bytes


def test_audit_rows_and_responses_do_not_contain_sensitive_markers(
    tmp_path, monkeypatch, caplog,
):
    key = configure_controller_environment(monkeypatch)
    url = database_url(tmp_path)
    seed_pending_node(url)
    payload_marker = "SYNTHETIC-TASK-PAYLOAD-MARKER"
    reason_marker = "SYNTHETIC-PRIVATE-REASON-MARKER"
    secret_marker = "SYNTHETIC-INVALID-ADMIN-BEARER-MARKER"
    app = create_app(
        node_secrets={NODE_ID: WORKER_SECRET},
        execution_tick_interval=3600.0,
        database_url=url,
    )
    responses = []
    with TestClient(app) as client:
        approved = client.post(
            trust_url(NODE_ID, "approve"),
            json=approval_payload() | {"reason": reason_marker},
            headers=AUTH,
        )
        responses.append(approved)
        assert approved.status_code == 200
        unauthorized = client.get(
            trust_url(NODE_ID),
            headers={"Authorization": f"Bearer {secret_marker}"},
        )
        responses.append(unauthorized)
        assert unauthorized.status_code == 401
        submitted = client.post(
            "/api/v1/tasks",
            json={
                "task_type": "classification",
                "payload": {"text": payload_marker},
                "data_class": "internal",
            },
            headers=AUTH,
        )
        responses.append(submitted)
        assert submitted.status_code == 201
        cancelled = client.post(
            f"/api/v1/tasks/{submitted.json()['task_id']}/cancel",
            json={"expected_version": submitted.json()["task_version"]},
            headers=AUTH,
        )
        responses.append(cancelled)
        assert cancelled.status_code == 200

        all_events = read_audit_events(app)
        serialized = "".join(audit_event_dumps(all_events))
        database_bytes = Path(app.state.repository.database.path).read_bytes()
        response_text = "".join(response.text for response in responses)
        for marker in (
            ADMIN_TOKEN,
            WORKER_SECRET,
            payload_marker,
            reason_marker,
            secret_marker,
        ):
            assert marker not in serialized
            assert marker.encode("utf-8") not in database_bytes
            assert marker not in response_text
            assert marker not in caplog.text
        assert "payload" not in serialized
        assert "authorization" not in serialized.lower()
        assert key not in serialized


# ======================================
# G. Restart and lifecycle behavior
# ======================================


def test_audit_history_survives_controller_restart_and_new_epoch(
    tmp_path, monkeypatch,
):
    configure_controller_environment(monkeypatch)
    url = database_url(tmp_path)
    seed_pending_node(url)
    first_app = create_app(
        node_secrets={},
        execution_tick_interval=3600.0,
        database_url=url,
    )
    with TestClient(first_app) as client:
        approved = client.post(
            trust_url(NODE_ID, "approve"),
            json=approval_payload(),
            headers=AUTH,
        )
        assert approved.status_code == 200
        first_events = read_audit_events(first_app)
        first_epoch = first_app.state.attempt_registry.controller_epoch
        first_dumps = {
            event.event_id: event.model_dump_json() for event in first_events
        }
        assert [event.action for event in first_events].count(
            AuditAction.RECOVERY_COMPLETE
        ) == 1
    assert first_app.state.audit_logger.active is False
    stale_logger = first_app.state.audit_logger
    with pytest.raises(AuditWriteError):
        stale_logger.write(admin_success())
    stale_logger.activate()
    with pytest.raises(AuditWriteError):
        stale_logger.write(admin_success())

    second_app = create_app(
        node_secrets={},
        execution_tick_interval=3600.0,
        database_url=url,
    )
    with TestClient(second_app) as client:
        second_epoch = second_app.state.attempt_registry.controller_epoch
        assert second_epoch != first_epoch
        assert second_app.state.recovery_snapshot.previous_controller_epoch == (
            first_epoch
        )
        second_events = read_audit_events(second_app)
        event_count_before_stale = len(second_events)
        with pytest.raises(AuditWriteError):
            stale_logger.write(admin_success())
        assert len(read_audit_events(second_app)) == event_count_before_stale
        by_id = {event.event_id: event for event in second_events}
        for event_id, dump in first_dumps.items():
            assert by_id[event_id].model_dump_json() == dump
        assert [event.action for event in second_events].count(
            AuditAction.RECOVERY_COMPLETE
        ) == 2
        queried = client.get(trust_url(NODE_ID), headers=AUTH)
        assert queried.status_code == 200
        appended = read_audit_events(second_app)
        assert len(appended) == len(second_events) + 2
        assert [event.action for event in appended[-2:]] == [
            AuditAction.ADMIN_SUCCESS,
            AuditAction.TRUST_GET,
        ]
    assert second_app.state.audit_logger.active is False


def test_failed_startup_cleans_audit_state_and_retry_succeeds(
    tmp_path, monkeypatch,
):
    configure_controller_environment(monkeypatch)
    url = database_url(tmp_path)
    app = create_app(
        node_secrets={},
        execution_tick_interval=3600.0,
        database_url=url,
    )
    original_recovery = SQLiteRepository.recover_controller_state

    def fail_recovery(self):
        raise RuntimeError("injected startup failure")

    monkeypatch.setattr(
        SQLiteRepository, "recover_controller_state", fail_recovery,
    )
    with pytest.raises(RuntimeError, match="injected startup failure"):
        with TestClient(app):
            pytest.fail("startup must fail")
    assert app.state.repository.database.connected is False
    assert app.state.audit_logger.active is False
    assert not hasattr(app.state, "task_service")
    assert not hasattr(app.state, "execution_runner")

    monkeypatch.setattr(
        SQLiteRepository, "recover_controller_state", original_recovery,
    )
    with TestClient(app):
        assert app.state.audit_logger.active is True
        events = read_audit_events(app)
        assert [event.action for event in events] == [
            AuditAction.RECOVERY_COMPLETE,
        ]
    assert app.state.audit_logger.active is False
    assert app.state.repository.database.connected is False

