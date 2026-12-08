"""Focused tests for Stage 4.6.2 Node, Trust and Runtime persistence."""

import sqlite3

from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from backend.audit.audit_logger import JSONLAuditLogger
from backend.database.db import DatabaseInitializationError
from backend.database.repository import (
    RepositoryDataError,
    RepositoryError,
    RepositoryVersionConflict,
    SQLiteRepository,
)
from backend.main import create_app
from backend.models.identity import NodeIdentity, NodeType
from backend.models.runtime_state import ResourceSnapshot, RuntimeStatus
from backend.models.task import TaskRequest, TaskType
from backend.models.trust_state import DataClassification, TrustStatus
from backend.nodes.registry import NodeRegistry, VersionConflict
from backend.scheduler.engine import SchedulerEngine
from backend.security.identity import generate_node_secret
from backend.security.task_encryption import generate_task_encryption_key
from tests.test_worker_handler_registry import agent_metrics
from worker.agent import WorkerAgent


NOW = datetime.now(timezone.utc).replace(microsecond=0)
NODE_ID = "persisted-node-001"
PUBLIC = DataClassification.PUBLIC


def database_url(tmp_path: Path, name: str = "nodes.db") -> str:
    return f"sqlite:///{(tmp_path / name).as_posix()}"


def make_repository(tmp_path: Path, name: str = "nodes.db") -> SQLiteRepository:
    repository = SQLiteRepository.from_url(database_url(tmp_path, name))
    repository.initialize()
    return repository


def make_identity(
    node_id: str = NODE_ID,
    *,
    capabilities=("classification",),
    created_at: datetime | None = None,
) -> NodeIdentity:
    return NodeIdentity(
        node_id=node_id,
        name="Persistent Worker",
        node_type=NodeType.EDGE_WORKER,
        endpoint="http://127.0.0.1:9701",
        capabilities=list(capabilities),
        created_at=created_at or NOW,
    )


def make_metrics(*, gpu: bool = False, latency_ms: float = 12.0) -> ResourceSnapshot:
    return ResourceSnapshot(
        gpu_metrics_available=gpu,
        gpu_usage=10 if gpu else None,
        gpu_memory_total_mib=8192 if gpu else None,
        gpu_memory_used_mib=1024 if gpu else None,
        cpu_usage=12,
        memory_usage=18,
        latency_ms=latency_ms,
        collected_at=NOW,
    )


def approve(registry: NodeRegistry, node_id: str = NODE_ID) -> None:
    current = registry.get(node_id, refresh_runtime=False)
    assert current is not None
    registry.approve_node(
        node_id,
        expected_version=current.trust.version,
        approved_by="persistence-admin",
        allowed_data_classes=[PUBLIC],
        expires_at=NOW + timedelta(hours=1),
        reason="persistence test approval",
    )


def audit_logger(tmp_path: Path) -> JSONLAuditLogger:
    return JSONLAuditLogger(
        tmp_path / "audit.jsonl",
        fsync=False,
        env_file=tmp_path / ".env",
    )


# ======================================
# Node persistence
# ======================================


def test_node_registration_is_persisted_before_use(tmp_path):
    repository = make_repository(tmp_path)
    registry = NodeRegistry(repository=repository)
    try:
        registered = registry.register(make_identity())

        persisted = repository.get_node(NODE_ID)

        assert persisted is not None
        assert persisted.identity.node_id == NODE_ID
        assert persisted.identity.capabilities == ["classification"]
        assert persisted.trust.status is TrustStatus.PENDING
        assert persisted.trust.version == 0
        assert persisted.runtime.status is RuntimeStatus.OFFLINE
        assert registered.identity.node_id == persisted.identity.node_id
    finally:
        repository.close()


def test_duplicate_registration_in_the_same_lifetime_is_rejected(tmp_path):
    repository = make_repository(tmp_path)
    registry = NodeRegistry(repository=repository)
    try:
        registry.register(make_identity())

        with pytest.raises(ValueError, match="already exists"):
            registry.register(make_identity())

        assert registry.count() == 1
        assert len(repository.list_nodes()) == 1
    finally:
        repository.close()


def test_identity_and_capabilities_survive_reopen(tmp_path):
    repository = make_repository(tmp_path)
    registry = NodeRegistry(repository=repository)
    created_at = datetime(2026, 12, 8, 3, 4, 5, tzinfo=timezone.utc)
    try:
        registry.register(make_identity(
            capabilities=("classification", "cpu_compute"),
            created_at=created_at,
        ))
    finally:
        repository.close()

    reopened = make_repository(tmp_path)
    recovered_registry = NodeRegistry(repository=reopened)
    try:
        recovered = recovered_registry.hydrate()[0]

        assert recovered.identity.node_id == NODE_ID
        assert recovered.identity.node_type is NodeType.EDGE_WORKER
        assert recovered.identity.capabilities == [
            "classification", "cpu_compute",
        ]
        assert recovered.identity.created_at == created_at
        assert recovered.trust.status is TrustStatus.PENDING
        assert recovered.trust.version == 0
        assert recovered.runtime.status is RuntimeStatus.OFFLINE
    finally:
        reopened.close()


# ======================================
# Trust persistence
# ======================================


def test_trust_approval_persists_exactly_across_reopen(tmp_path):
    repository = make_repository(tmp_path)
    registry = NodeRegistry(repository=repository)
    try:
        registry.register(make_identity())
        approve(registry)
        approved = registry.get(NODE_ID, refresh_runtime=False)
        assert approved is not None
    finally:
        repository.close()

    reopened = make_repository(tmp_path)
    recovered_registry = NodeRegistry(repository=reopened)
    try:
        recovered_registry.hydrate()
        recovered = recovered_registry.get(NODE_ID, refresh_runtime=False)

        assert recovered is not None
        assert recovered.trust.status is TrustStatus.TRUSTED
        assert recovered.trust.version == 1
        assert recovered.trust.version == approved.trust.version
        assert recovered.trust.allowed_data_classes == [PUBLIC]
        assert recovered.trust.expires_at == approved.trust.expires_at
        assert recovered.trust.verified_by == "persistence-admin"
        assert recovered.trust.reason == "persistence test approval"
        assert recovered.runtime.status is RuntimeStatus.OFFLINE
    finally:
        reopened.close()


@pytest.mark.parametrize("transition", ["reject", "revoke"])
def test_rejection_and_revocation_states_persist(tmp_path, transition):
    repository = make_repository(tmp_path)
    registry = NodeRegistry(repository=repository)
    try:
        node = registry.register(make_identity())
        if transition == "reject":
            registry.reject_node(
                NODE_ID,
                expected_version=node.trust.version,
                rejected_by="persistence-admin",
                reason="rejected in persistence test",
            )
            expected_status = TrustStatus.UNTRUSTED
            expected_version = 1
        else:
            approve(registry)
            trusted = registry.get(NODE_ID, refresh_runtime=False)
            registry.revoke_node(
                NODE_ID,
                expected_version=trusted.trust.version,
                revoked_by="persistence-admin",
                reason="revoked in persistence test",
            )
            expected_status = TrustStatus.REVOKED
            expected_version = 2
    finally:
        repository.close()

    reopened = make_repository(tmp_path)
    recovered_registry = NodeRegistry(repository=reopened)
    try:
        recovered_registry.hydrate()
        recovered = recovered_registry.get(NODE_ID, refresh_runtime=False)

        assert recovered is not None
        assert recovered.trust.status is expected_status
        assert recovered.trust.version == expected_version
        assert recovered.runtime.status is RuntimeStatus.OFFLINE
    finally:
        reopened.close()


def test_optimistic_trust_conflicts_do_not_overwrite_persisted_state(tmp_path):
    repository = make_repository(tmp_path)
    registry = NodeRegistry(repository=repository)
    try:
        registry.register(make_identity())

        with pytest.raises(VersionConflict):
            registry.approve_node(
                NODE_ID,
                expected_version=1,
                approved_by="persistence-admin",
                allowed_data_classes=[PUBLIC],
                expires_at=NOW + timedelta(hours=1),
            )

        persisted = repository.get_node(NODE_ID)
        assert persisted.trust.status is TrustStatus.PENDING
        assert persisted.trust.version == 0

        approve(registry)
        assert repository.get_node(NODE_ID).trust.version == 1
    finally:
        repository.close()


def test_concurrent_trust_updates_cannot_overwrite_each_other(tmp_path):
    repository = make_repository(tmp_path)
    registry = NodeRegistry(repository=repository)
    try:
        registry.register(make_identity())

        def approve_same_version():
            try:
                registry.approve_node(
                    NODE_ID,
                    expected_version=0,
                    approved_by="persistence-admin",
                    allowed_data_classes=[PUBLIC],
                    expires_at=NOW + timedelta(hours=1),
                )
                return "approved"
            except VersionConflict:
                return "conflict"

        with ThreadPoolExecutor(max_workers=2) as executor:
            results = list(executor.map(lambda _: approve_same_version(), range(2)))

        assert sorted(results) == ["approved", "conflict"]
        assert repository.get_node(NODE_ID).trust.version == 1
    finally:
        repository.close()


def test_repository_trust_version_conflict_is_reported(tmp_path):
    repository = make_repository(tmp_path)
    registry = NodeRegistry(repository=repository)
    try:
        registry.register(make_identity())
        persisted = repository.get_node(NODE_ID)
        updated = persisted.trust.model_copy(update={
            "status": TrustStatus.TRUSTED,
            "version": 1,
        })

        repository.save_trust(
            NODE_ID, updated, expected_version=0,
        )
        with pytest.raises(RepositoryVersionConflict) as error:
            repository.save_trust(
                NODE_ID, updated, expected_version=0,
            )

        assert error.value.expected_version == 0
        assert error.value.actual_version == 1
    finally:
        repository.close()


# ======================================
# Runtime persistence and recovery
# ======================================


def test_runtime_heartbeat_persists_metrics_and_forces_offline_on_reopen(tmp_path):
    repository = make_repository(tmp_path)
    registry = NodeRegistry(repository=repository)
    try:
        registry.register(make_identity(capabilities=("embedding", "gpu_compute")))
        approve(registry)
        updated = registry.update_runtime(NODE_ID, make_metrics(gpu=True))

        persisted = repository.get_node(NODE_ID)
        assert persisted.runtime.status is RuntimeStatus.ONLINE
        assert persisted.runtime.gpu_memory_total_mib == 8192
        assert persisted.runtime.gpu_memory_used_mib == 1024
        assert persisted.runtime.last_heartbeat is not None
        assert updated.runtime.status is RuntimeStatus.ONLINE
        trust_before = persisted.trust.model_dump(mode="python")
    finally:
        repository.close()

    reopened = make_repository(tmp_path)
    recovered_registry = NodeRegistry(repository=reopened)
    try:
        recovered_registry.hydrate()
        recovered = recovered_registry.get(NODE_ID, refresh_runtime=False)

        assert recovered.runtime.status is RuntimeStatus.OFFLINE
        assert "restart" in recovered.runtime.reason.lower()
        assert recovered.runtime.gpu_memory_total_mib == 8192
        assert recovered.runtime.gpu_memory_used_mib == 1024
        assert recovered.runtime.last_heartbeat is not None
        assert recovered.trust.model_dump(mode="python") == trust_before
        assert recovered_registry._heartbeat_times == {}

        # Hydration persists the forced-offline diagnostic Runtime state.
        persisted_after = reopened.get_node(NODE_ID)
        assert persisted_after.runtime.status is RuntimeStatus.OFFLINE
    finally:
        reopened.close()


def test_recovered_gpu_metrics_cannot_authorize_execution_before_heartbeat(tmp_path):
    repository = make_repository(tmp_path)
    registry = NodeRegistry(repository=repository)
    try:
        registry.register(make_identity(capabilities=("embedding", "gpu_compute")))
        approve(registry)
        registry.update_runtime(NODE_ID, make_metrics(gpu=True))
    finally:
        repository.close()

    reopened = make_repository(tmp_path)
    recovered_registry = NodeRegistry(repository=reopened)
    try:
        recovered_registry.hydrate()
        task = TaskRequest(
            task_type=TaskType.EMBEDDING,
            data_class=PUBLIC,
            required_capabilities=["embedding", "gpu_compute"],
            requires_gpu=True,
            min_gpu_memory_gb=2.0,
        )

        result = SchedulerEngine().evaluate(
            recovered_registry.list_nodes(refresh_runtime=False),
            task,
            now=datetime.now(timezone.utc),
        )

        assert result.eligible_node_ids == ()
        assert result.decisions[0].reason_code == "runtime_status_offline"
    finally:
        reopened.close()


def test_runtime_update_does_not_modify_trust(tmp_path):
    repository = make_repository(tmp_path)
    registry = NodeRegistry(repository=repository)
    try:
        registry.register(make_identity())
        approve(registry)
        before = registry.get(NODE_ID, refresh_runtime=False).trust.model_dump(mode="python")

        registry.update_runtime(NODE_ID, make_metrics(gpu=True))

        after = registry.get(NODE_ID, refresh_runtime=False).trust.model_dump(mode="python")
        persisted = repository.get_node(NODE_ID)
        assert after == before
        assert persisted.trust.model_dump(mode="python") == before
        assert persisted.trust.version == 1
    finally:
        repository.close()


def test_persistence_failure_does_not_publish_online_runtime(tmp_path, monkeypatch):
    repository = make_repository(tmp_path)
    registry = NodeRegistry(repository=repository)
    try:
        registry.register(make_identity())
        before = registry.get(NODE_ID, refresh_runtime=False)

        def fail_runtime(*args, **kwargs):
            raise RepositoryError("simulated write failure")

        monkeypatch.setattr(repository, "save_runtime", fail_runtime)
        with pytest.raises(RepositoryError):
            registry.update_runtime(NODE_ID, make_metrics(gpu=True))

        current = registry.get(NODE_ID, refresh_runtime=False)
        assert current.runtime.status is before.runtime.status
        assert current.trust.model_dump(mode="python") == before.trust.model_dump(mode="python")
        assert registry._heartbeat_times == {}
    finally:
        repository.close()


# ======================================
# Re-registration and data validation
# ======================================


def test_recovered_node_allows_one_matching_reregistration_after_restart(tmp_path):
    repository = make_repository(tmp_path)
    registry = NodeRegistry(repository=repository)
    try:
        original = registry.register(make_identity())
        approve(registry)
    finally:
        repository.close()

    reopened = make_repository(tmp_path)
    recovered_registry = NodeRegistry(repository=reopened)
    try:
        recovered_registry.hydrate()
        reconnected = recovered_registry.register(make_identity(
            created_at=NOW + timedelta(days=1),
        ))
        recovered = recovered_registry.get(NODE_ID, refresh_runtime=False)

        assert reconnected.identity.created_at == original.identity.created_at
        assert recovered.identity.created_at == original.identity.created_at
        assert recovered.trust.status is TrustStatus.TRUSTED
        assert recovered.trust.version == 1
        assert recovered.runtime.status is RuntimeStatus.OFFLINE

        with pytest.raises(ValueError, match="already exists"):
            recovered_registry.register(make_identity(
                created_at=NOW + timedelta(days=2),
            ))

        assert len(reopened.list_nodes()) == 1
    finally:
        reopened.close()


def test_persistence_failure_does_not_publish_node(tmp_path, monkeypatch):
    repository = make_repository(tmp_path)
    registry = NodeRegistry(repository=repository)
    try:
        def fail_save(*args, **kwargs):
            raise RepositoryError("simulated write failure")

        monkeypatch.setattr(repository, "save_node", fail_save)
        with pytest.raises(RepositoryError):
            registry.register(make_identity())

        assert registry.get(NODE_ID) is None
        assert registry.count() == 0
        assert repository.list_nodes() == []
    finally:
        repository.close()


def test_corrupt_persisted_node_is_rejected(tmp_path):
    repository = make_repository(tmp_path)
    registry = NodeRegistry(repository=repository)
    try:
        registry.register(make_identity())
        repository.execute(
            "UPDATE nodes SET identity_json = ? WHERE node_id = ?",
            ("{not-json", NODE_ID),
        )
    finally:
        repository.close()

    reopened = make_repository(tmp_path)
    try:
        with pytest.raises(RepositoryDataError):
            reopened.load_nodes()

        recovered_registry = NodeRegistry(repository=reopened)
        with pytest.raises(RepositoryDataError):
            recovered_registry.hydrate()
    finally:
        reopened.close()


def test_database_failure_fails_closed_for_trust_update(tmp_path):
    repository = make_repository(tmp_path)
    registry = NodeRegistry(repository=repository)
    try:
        registry.register(make_identity())
        repository.close()

        with pytest.raises(Exception):
            approve(registry)

        persisted_after_reopen = make_repository(tmp_path)
        try:
            assert persisted_after_reopen.get_node(NODE_ID).trust.status is TrustStatus.PENDING
        finally:
            persisted_after_reopen.close()
    finally:
        repository.close()


def test_authentication_secrets_are_not_persisted(tmp_path):
    repository = make_repository(tmp_path)
    registry = NodeRegistry(repository=repository)
    secret_marker = "never-persist-this-node-secret-0123456789abcdef"
    admin_marker = "never-persist-this-admin-token"
    try:
        registry.register(make_identity())
        approve(registry)
        registry.update_runtime(NODE_ID, make_metrics(gpu=True))
        repository.close()

        data = Path(repository.database.path).read_bytes()
        for marker in (secret_marker, admin_marker, "Bearer", "LLM_API_KEY"):
            assert marker.encode("utf-8") not in data

        raw = sqlite3.connect(repository.database.path)
        columns = {
            row[1]
            for row in raw.execute("PRAGMA table_info(nodes)").fetchall()
        }
        raw.close()
        assert "node_secret" not in columns
        assert "admin_token" not in columns
    finally:
        repository.close()


# ======================================
# Application lifecycle
# ======================================


def test_application_without_database_url_keeps_no_repository(tmp_path, monkeypatch):
    monkeypatch.delenv("DATABASE_URL", raising=False)
    monkeypatch.setattr("backend.main.load_database_url", lambda: None)

    app = create_app(
        node_secrets={},
        audit_logger=audit_logger(tmp_path),
        execution_tick_interval=3600.0,
    )

    assert app.state.repository is None
    assert app.state.database is None
    with TestClient(app) as client:
        assert client.get("/health").status_code == 200
        assert app.state.node_registry.repository is None


def test_application_restart_recovers_nodes_offline_and_trust(tmp_path, monkeypatch):
    url = database_url(tmp_path, "application.db")
    monkeypatch.setenv("DATABASE_URL", url)
    monkeypatch.setenv(
        "TRUSTROUTE_TASK_ENCRYPTION_KEY",
        generate_task_encryption_key(),
    )

    first_app = create_app(
        node_secrets={},
        audit_logger=audit_logger(tmp_path),
        execution_tick_interval=3600.0,
    )
    try:
        with TestClient(first_app):
            registry = first_app.state.node_registry
            registry.register(make_identity())
            approve(registry)
            registry.update_runtime(NODE_ID, make_metrics(gpu=True))
    finally:
        # Lifespan shutdown closes the database.
        pass

    second_app = create_app(
        node_secrets={},
        audit_logger=audit_logger(tmp_path),
        execution_tick_interval=3600.0,
    )
    try:
        with TestClient(second_app) as client:
            restored = second_app.state.node_registry.get(
                NODE_ID, refresh_runtime=False,
            )
            assert restored is not None
            assert restored.trust.status is TrustStatus.TRUSTED
            assert restored.trust.version == 1
            assert restored.runtime.status is RuntimeStatus.OFFLINE

            response = client.get(f"/api/v1/nodes/{NODE_ID}")
            assert response.status_code == 200
            assert response.json()["runtime"]["status"] == "offline"
            assert response.json()["trust"]["status"] == "trusted"
    finally:
        pass


def test_worker_reregisters_and_heartbeats_after_controller_restart(
    tmp_path, monkeypatch,
):
    url = database_url(tmp_path, "worker-restart.db")
    monkeypatch.setenv("DATABASE_URL", url)
    monkeypatch.setenv(
        "TRUSTROUTE_TASK_ENCRYPTION_KEY",
        generate_task_encryption_key(),
    )
    secret = generate_node_secret()
    identity = make_identity()

    def post_factory(client):
        def post(path, body):
            response = client.post(path, json=body)
            return response.status_code, response.json()
        return post

    first_app = create_app(
        node_secrets={NODE_ID: secret},
        audit_logger=audit_logger(tmp_path),
        execution_tick_interval=3600.0,
    )
    with TestClient(first_app) as client:
        first_worker = WorkerAgent(
            identity, secret, post_factory(client), agent_metrics,
        )
        first_worker.step()
        approve(first_app.state.node_registry)

    second_app = create_app(
        node_secrets={NODE_ID: secret},
        audit_logger=audit_logger(tmp_path),
        execution_tick_interval=3600.0,
    )
    with TestClient(second_app) as client:
        second_worker = WorkerAgent(
            identity, secret, post_factory(client), agent_metrics,
        )
        second_worker.step()

        restored = second_app.state.node_registry.get(
            NODE_ID, refresh_runtime=False,
        )
        assert restored.trust.status is TrustStatus.TRUSTED
        assert restored.trust.version == 1
        assert restored.runtime.status is RuntimeStatus.ONLINE


def test_database_initialization_failure_fails_app_startup(tmp_path, monkeypatch):
    blocked_parent = tmp_path / "blocked"
    blocked_parent.write_text("not a directory", encoding="utf-8")
    url = f"sqlite:///{(blocked_parent / 'trustroute.db').as_posix()}"
    monkeypatch.setenv("DATABASE_URL", url)

    with pytest.raises(DatabaseInitializationError):
        create_app(
            node_secrets={},
            audit_logger=audit_logger(tmp_path),
        )
