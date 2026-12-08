"""Tests for the authenticated Controller task management API."""

import json

from datetime import datetime, timedelta, timezone

import pytest
from fastapi.testclient import TestClient

from backend.audit.audit_logger import JSONLAuditLogger
from backend.main import create_app
from backend.models.execution import ExecutionResponse
from backend.models.identity import NodeIdentity, NodeType
from backend.models.runtime_state import ResourceSnapshot
from backend.models.task import TaskStatus, TaskType


ADMIN_ID = "multi-worker-admin"
ADMIN_TOKEN = "multi-worker-admin-token-0123456789abcdef"
AUTH = {"Authorization": f"Bearer {ADMIN_TOKEN}"}
NODE_ID = "task-api-worker"
WORKER_SECRET = "7c" * 32
TASKS = "/api/v1/tasks"
CLASSIFICATION_PAYLOAD = {
    "schema_version": 1,
    "text": "The service is excellent and reliable.",
}
EMBEDDING_PAYLOAD = {
    "schema_version": 1,
    "texts": [
        "TrustRoute AI distributes trusted computing tasks.",
        "可信计算节点负责执行 AI 推理任务。",
    ],
}
LLM_PAYLOAD = {
    "schema_version": 1,
    "prompt": "Explain how AI compute scheduling works.",
    "max_tokens": 128,
}


@pytest.fixture
def admin_env(monkeypatch):
    for name in (
        "TRUSTROUTE_NODE_SECRETS", "WORKER_NODE_SECRET", "LLM_API_KEY",
        "OPENAI_API_KEY",
    ):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("TRUSTROUTE_ADMIN_ID", ADMIN_ID)
    monkeypatch.setenv("TRUSTROUTE_ADMIN_TOKEN", ADMIN_TOKEN)


@pytest.fixture
def audit_logger(tmp_path):
    return JSONLAuditLogger(
        tmp_path / "audit.jsonl",
        fsync=False,
        env_file=tmp_path / ".env",
        sensitive_values=(WORKER_SECRET,),
    )


@pytest.fixture
def app(admin_env, audit_logger):
    return create_app(
        node_secrets={NODE_ID: WORKER_SECRET},
        audit_logger=audit_logger,
        execution_tick_interval=3600.0,
    )


@pytest.fixture
def client(app):
    with TestClient(app) as client:
        yield client


def submit(client, payload, *, headers=AUTH):
    return client.post(TASKS, json=payload, headers=headers)


def ready_node(app):
    registry = app.state.node_registry
    node = registry.register(NodeIdentity(
        node_id=NODE_ID,
        name="Task API Worker",
        node_type=NodeType.EDGE_WORKER,
        endpoint="http://127.0.0.1:9101",
        capabilities=["classification", "cpu_compute"],
    ))
    now = datetime.now(timezone.utc)
    registry.approve_node(
        NODE_ID,
        expected_version=node.trust.version,
        approved_by="task-api-admin",
        allowed_data_classes=["public", "internal"],
        expires_at=now + timedelta(hours=1),
    )
    registry.update_runtime(NODE_ID, ResourceSnapshot(
        gpu_metrics_available=False,
        cpu_usage=10,
        memory_usage=20,
        latency_ms=5,
        collected_at=now,
    ))
    return registry


# ======================================
# Authentication
# ======================================


@pytest.mark.parametrize(
    ("method", "path"),
    [
        ("POST", TASKS),
        ("GET", f"{TASKS}/missing-task"),
        ("GET", f"{TASKS}/missing-task/result"),
        ("GET", f"{TASKS}/missing-task/attempt"),
    ],
)
def test_task_endpoints_require_admin_authentication(client, method, path):
    response = client.request(method, path, json={"task_type": "classification"})

    assert response.status_code == 401
    assert response.headers["WWW-Authenticate"] == 'Bearer realm="admin"'
    assert response.json() == {"detail": "Admin authentication required"}


def test_task_endpoints_reject_wrong_admin_token(client):
    response = client.post(
        TASKS,
        json={"task_type": TaskType.CLASSIFICATION.value,
              "payload": CLASSIFICATION_PAYLOAD},
        headers={"Authorization": "Bearer wrong-token"},
    )

    assert response.status_code == 401


# ======================================
# Submission
# ======================================


@pytest.mark.parametrize(
    ("task_type", "payload", "capabilities"),
    [
        pytest.param(
            TaskType.CLASSIFICATION, CLASSIFICATION_PAYLOAD,
            ["classification"], id="classification",
        ),
        pytest.param(
            TaskType.EMBEDDING, EMBEDDING_PAYLOAD,
            ["embedding", "gpu_compute"], id="embedding",
        ),
        pytest.param(
            TaskType.LLM_INFERENCE, LLM_PAYLOAD,
            ["llm_generation", "cloud_llm"], id="llm",
        ),
    ],
)
def test_submit_task_returns_a_non_sensitive_status_view(
    client, task_type, payload, capabilities,
):
    response = submit(client, {
        "task_type": task_type.value,
        "payload": payload,
    })

    assert response.status_code == 201
    assert response.headers["Cache-Control"] == "no-store"
    body = response.json()

    assert body["task_type"] == task_type.value
    assert body["status"] == TaskStatus.QUEUED.value
    assert body["required_capabilities"] == capabilities
    assert body["selected_node_id"] is None
    assert body["task_version"] == 0
    assert "request" not in body
    assert "payload" not in body
    assert "text" not in response.text
    assert WORKER_SECRET not in response.text
    assert ADMIN_TOKEN not in response.text

    status_response = client.get(f"{TASKS}/{body['task_id']}", headers=AUTH)
    assert status_response.status_code == 200
    assert status_response.json()["status"] == TaskStatus.QUEUED.value
    assert status_response.headers["Cache-Control"] == "no-store"


def test_submit_task_accepts_extra_capabilities_but_requires_mandatory_ones(client):
    response = submit(client, {
        "task_type": TaskType.EMBEDDING.value,
        "payload": EMBEDDING_PAYLOAD,
        "required_capabilities": ["embedding", "gpu_compute", "cpu_compute"],
    })
    assert response.status_code == 201

    rejected = submit(client, {
        "task_type": TaskType.EMBEDDING.value,
        "payload": EMBEDDING_PAYLOAD,
        "required_capabilities": ["embedding"],
    })
    assert rejected.status_code == 422


@pytest.mark.parametrize(
    "payload",
    [
        pytest.param(
            {"task_type": "agent_tool", "payload": {}},
            id="unsupported-task-type",
        ),
        pytest.param(
            {"payload": CLASSIFICATION_PAYLOAD}, id="missing-task-type"),
        pytest.param(
            {"task_type": "classification"}, id="missing-payload"),
        pytest.param(
            {"task_type": "classification", "payload": []},
            id="payload-not-object",
        ),
        pytest.param(
            {
                "task_type": "classification",
                "payload": CLASSIFICATION_PAYLOAD,
                "unknown_field": True,
            },
            id="unknown-field",
        ),
        pytest.param(
            {
                "task_type": "classification",
                "payload": CLASSIFICATION_PAYLOAD,
                "required_capabilities": ["Classification"],
            },
            id="invalid-capability-label",
        ),
        pytest.param(
            {
                "task_type": "classification",
                "payload": CLASSIFICATION_PAYLOAD,
                "priority": 99,
            },
            id="invalid-priority",
        ),
    ],
)
def test_submit_task_rejects_invalid_requests(client, payload):
    response = submit(client, payload)
    assert response.status_code == 422


def test_submit_task_rejects_malformed_and_oversized_bodies(client):
    malformed = client.post(
        TASKS,
        content=b"{not-json",
        headers={**AUTH, "Content-Type": "application/json"},
    )
    assert malformed.status_code == 422
    assert "not-json" not in malformed.text

    empty = client.post(TASKS, content=b"", headers=AUTH)
    assert empty.status_code == 422

    oversized_body = client.post(
        TASKS,
        content=b"x" * (256 * 1024 + 1),
        headers={**AUTH, "Content-Type": "application/json"},
    )
    assert oversized_body.status_code == 413

    oversized_payload = submit(client, {
        "task_type": TaskType.CLASSIFICATION.value,
        "payload": {"schema_version": 1, "text": "x" * (64 * 1024)},
    })
    assert oversized_payload.status_code == 413


# ======================================
# Status, Attempt, and Result
# ======================================


def test_unknown_tasks_return_404(client):
    for suffix in ("", "/result", "/attempt"):
        response = client.get(f"{TASKS}/does-not-exist{suffix}", headers=AUTH)
        assert response.status_code == 404


def test_rejected_task_exposes_terminal_status_and_no_attempt(client):
    response = submit(client, {
        "task_type": TaskType.CLASSIFICATION.value,
        "payload": CLASSIFICATION_PAYLOAD,
    })
    task_id = response.json()["task_id"]

    app_dispatcher = client.app.state.execution_dispatcher
    claimed = app_dispatcher.schedule_next()
    assert claimed is not None
    assert claimed.task_id == task_id

    status_response = client.get(f"{TASKS}/{task_id}", headers=AUTH)
    body = status_response.json()
    assert body["status"] == TaskStatus.REJECTED.value
    assert body["error_code"] == "no_candidates"

    result_response = client.get(f"{TASKS}/{task_id}/result", headers=AUTH)
    assert result_response.status_code == 200
    assert result_response.json()["status"] == TaskStatus.REJECTED.value
    assert result_response.json()["result"] is None

    attempt_response = client.get(f"{TASKS}/{task_id}/attempt", headers=AUTH)
    assert attempt_response.status_code == 404


def test_attempt_and_result_views_after_execution(client, app):
    ready_node(app)
    response = submit(client, {
        "task_type": TaskType.CLASSIFICATION.value,
        "payload": CLASSIFICATION_PAYLOAD,
    })
    task_id = response.json()["task_id"]

    dispatcher = app.state.execution_dispatcher
    assert dispatcher.schedule_next().task_id == task_id

    status_body = client.get(f"{TASKS}/{task_id}", headers=AUTH).json()
    assert status_body["status"] == TaskStatus.SCHEDULED.value
    assert status_body["selected_node_id"] == NODE_ID

    unresolved = client.get(f"{TASKS}/{task_id}/result", headers=AUTH)
    assert unresolved.status_code == 409

    attempt_body = client.get(
        f"{TASKS}/{task_id}/attempt", headers=AUTH
    ).json()
    assert attempt_body["attempt"]["worker_id"] == NODE_ID
    assert attempt_body["attempt"]["status"] == "offered"
    assert attempt_body["receipt"] is None
    assert WORKER_SECRET not in json.dumps(attempt_body)

    attempt = dispatcher.get_execution_snapshot(task_id).attempt
    grant = dispatcher.start(task_id, attempt.attempt_id, NODE_ID)
    result = ExecutionResponse(
        task_id=grant.request.task_id,
        attempt_id=grant.offer.attempt_id,
        controller_epoch=grant.offer.controller_epoch,
        success=True,
        output={"label": "positive"},
        latency_ms=12.5,
    )
    receipt = dispatcher.submit_result(NODE_ID, result)

    result_body = client.get(f"{TASKS}/{task_id}/result", headers=AUTH).json()
    assert result_body["status"] == TaskStatus.COMPLETED.value
    assert result_body["result"]["output"] == {"label": "positive"}
    assert result_body["receipt"]["status"] == "completed"
    assert result_body["receipt"]["worker_id"] == NODE_ID
    # queued -> filtering -> scheduled -> running -> completed.
    assert result_body["receipt"]["task_version"] == 4

    attempt_after = client.get(f"{TASKS}/{task_id}/attempt", headers=AUTH).json()
    assert attempt_after["attempt"]["status"] == "completed"
    assert attempt_after["receipt"]["attempt_id"] == str(receipt.attempt_id)

    final_status = client.get(f"{TASKS}/{task_id}", headers=AUTH).json()
    assert final_status["status"] == TaskStatus.COMPLETED.value


# ======================================
# Data classification contract
# ======================================


def test_submission_preserves_declared_data_class(client):
    response = submit(client, {
        "task_type": TaskType.CLASSIFICATION.value,
        "payload": CLASSIFICATION_PAYLOAD,
        "data_class": "confidential",
    })

    assert response.status_code == 201
    assert response.json()["data_class"] == "confidential"

    task_id = response.json()["task_id"]
    status_response = client.get(f"{TASKS}/{task_id}", headers=AUTH)
    assert status_response.json()["data_class"] == "confidential"


def test_submission_rejects_unknown_data_class_without_downgrading(client):
    response = submit(client, {
        "task_type": TaskType.CLASSIFICATION.value,
        "payload": CLASSIFICATION_PAYLOAD,
        "data_class": "top-secret",
    })

    assert response.status_code == 422
    assert "top-secret" not in response.text


def test_structured_sensitive_metadata_raises_the_data_classification(client):
    response = submit(client, {
        "task_type": TaskType.CLASSIFICATION.value,
        "payload": {
            **CLASSIFICATION_PAYLOAD,
            "password": "sensitive-value-not-to-be-echoed",
        },
        "data_class": "public",
    })

    assert response.status_code == 201
    assert response.json()["data_class"] == "restricted"
    assert "sensitive-value-not-to-be-echoed" not in response.text

    task_id = response.json()["task_id"]
    status_response = client.get(f"{TASKS}/{task_id}", headers=AUTH)
    assert status_response.json()["data_class"] == "restricted"
    assert "sensitive-value-not-to-be-echoed" not in status_response.text


def test_submission_rejects_payload_beyond_classification_scan_limits(client):
    from backend.security.classifier import MAX_SCAN_DEPTH

    marker = "private-classification-limit-marker"
    payload = {"password": marker}
    for _ in range(MAX_SCAN_DEPTH + 1):
        payload = {"nested": payload}

    response = submit(client, {
        "task_type": TaskType.CLASSIFICATION.value,
        "payload": payload,
    })

    assert response.status_code == 422
    body = response.json()
    assert body["detail"]["code"] == "classification_scan_limit_exceeded"
    assert marker not in response.text
    assert "password" not in response.text

    # No task record was created and no scheduling/dispatch work was triggered.
    assert client.app.state.task_service.list_tasks() == []
    assert client.app.state.execution_dispatcher.schedule_next() is None


def test_embedding_submission_enables_gpu_capacity_reservation(client):
    response = submit(client, {
        "task_type": TaskType.EMBEDDING.value,
        "payload": EMBEDDING_PAYLOAD,
    })

    assert response.status_code == 201
    record = client.app.state.task_service.get_task(
        response.json()["task_id"]
    )

    assert record.request.requires_gpu is True
    assert record.request.min_gpu_memory_gb == 2.0


def test_embedding_submission_cannot_lower_the_gpu_memory_floor(client):
    response = submit(client, {
        "task_type": TaskType.EMBEDDING.value,
        "payload": EMBEDDING_PAYLOAD,
        "requires_gpu": False,
        "min_gpu_memory_gb": 0.5,
    })

    assert response.status_code == 201
    record = client.app.state.task_service.get_task(
        response.json()["task_id"]
    )

    assert record.request.requires_gpu is True
    assert record.request.min_gpu_memory_gb == 2.0


def test_embedding_submission_preserves_a_higher_gpu_memory_request(client):
    response = submit(client, {
        "task_type": TaskType.EMBEDDING.value,
        "payload": EMBEDDING_PAYLOAD,
        "min_gpu_memory_gb": 4.0,
    })

    assert response.status_code == 201
    record = client.app.state.task_service.get_task(
        response.json()["task_id"]
    )

    assert record.request.min_gpu_memory_gb == 4.0
