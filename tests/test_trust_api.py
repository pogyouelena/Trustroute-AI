import json
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from threading import Barrier

import pytest
from fastapi.testclient import TestClient

from backend.audit.audit_logger import AuditWriteError, JSONLAuditLogger
from backend.main import create_app
from backend.models.identity import NodeIdentity, NodeType
from backend.models.runtime_state import ResourceSnapshot, RuntimeStatus
from backend.models.trust_state import TrustStatus
from backend.security.trust_manager import InvalidTrustConfiguration


BASE = "/api/trust/nodes"
NODE_ID = "worker-01"
NODE_URL = f"{BASE}/{NODE_ID}"
ADMIN_ID = "verified-admin"
ADMIN_TOKEN = "test-admin-token-for-trust-api-0123456789"
WORKER_SECRET = "7a" * 32
AUTH = {"Authorization": f"Bearer {ADMIN_TOKEN}"}
TRUST_FIELDS = {
    "node_id", "trust_status", "allowed_data_classes", "approved_by", "expires_at", "version",
}


@pytest.fixture
def audit_path(tmp_path):
    return tmp_path / "logs" / "security-audit.jsonl"


@pytest.fixture
def audit_logger(tmp_path, audit_path, monkeypatch):
    for name in (
        "TRUSTROUTE_NODE_SECRETS", "WORKER_NODE_SECRET", "LLM_API_KEY", "OPENAI_API_KEY",
    ):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("TRUSTROUTE_ADMIN_ID", ADMIN_ID)
    monkeypatch.setenv("TRUSTROUTE_ADMIN_TOKEN", ADMIN_TOKEN)
    return JSONLAuditLogger(
        audit_path, fsync=False, env_file=tmp_path / ".env", sensitive_values=(WORKER_SECRET,),
    )


@pytest.fixture
def app(audit_logger):
    app = create_app(node_secrets={NODE_ID: WORKER_SECRET}, audit_logger=audit_logger)
    app.state.node_registry.register(NodeIdentity(
        node_id=NODE_ID,
        name="Test worker",
        node_type=NodeType.EDGE_WORKER,
        endpoint="http://127.0.0.1:8001",
    ))
    return app


@pytest.fixture
def client(app):
    with TestClient(app) as client:
        yield client


@pytest.fixture
def registry(app):
    return app.state.node_registry


@pytest.fixture
def approval():
    return {
        "allowed_data_classes": ["internal"],
        "expires_at": (datetime.now(timezone.utc) + timedelta(days=1)).isoformat(),
        "reason": "Finished inspection",
        "expected_version": 0,
    }


def read_audit(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def assert_error(response, status, code):
    assert response.status_code == status
    assert response.json()["detail"]["code"] == code


@pytest.mark.parametrize(
    ("method", "url"),
    [("GET", BASE), ("GET", NODE_URL)]
    + [("POST", f"{NODE_URL}/{action}") for action in ("approve", "reject", "review", "revoke")],
)
def test_all_trust_routes_require_admin(client, audit_path, method, url):
    response = client.request(method, url)

    assert response.status_code == 401
    assert response.headers["WWW-Authenticate"] == 'Bearer realm="admin"'
    [failure] = read_audit(audit_path)
    assert failure["action"] == "auth.admin_failure"
    assert failure["actor_type"] == "anonymous"
    assert failure["actor_id"] is None
    assert failure["outcome"] == "FAILURE"
    assert failure["error_code"] == "invalid_admin_credentials"


@pytest.mark.parametrize("token", ["test-wrong-admin-token", WORKER_SECRET])
def test_invalid_admin_and_worker_credentials_are_rejected(client, audit_path, token):
    response = client.get(BASE, headers={"Authorization": f"Bearer {token}"})

    assert response.status_code == 401
    assert token not in response.text
    assert token not in audit_path.read_text(encoding="utf-8")


def test_authentication_precedes_malformed_json_validation(client, audit_path):
    response = client.post(
        f"{NODE_URL}/approve", content=b"{", headers={"Content-Type": "application/json"},
    )

    assert response.status_code == 401
    assert [event["action"] for event in read_audit(audit_path)] == ["auth.admin_failure"]


def test_authenticated_malformed_json_is_safely_rejected_and_audited(client, audit_path):
    response = client.post(
        f"{NODE_URL}/approve", content=f'{{"reason": "{ADMIN_TOKEN}',
        headers={**AUTH, "Content-Type": "application/json"},
    )

    assert_error(response, 422, "invalid_trust_configuration")
    authentication, failure = read_audit(audit_path)
    assert authentication["action"] == "auth.admin_success"
    assert failure["actor_id"] == ADMIN_ID
    assert failure["error_code"] == "invalid_trust_configuration"
    assert ADMIN_TOKEN not in response.text + audit_path.read_text(encoding="utf-8")


def test_verified_admin_can_query_list_and_detail(client, audit_path):
    listing = client.get(BASE, headers=AUTH)
    detail = client.get(NODE_URL, headers=AUTH)

    assert listing.status_code == detail.status_code == 200
    assert listing.json() == [detail.json()]
    assert set(detail.json()) == TRUST_FIELDS
    assert detail.json()["trust_status"] == "pending"
    assert detail.json()["version"] == 0
    events = read_audit(audit_path)
    assert [event["action"] for event in events] == [
        "auth.admin_success", "trust.list", "auth.admin_success", "trust.get",
    ]
    assert all(event["actor_id"] == ADMIN_ID for event in events)
    assert all(event["outcome"] == "SUCCESS" for event in events)
    assert events[-1]["node_id"] == NODE_ID


@pytest.mark.parametrize(
    ("url_action", "audit_action", "previous_status", "new_status", "version"),
    [
        ("approve", "trust.approve", "pending", "trusted", 0),
        ("reject", "trust.reject", "pending", "untrusted", 0),
        ("review", "trust.request_review", "untrusted", "pending", 1),
        ("revoke", "trust.revoke", "trusted", "revoked", 1),
    ],
)
def test_trust_mutations_commit_versions_and_audit_without_changing_runtime(
    client, registry, approval, audit_path, url_action, audit_action, previous_status,
    new_status, version,
):
    if previous_status == "untrusted":
        registry.reject_node(NODE_ID, expected_version=0, rejected_by=ADMIN_ID, reason="Denied")
    elif previous_status == "trusted":
        registry.approve_node(
            NODE_ID, expected_version=0, approved_by=ADMIN_ID,
            allowed_data_classes=["internal"], expires_at=datetime.fromisoformat(approval["expires_at"]),
        )
    runtime = registry.update_runtime(NODE_ID, ResourceSnapshot(
        gpu_metrics_available=False, collected_at=datetime.now(timezone.utc),
        cpu_usage=98, memory_usage=20,
    )).runtime
    assert runtime.status is RuntimeStatus.BUSY
    body = approval if url_action == "approve" else {"expected_version": version, "reason": "Decision"}

    response = client.post(f"{NODE_URL}/{url_action}", json=body, headers=AUTH)

    assert response.status_code == 200
    assert set(response.json()) == TRUST_FIELDS
    assert response.json()["trust_status"] == new_status
    assert response.json()["version"] == version + 1
    node = registry.get(NODE_ID)
    assert node.trust.status is TrustStatus(new_status)
    assert node.trust.version == version + 1
    assert node.runtime == runtime
    authentication, operation = read_audit(audit_path)
    assert authentication["action"] == "auth.admin_success"
    assert operation["action"] == audit_action
    assert operation["actor_id"] == ADMIN_ID
    assert operation["node_id"] == NODE_ID
    assert operation["outcome"] == "SUCCESS"
    assert operation["error_code"] is None
    assert operation["previous_status"] == previous_status
    assert operation["new_status"] == new_status
    assert operation["previous_version"] == version
    assert operation["new_version"] == version + 1
    assert operation["reason"] is not None
    assert datetime.fromisoformat(operation["timestamp"]).utcoffset() == timedelta(0)


def test_trust_queries_do_not_refresh_expired_runtime(client, registry, monkeypatch):
    clock = [0.0]
    monkeypatch.setattr(registry, "_clock", lambda: clock[0])
    runtime = registry.update_runtime(NODE_ID, ResourceSnapshot(
        gpu_metrics_available=False, collected_at=datetime.now(timezone.utc),
        cpu_usage=10, memory_usage=20,
    )).runtime
    assert runtime.status is RuntimeStatus.ONLINE
    clock[0] = 10_000.0

    assert client.get(BASE, headers=AUTH).status_code == 200
    assert client.get(NODE_URL, headers=AUTH).status_code == 200

    clock[0] = 0.0
    assert registry.get(NODE_ID).runtime == runtime


@pytest.mark.parametrize(
    ("method", "url", "body", "status", "code"),
    [
        ("GET", f"{BASE}/worker-absent", None, 404, "node_not_found"),
        ("POST", f"{BASE}/worker-absent/reject", {"expected_version": 0, "reason": "Denied"},
         404, "node_not_found"),
        ("POST", f"{NODE_URL}/reject", {"expected_version": 1, "reason": "Denied"},
         409, "version_conflict"),
        ("POST", f"{NODE_URL}/revoke", {"expected_version": 0, "reason": "Withdrawn"},
         409, "invalid_trust_transition"),
        ("POST", f"{NODE_URL}/reject", {"expected_version": 0, "reason": " "},
         422, "invalid_trust_configuration"),
    ],
)
def test_business_and_validation_failures_are_mapped_and_audited(
    client, audit_path, registry, method, url, body, status, code,
):
    before = registry.get(NODE_ID).trust

    response = client.request(method, url, json=body, headers=AUTH)

    assert_error(response, status, code)
    assert registry.get(NODE_ID).trust == before
    authentication, failure = read_audit(audit_path)
    assert authentication["action"] == "auth.admin_success"
    assert failure["actor_id"] == ADMIN_ID
    assert failure["outcome"] == "FAILURE"
    assert failure["error_code"] == code


@pytest.mark.parametrize(
    ("error", "status", "code"),
    [(InvalidTrustConfiguration, 422, "invalid_trust_configuration"),
     (RuntimeError, 500, "internal_error")],
)
def test_internal_exception_content_never_reaches_response_or_audit(
    client, registry, audit_path, approval, monkeypatch, error, status, code,
):
    def fail(*args, **kwargs):
        raise error(f"Private diagnostic {ADMIN_TOKEN} {WORKER_SECRET}")

    monkeypatch.setattr(registry, "approve_node", fail)

    response = client.post(f"{NODE_URL}/approve", json=approval, headers=AUTH)

    assert_error(response, status, code)
    assert read_audit(audit_path)[-1]["error_code"] == code
    assert registry.get(NODE_ID).trust.version == 0
    combined = response.text + audit_path.read_text(encoding="utf-8")
    assert "Private diagnostic" not in combined
    assert ADMIN_TOKEN not in combined
    assert WORKER_SECRET not in combined


@pytest.mark.parametrize(
    "extra_fields",
    [{"actor_id": ADMIN_TOKEN},
     {"headers": {"Authorization": f"Bearer {ADMIN_TOKEN}", "worker_secret": WORKER_SECRET}}],
    ids=["claimed-actor", "private-headers"],
)
def test_client_identity_and_credentials_in_invalid_payload_are_not_echoed(
    client, audit_path, extra_fields,
):
    response = client.post(
        f"{NODE_URL}/reject",
        json={"expected_version": 0, "reason": "Denied", **extra_fields},
        headers=AUTH,
    )

    assert_error(response, 422, "invalid_trust_configuration")
    assert read_audit(audit_path)[-1]["actor_id"] == ADMIN_ID
    combined = response.text + audit_path.read_text(encoding="utf-8")
    assert ADMIN_TOKEN not in combined
    assert WORKER_SECRET not in combined


def test_query_and_header_cannot_spoof_verified_actor_or_persist_raw_reason(
    client, registry, audit_path, approval,
):
    payload = approval | {"reason": f"Private note with {ADMIN_TOKEN} and {WORKER_SECRET}"}

    response = client.post(
        f"{NODE_URL}/approve", json=payload, params={"actor_id": "query-impostor"},
        headers={**AUTH, "X-Admin-ID": "header-impostor"},
    )

    assert response.status_code == 200
    assert response.json()["approved_by"] == ADMIN_ID
    assert registry.get(NODE_ID).trust.verified_by == ADMIN_ID
    assert registry.get(NODE_ID).trust.reason == "administrative_decision"
    assert read_audit(audit_path)[-1]["actor_id"] == ADMIN_ID
    public_node = client.get(f"/api/v1/nodes/{NODE_ID}")
    assert public_node.status_code == 200
    combined = response.text + public_node.text + audit_path.read_text(encoding="utf-8")
    for private_text in (ADMIN_TOKEN, WORKER_SECRET, "query-impostor", "header-impostor", "Private note"):
        assert private_text not in combined


@pytest.mark.parametrize(
    ("failed_action", "code", "final_version"),
    [("auth.admin_success", "audit_unavailable", 0),
     ("trust.approve", "audit_write_failed_after_commit", 1)],
)
def test_audit_failure_distinguishes_preflight_from_committed_mutation(
    client, registry, audit_logger, audit_path, approval, monkeypatch, failed_action, code,
    final_version,
):
    write = audit_logger.write

    def fail_selected_event(event):
        if event.action.value == failed_action:
            raise AuditWriteError("Private disk path")
        write(event)

    monkeypatch.setattr(audit_logger, "write", fail_selected_event)

    response = client.post(f"{NODE_URL}/approve", json=approval, headers=AUTH)

    assert_error(response, 500, code)
    assert "Private disk path" not in response.text
    assert registry.get(NODE_ID).trust.version == final_version
    if final_version:
        assert response.json()["detail"]["state_committed"] is True
        assert response.json()["detail"]["version"] == final_version
        assert [event["action"] for event in read_audit(audit_path)] == ["auth.admin_success"]
    else:
        assert not audit_path.exists()


def test_failure_audit_error_preserves_primary_business_error(
    client, audit_logger, audit_path, monkeypatch,
):
    write = audit_logger.write

    def fail_outcome(event):
        if event.outcome.value == "FAILURE":
            raise AuditWriteError("Private disk path")
        write(event)

    monkeypatch.setattr(audit_logger, "write", fail_outcome)

    response = client.get(f"{BASE}/worker-absent", headers=AUTH)

    assert_error(response, 404, "node_not_found")
    assert "Private disk path" not in response.text
    assert [event["action"] for event in read_audit(audit_path)] == ["auth.admin_success"]


def test_concurrent_requests_audit_the_exact_versions_seen_by_registry(
    client, audit_path, approval,
):
    start = Barrier(2, timeout=5)

    def submit(action, body):
        start.wait()
        return client.post(f"{NODE_URL}/{action}", headers=AUTH, json=body)

    with ThreadPoolExecutor(max_workers=2) as pool:
        approving = pool.submit(submit, "approve", approval)
        rejecting = pool.submit(submit, "reject", {"expected_version": 0, "reason": "Decision"})
        responses = [approving.result(timeout=10), rejecting.result(timeout=10)]

    assert sorted(response.status_code for response in responses) == [200, 409]
    winning = next(response.json() for response in responses if response.status_code == 200)
    events = read_audit(audit_path)
    assert len({event["request_id"] for event in events}) == 2
    success = next(event for event in events if event["action"] in {"trust.approve", "trust.reject"})
    failure = next(event for event in events if event["action"] == "trust.version_conflict")
    assert (success["previous_status"], success["previous_version"]) == ("pending", 0)
    assert success["new_status"] == failure["previous_status"] == winning["trust_status"]
    assert success["new_version"] == failure["previous_version"] == failure["new_version"] == 1
    assert failure["attempted_action"] != success["action"]
