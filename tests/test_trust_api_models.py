import json
from datetime import datetime, timedelta, timezone

import pytest
from pydantic import ValidationError

from backend.models.identity import NodeIdentity, NodeType
from backend.models.node import ComputeNode
from backend.models.runtime_state import RuntimeStatus
from backend.models.trust_api import (
    TrustApproveRequest,
    TrustListResponse,
    TrustRejectRequest,
    TrustResponse,
    TrustReviewRequest,
    TrustRevokeRequest,
)
from backend.models.trust_state import DataClassification, TrustStatus
from backend.security.trust_manager import TrustManager


@pytest.fixture
def approval_payload():
    return {
        "allowed_data_classes": ["public", "internal"],
        "expires_at": datetime.now(timezone.utc) + timedelta(days=1),
        "expected_version": 0,
    }


@pytest.fixture
def trust_payload():
    return {
        "node_id": "worker-01",
        "trust_status": "pending",
        "allowed_data_classes": [],
        "version": 0,
    }


def test_approve_request_accepts_offset_aware_iso_timestamp(approval_payload):
    expiry = approval_payload["expires_at"].astimezone(timezone(timedelta(hours=8)))
    approval_payload["expires_at"] = expiry.isoformat()

    request = TrustApproveRequest(**approval_payload)

    assert request.allowed_data_classes == [
        DataClassification.PUBLIC,
        DataClassification.INTERNAL,
    ]
    assert isinstance(request.allowed_data_classes[0], DataClassification)
    assert request.expires_at == expiry
    assert request.reason == "Node approved"
    assert request.expected_version == 0


@pytest.mark.parametrize("model", [TrustRejectRequest, TrustRevokeRequest])
def test_reason_and_version_requests(model):
    request = model(reason="  Manager decision  ", expected_version=2)

    assert request.reason == "Manager decision"
    assert request.expected_version == 2


def test_review_request_uses_trust_manager_default_reason():
    request = TrustReviewRequest(expected_version=1)

    assert request.reason == "Re-review requested"
    assert request.expected_version == 1


def test_trust_response_accepts_pending_state(trust_payload):
    response = TrustResponse(**trust_payload)

    assert response.node_id == "worker-01"
    assert response.trust_status is TrustStatus.PENDING
    assert response.allowed_data_classes == []
    assert response.approved_by is None
    assert response.expires_at is None
    assert response.version == 0


def test_trust_list_response_serializes_to_a_json_array(trust_payload):
    trust = TrustResponse(**trust_payload)
    response = TrustListResponse(root=[trust])

    assert response.root == [trust]
    assert json.loads(response.model_dump_json()) == [trust.model_dump(mode="json")]
    assert TrustListResponse.model_validate_json(response.model_dump_json()) == response
    assert TrustListResponse(root=[]).model_dump() == []


@pytest.mark.parametrize(
    "field", ["allowed_data_classes", "expires_at", "expected_version"],
)
def test_approve_requires_transition_fields(approval_payload, field):
    del approval_payload[field]

    with pytest.raises(ValidationError, match=field):
        TrustApproveRequest(**approval_payload)


@pytest.mark.parametrize("model", [TrustRejectRequest, TrustRevokeRequest])
def test_reject_and_revoke_require_reason(model):
    with pytest.raises(ValidationError, match="reason"):
        model(expected_version=0)


@pytest.mark.parametrize(
    "model", [TrustRejectRequest, TrustReviewRequest, TrustRevokeRequest],
)
def test_requests_require_expected_version(model):
    with pytest.raises(ValidationError, match="expected_version"):
        model(reason="State reviewed")


@pytest.mark.parametrize(
    "field", ["node_id", "trust_status", "allowed_data_classes", "version"],
)
def test_trust_response_requires_state_fields(trust_payload, field):
    del trust_payload[field]

    with pytest.raises(ValidationError, match=field):
        TrustResponse(**trust_payload)


def test_trust_list_requires_a_list():
    with pytest.raises(ValidationError):
        TrustListResponse.model_validate({})


@pytest.mark.parametrize("classes", [[], ["unknown-class"], "public"])
def test_approve_rejects_invalid_data_classes(approval_payload, classes):
    approval_payload["allowed_data_classes"] = classes

    with pytest.raises(ValidationError, match="allowed_data_classes"):
        TrustApproveRequest(**approval_payload)


def test_response_rejects_unknown_data_class(trust_payload):
    trust_payload["allowed_data_classes"] = ["unknown-class"]

    with pytest.raises(ValidationError, match="allowed_data_classes"):
        TrustResponse(**trust_payload)


@pytest.mark.parametrize(
    "expiry",
    [
        "not-a-date",
        "2099-01-01T12:00:00+08:99",
        "2099-01-01T12:00:00",
        datetime(2099, 1, 1),
        4102488000,
        "4102488000",
    ],
    ids=[
        "malformed", "invalid-offset", "naive-string", "naive-datetime",
        "integer-epoch", "string-epoch",
    ],
)
def test_approve_rejects_invalid_expiration(approval_payload, expiry):
    approval_payload["expires_at"] = expiry

    with pytest.raises(ValidationError, match="expires_at"):
        TrustApproveRequest(**approval_payload)


def test_approve_rejects_past_expiration(approval_payload):
    approval_payload["expires_at"] = datetime.now(timezone.utc) - timedelta(days=1)

    with pytest.raises(ValidationError, match="expires_at"):
        TrustApproveRequest(**approval_payload)


def test_response_accepts_past_expiration_and_rejects_naive_time(trust_payload):
    expiry = datetime.now(timezone.utc) - timedelta(days=1)
    trust_payload["expires_at"] = expiry

    assert TrustResponse(**trust_payload).expires_at == expiry

    trust_payload["expires_at"] = expiry.replace(tzinfo=None)
    with pytest.raises(ValidationError, match="expires_at"):
        TrustResponse(**trust_payload)


@pytest.mark.parametrize("version", [-1, 0.5, True, "0"])
def test_approve_rejects_invalid_expected_version(approval_payload, version):
    approval_payload["expected_version"] = version

    with pytest.raises(ValidationError, match="expected_version"):
        TrustApproveRequest(**approval_payload)


@pytest.mark.parametrize(
    "model", [TrustRejectRequest, TrustReviewRequest, TrustRevokeRequest],
)
def test_reason_and_version_requests_also_require_strict_version(model):
    with pytest.raises(ValidationError, match="expected_version"):
        model(reason="Manager decision", expected_version=False)


@pytest.mark.parametrize("reason", ["", "   \n\t", "r" * 201])
def test_reason_rejects_empty_or_too_long(reason):
    with pytest.raises(ValidationError, match="reason"):
        TrustRejectRequest(reason=reason, expected_version=0)


def test_reason_length_checked_after_trimming():
    explanation = "r" * 200

    request = TrustRevokeRequest(reason=f" {explanation} ", expected_version=0)

    assert request.reason == explanation


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("unknown", 1),
        ("approved_by", "spoofed"),
        ("trust_status", "trusted"),
        ("runtime", {}),
    ],
)
def test_approve_rejects_unknown_and_server_owned_fields(approval_payload, field, value):
    approval_payload[field] = value

    with pytest.raises(ValidationError, match=field):
        TrustApproveRequest(**approval_payload)


def test_response_models_reject_runtime_fields(trust_payload):
    trust_payload["runtime"] = {"status": "online"}

    with pytest.raises(ValidationError, match="runtime"):
        TrustResponse(**trust_payload)
    with pytest.raises(ValidationError, match="runtime"):
        TrustListResponse.model_validate([trust_payload])


def test_mapping_reads_trust_and_identity_without_runtime():
    node = ComputeNode(identity=NodeIdentity(
        node_id="worker-01",
        name="Test worker",
        node_type=NodeType.EDGE_WORKER,
        endpoint="https://worker.example.test",
    ))
    manager = TrustManager()
    now = datetime.now(timezone.utc)
    expiry = now + timedelta(days=1)
    node.trust = manager.approve(
        node.trust,
        approved_by="configured-admin",
        allowed_data_classes=[DataClassification.INTERNAL],
        expires_at=expiry,
        now=now,
    )

    approved = TrustResponse.from_node(node)

    assert approved.model_dump() == {
        "node_id": node.identity.node_id,
        "trust_status": TrustStatus.TRUSTED,
        "allowed_data_classes": [DataClassification.INTERNAL],
        "approved_by": "configured-admin",
        "expires_at": expiry,
        "version": 1,
    }
    node.runtime.status = RuntimeStatus.BUSY
    node.runtime.gpu_usage = 95
    assert TrustResponse.from_node(node) == approved

    node.trust = manager.revoke(
        node.trust, revoked_by="another-admin", reason="Access withdrawn", now=now,
    )
    revoked = TrustResponse.from_node(node)

    assert revoked.trust_status is TrustStatus.REVOKED
    assert revoked.approved_by == approved.approved_by
    assert revoked.expires_at == approved.expires_at
    assert revoked.allowed_data_classes == approved.allowed_data_classes
    assert revoked.version == 2
    assert node.runtime.status is RuntimeStatus.BUSY
