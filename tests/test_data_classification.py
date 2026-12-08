"""Focused tests for Stage 4.3 data classification and data authorization."""

import json

from datetime import datetime, timedelta, timezone

import pytest
from pydantic import ValidationError

from backend.models.identity import NodeIdentity, NodeType
from backend.models.node import ComputeNode
from backend.models.runtime_state import NodeRuntime, RuntimeStatus
from backend.models.task import TaskRequest, TaskType
from backend.models.task_api import TaskSubmitRequest
from backend.models.trust_api import TrustApproveRequest
from backend.models.trust_state import (
    DATA_CLASS_LEVELS,
    DataClassification,
    NodeTrust,
    TrustStatus,
    data_class_rank,
    most_restrictive_data_class,
)
from backend.security.classifier import (
    MAX_SCAN_DEPTH,
    MAX_SCAN_NODES,
    ClassificationLimitExceeded,
    classify_task_data,
)
from backend.security.policy import PolicyReason, can_access_data
from backend.scheduler.engine import SchedulerEngine
from backend.scheduler.trust_filter import evaluate_trust_eligibility
from backend.tasks.registry import TaskRegistry
from backend.tasks.service import TaskService
from backend.tasks.task_queue import TaskQueue


NOW = datetime(2026, 12, 8, 10, 0, tzinfo=timezone.utc)
PUBLIC = DataClassification.PUBLIC
INTERNAL = DataClassification.INTERNAL
CONFIDENTIAL = DataClassification.CONFIDENTIAL
RESTRICTED = DataClassification.RESTRICTED


def make_trust(
    *,
    status=TrustStatus.TRUSTED,
    allowed=(PUBLIC,),
    expires_at=NOW + timedelta(hours=1),
    version=2,
):
    return NodeTrust(
        status=status,
        allowed_data_classes=list(allowed),
        expires_at=expires_at,
        verified_by="admin" if status is TrustStatus.TRUSTED else None,
        version=version,
    )


def make_node(
    *,
    node_id="worker-a",
    trust=None,
    runtime_status=RuntimeStatus.ONLINE,
    capabilities=("classification",),
):
    return ComputeNode(
        identity=NodeIdentity(
            node_id=node_id,
            name="Test Worker",
            node_type=NodeType.EDGE_WORKER,
            endpoint="http://127.0.0.1:9201",
            capabilities=list(capabilities),
        ),
        trust=make_trust() if trust is None else trust,
        runtime=NodeRuntime(
            status=runtime_status,
            cpu_usage=10,
            memory_usage=20,
        ),
    )


def make_service():
    return TaskService(TaskRegistry(), TaskQueue())


# ======================================
# Canonical classification model
# ======================================


def test_four_canonical_levels_serialize_lowercase():
    assert [level.value for level in DATA_CLASS_LEVELS] == [
        "public", "internal", "confidential", "restricted",
    ]
    assert DataClassification("confidential") is CONFIDENTIAL
    assert json.dumps(CONFIDENTIAL) == '"confidential"'
    assert list(DataClassification) == list(DATA_CLASS_LEVELS)


def test_sensitivity_ranking_and_most_restrictive_helper():
    assert [data_class_rank(level) for level in DATA_CLASS_LEVELS] == [
        0, 1, 2, 3,
    ]
    assert most_restrictive_data_class(PUBLIC, RESTRICTED, INTERNAL) is (
        RESTRICTED
    )
    assert most_restrictive_data_class() is PUBLIC
    with pytest.raises(ValueError):
        data_class_rank("restricted")
    with pytest.raises(ValueError):
        most_restrictive_data_class(PUBLIC, "restricted")


def test_unknown_classification_is_rejected_not_downgraded_to_public():
    with pytest.raises(ValidationError):
        TaskRequest(task_type=TaskType.CLASSIFICATION, data_class="top-secret")

    with pytest.raises(ValidationError):
        TaskSubmitRequest(
            task_type="classification",
            payload={"schema_version": 1, "text": "hello"},
            data_class="top-secret",
        )

    with pytest.raises(ValidationError):
        NodeTrust(allowed_data_classes=["top-secret"])

    with pytest.raises(ValidationError):
        TrustApproveRequest(
            expected_version=0,
            allowed_data_classes=["top-secret"],
            expires_at=datetime.now(timezone.utc) + timedelta(hours=1),
            reason="test approval",
        )


def test_trust_authorization_supports_multiple_levels_but_not_implicit_grants():
    trust = make_trust(allowed=(INTERNAL, CONFIDENTIAL))

    assert trust.allowed_data_classes == [INTERNAL, CONFIDENTIAL]
    assert can_access_data(trust, INTERNAL, now=NOW).allowed is True
    assert can_access_data(trust, CONFIDENTIAL, now=NOW).allowed is True
    assert can_access_data(trust, PUBLIC, now=NOW).allowed is False
    assert can_access_data(trust, RESTRICTED, now=NOW).allowed is False


# ======================================
# Deterministic classification
# ======================================


def test_benign_structured_metadata_stays_public():
    result = classify_task_data(
        {"schema_version": 1, "text": "The service is excellent."},
    )

    assert result.data_class is PUBLIC
    assert result.metadata_data_class is PUBLIC
    assert result.matched_fields == ()
    assert result.metadata_only is True


@pytest.mark.parametrize(
    "payload",
    [
        pytest.param({"password": "hunter2"}, id="password"),
        pytest.param({"api_key": "api-key-value-123"}, id="api-key-snake"),
        pytest.param({"apiKey": "api-key-camel-value-123"}, id="api-key-camel"),
        pytest.param({"credit_card": "4111-0000-0000-1111"}, id="credit-card"),
        pytest.param({"ssn": "000-00-0000"}, id="ssn"),
        pytest.param({"private_key": "private-key-value-123"}, id="private-key"),
        pytest.param(
            {"access_token": "access-token-value-123"},
            id="access-token",
        ),
    ],
)
def test_restricted_field_names_raise_the_classification(payload):
    result = classify_task_data(payload, PUBLIC)

    assert result.data_class is RESTRICTED
    assert result.metadata_data_class is RESTRICTED
    assert result.reason_code == "structured_metadata_raised"
    assert result.matched_fields
    assert all(value not in repr(result) for value in payload.values())


@pytest.mark.parametrize(
    "payload",
    [
        pytest.param({"email": "a@b.example"}, id="email"),
        pytest.param({"phone_number": "123"}, id="phone"),
        pytest.param({"user_id": "u-1"}, id="user-id"),
        pytest.param({"date_of_birth": "1990-01-01"}, id="dob"),
    ],
)
def test_confidential_field_names_raise_the_classification(payload):
    result = classify_task_data(payload, PUBLIC)

    assert result.data_class is CONFIDENTIAL
    assert result.metadata_data_class is CONFIDENTIAL


def test_internal_field_names_raise_the_classification():
    result = classify_task_data({"internal_notes": "x"}, PUBLIC)

    assert result.data_class is INTERNAL
    assert result.metadata_data_class is INTERNAL


def test_most_sensitive_matched_field_wins():
    result = classify_task_data(
        {"email": "a@b.example", "password": "hunter2"},
    )

    assert result.data_class is RESTRICTED
    assert set(result.matched_fields) == {"email", "password"}


def test_nested_structured_paths_are_reported_without_values():
    result = classify_task_data(
        {"records": [{"contact": {"email": "a@b.example"}}]},
    )

    assert result.data_class is CONFIDENTIAL
    assert result.matched_fields == ("records[0].contact.email",)
    assert "a@b.example" not in repr(result)


def test_free_text_content_is_not_inspected():
    result = classify_task_data(
        {"text": "password=hunter2 api_key=secret ssn=000"},
    )

    assert result.data_class is PUBLIC
    assert result.matched_fields == ()
    assert result.metadata_only is True


def test_declared_higher_classification_is_preserved():
    result = classify_task_data({"text": "hello"}, RESTRICTED)

    assert result.data_class is RESTRICTED
    assert result.declared_data_class is RESTRICTED
    assert result.metadata_data_class is PUBLIC
    assert result.reason_code == "declared_classification"


def test_declared_lower_classification_cannot_downgrade_metadata():
    result = classify_task_data({"password": "hunter2"}, INTERNAL)

    assert result.data_class is RESTRICTED
    assert result.declared_data_class is INTERNAL
    assert result.metadata_data_class is RESTRICTED


def test_invalid_declared_classification_is_rejected():
    with pytest.raises(ValueError):
        classify_task_data({"text": "hello"}, "restricted")


def test_classification_is_deterministic_and_ignores_non_containers():
    payload = {"items": [1, 2], "nested": {"email": "a@b.example"}}

    first = classify_task_data(payload, PUBLIC)
    second = classify_task_data(payload, PUBLIC)

    assert first == second
    assert classify_task_data(None).data_class is PUBLIC
    assert classify_task_data("free text password").data_class is PUBLIC


def _nested_payload(inner, depth):
    payload = inner
    for _ in range(depth):
        payload = {"nested": payload}
    return payload


def test_depth_at_limit_is_fully_scanned():
    payload = _nested_payload(
        {"password": "sensitive-value-at-depth-limit"},
        MAX_SCAN_DEPTH,
    )

    result = classify_task_data(payload)

    assert result.data_class is RESTRICTED
    assert result.reason_code == "structured_metadata_raised"


def test_depth_at_limit_with_benign_data_is_classified_normally():
    payload = _nested_payload({"text": "hello"}, MAX_SCAN_DEPTH)

    assert classify_task_data(payload).data_class is PUBLIC


def test_depth_beyond_limit_is_rejected_without_partial_result():
    payload = _nested_payload(
        {"password": "sensitive-value-beyond-depth"},
        MAX_SCAN_DEPTH + 1,
    )

    with pytest.raises(ClassificationLimitExceeded) as error:
        classify_task_data(payload)

    assert error.value.reason_code == "classification_scan_limit_exceeded"
    assert error.value.limit_name == "depth"
    assert "sensitive-value-beyond-depth" not in str(error.value)
    assert "password" not in str(error.value)


def test_sensitive_field_in_an_over_limit_structure_is_rejected():
    payload = _nested_payload({"ssn": "sensitive-over-limit-ssn"}, 40)

    with pytest.raises(ClassificationLimitExceeded):
        classify_task_data(payload)


def test_empty_container_beyond_depth_limit_is_not_rejected():
    payload = _nested_payload({}, MAX_SCAN_DEPTH + 1)

    result = classify_task_data(payload)

    assert result.data_class is PUBLIC
    assert result.matched_fields == ()


def test_node_count_at_limit_is_fully_scanned():
    # Root list plus MAX_SCAN_NODES - 1 empty child dicts == exact node limit.
    payload = [{} for _ in range(MAX_SCAN_NODES - 1)]

    result = classify_task_data(payload)

    assert result.data_class is PUBLIC


def test_node_count_beyond_limit_is_rejected():
    payload = [{} for _ in range(MAX_SCAN_NODES)]

    with pytest.raises(ClassificationLimitExceeded) as error:
        classify_task_data(payload)

    assert error.value.reason_code == "classification_scan_limit_exceeded"
    assert error.value.limit_name == "nodes"


def test_partial_sensitive_match_followed_by_limit_is_rejected():
    payload = {
        "password": "sensitive-partial-marker",
        "items": [{} for _ in range(MAX_SCAN_NODES)],
    }

    with pytest.raises(ClassificationLimitExceeded) as error:
        classify_task_data(payload)

    assert error.value.limit_name == "nodes"
    assert "sensitive-partial-marker" not in str(error.value)
    assert "password" not in str(error.value)


# ======================================
# Permission policy
# ======================================


def test_trusted_node_with_matching_authorization_is_allowed():
    trust = make_trust(allowed=(PUBLIC, INTERNAL), version=7)

    decision = can_access_data(trust, INTERNAL, now=NOW)

    assert decision.allowed is True
    assert decision.reason == "allowed"
    assert decision.reason is PolicyReason.ALLOWED
    assert decision.task_data_class is INTERNAL
    assert decision.trust_version == 7
    assert decision.allowed_data_classes == (PUBLIC, INTERNAL)
    assert decision.expires_at == trust.expires_at


def test_trusted_node_without_matching_authorization_is_denied():
    decision = can_access_data(
        make_trust(allowed=(PUBLIC,)), RESTRICTED, now=NOW,
    )

    assert decision.allowed is False
    assert decision.reason is PolicyReason.DATA_CLASS_NOT_AUTHORIZED


@pytest.mark.parametrize(
    "status",
    [TrustStatus.PENDING, TrustStatus.UNTRUSTED, TrustStatus.REVOKED],
)
def test_non_trusted_status_is_denied(status):
    decision = can_access_data(
        make_trust(status=status, allowed=(RESTRICTED,)),
        RESTRICTED,
        now=NOW,
    )

    assert decision.allowed is False
    assert decision.reason is PolicyReason.TRUST_STATUS_NOT_TRUSTED


def test_missing_or_expired_trust_is_denied():
    missing = can_access_data(make_trust(expires_at=None), PUBLIC, now=NOW)
    expired = can_access_data(
        make_trust(expires_at=NOW - timedelta(seconds=1)), PUBLIC, now=NOW,
    )
    boundary = can_access_data(make_trust(expires_at=NOW), PUBLIC, now=NOW)
    naive = can_access_data(
        make_trust(expires_at=datetime(2026, 12, 8, 11, 0)),
        PUBLIC,
        now=NOW,
    )

    assert missing.reason is PolicyReason.TRUST_EXPIRATION_MISSING
    assert expired.reason is PolicyReason.TRUST_EXPIRED
    assert boundary.reason is PolicyReason.TRUST_EXPIRED
    assert naive.reason is PolicyReason.TRUST_EXPIRATION_INVALID


def test_naive_policy_clock_is_rejected():
    with pytest.raises(ValueError):
        can_access_data(
            make_trust(),
            PUBLIC,
            now=datetime(2026, 12, 8, 10, 0),
        )


def test_unknown_task_classification_is_denied_never_authorized():
    trust = make_trust(allowed=(RESTRICTED,))

    for unknown in ("restricted", "top-secret", None, 3):
        decision = can_access_data(trust, unknown, now=NOW)
        assert decision.allowed is False
        assert decision.reason is PolicyReason.UNKNOWN_DATA_CLASS
        assert decision.task_data_class is None


def test_missing_or_invalid_authorization_is_denied():
    empty = can_access_data(make_trust(allowed=()), PUBLIC, now=NOW)

    invalid_trust = NodeTrust.model_construct(
        status=TrustStatus.TRUSTED,
        allowed_data_classes=["public"],
        expires_at=NOW + timedelta(hours=1),
        version=1,
    )
    invalid = can_access_data(invalid_trust, PUBLIC, now=NOW)

    assert empty.reason is PolicyReason.DATA_CLASS_NOT_AUTHORIZED
    assert invalid.reason is PolicyReason.AUTHORIZATION_INVALID


def test_invalid_trust_object_is_denied():
    decision = can_access_data({"status": "trusted"}, PUBLIC, now=NOW)

    assert decision.allowed is False
    assert decision.reason is PolicyReason.TRUST_STATE_INVALID


def test_policy_is_side_effect_free():
    trust = make_trust(allowed=(PUBLIC,))
    before = trust.model_dump(mode="python")

    can_access_data(trust, PUBLIC, now=NOW)
    can_access_data(trust, RESTRICTED, now=NOW)

    assert trust.model_dump(mode="python") == before


# ======================================
# Task lifecycle and assignment integration
# ======================================


def test_task_service_applies_metadata_classification_but_keeps_declared_floor():
    service = make_service()

    raised = service.submit_task(TaskRequest(
        task_type=TaskType.CLASSIFICATION,
        data_class=PUBLIC,
        payload={"schema_version": 1, "text": "hello", "password": "x"},
    ))
    preserved = service.submit_task(TaskRequest(
        task_type=TaskType.CLASSIFICATION,
        data_class=CONFIDENTIAL,
        payload={"schema_version": 1, "text": "hello"},
    ))

    assert raised.request.data_class is RESTRICTED
    assert service.get_task(raised.task_id).request.data_class is RESTRICTED
    assert preserved.request.data_class is CONFIDENTIAL


def test_task_service_does_not_mutate_the_caller_request():
    service = make_service()
    request = TaskRequest(
        task_type=TaskType.CLASSIFICATION,
        data_class=PUBLIC,
        payload={"password": "x"},
    )

    submitted = service.submit_task(request)

    assert submitted.request.data_class is RESTRICTED
    assert request.data_class is PUBLIC


def test_task_service_rejects_unsafe_payload_before_creating_a_task():
    service = make_service()
    payload = _nested_payload(
        {"password": "sensitive-task-service-marker"},
        MAX_SCAN_DEPTH + 1,
    )

    with pytest.raises(ClassificationLimitExceeded):
        service.submit_task(TaskRequest(
            task_type=TaskType.CLASSIFICATION,
            data_class=PUBLIC,
            payload=payload,
        ))

    assert service.list_tasks() == []
    assert service.claim_next_task() is None


def test_scheduler_denies_assignment_without_matching_data_authorization():
    service = make_service()
    task = service.submit_task(TaskRequest(
        task_type=TaskType.CLASSIFICATION,
        data_class=RESTRICTED,
        payload={"schema_version": 1, "text": "hello"},
    ))
    public_only = make_node(trust=make_trust(allowed=(PUBLIC,)))
    authorized = make_node(
        node_id="worker-b",
        trust=make_trust(allowed=(PUBLIC, RESTRICTED)),
    )

    denied = SchedulerEngine().evaluate([public_only], task.request, now=NOW)
    allowed = SchedulerEngine().evaluate([authorized], task.request, now=NOW)

    assert denied.eligible_node_ids == ()
    assert denied.decisions[0].reason_code == "data_class_not_authorized"
    assert allowed.eligible_node_ids == ("worker-b",)


def test_runtime_offline_does_not_revoke_trust_data_authorization():
    trust = make_trust(allowed=(RESTRICTED,))
    node = make_node(
        trust=trust,
        runtime_status=RuntimeStatus.OFFLINE,
    )
    task = TaskRequest(
        task_type=TaskType.CLASSIFICATION,
        data_class=RESTRICTED,
        payload={"schema_version": 1, "text": "hello"},
    )

    trust_decision = evaluate_trust_eligibility(node, task, now=NOW)
    scheduler_decision = SchedulerEngine().evaluate([node], task, now=NOW)
    policy_decision = can_access_data(node.trust, RESTRICTED, now=NOW)

    assert trust_decision.eligible is True
    assert scheduler_decision.eligible_node_ids == ()
    assert scheduler_decision.decisions[0].reason_code == "runtime_status_offline"
    assert policy_decision.allowed is True
    assert node.trust.model_dump(mode="python") == trust.model_dump(mode="python")


def test_revoked_trust_is_denied_even_when_runtime_is_online():
    node = make_node(
        trust=make_trust(status=TrustStatus.REVOKED, allowed=(PUBLIC,)),
        runtime_status=RuntimeStatus.ONLINE,
    )
    task = TaskRequest(
        task_type=TaskType.CLASSIFICATION,
        data_class=PUBLIC,
        payload={"schema_version": 1, "text": "hello"},
    )

    decision = SchedulerEngine().evaluate([node], task, now=NOW)

    assert decision.eligible_node_ids == ()
    assert decision.decisions[0].reason_code == "trust_status_not_trusted"
