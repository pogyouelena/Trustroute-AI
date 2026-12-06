
from datetime import datetime, timedelta, timezone

import pytest

from backend.models.identity import NodeIdentity, NodeType
from backend.models.node import ComputeNode
from backend.models.task import TaskRequest, TaskType
from backend.models.trust_state import (
    DataClassification,
    NodeTrust,
    TrustStatus,
)

from backend.scheduler.trust_filter import (
    evaluate_trust_eligibility,
    filter_trust_eligible_nodes,
)


NOW = datetime(2026, 12, 6, 10, 0, tzinfo=timezone.utc)


def make_node(
    *,
    status=TrustStatus.TRUSTED,
    expires_at=NOW + timedelta(hours=1),
    allowed_data_classes=None,
    version=3,
):
    identity = NodeIdentity(
        node_id="worker-001",
        name="Test Worker",
        node_type=NodeType.LOCAL_GPU,
        endpoint="http://127.0.0.1:9001",
        capabilities=["GPU", "LLM"],
    )

    trust = NodeTrust(
        status=status,
        allowed_data_classes=(
            allowed_data_classes
            if allowed_data_classes is not None
            else [DataClassification.PUBLIC]
        ),
        expires_at=expires_at,
        verified_by="test-admin" if status == TrustStatus.TRUSTED else None,
        version=version,
    )

    return ComputeNode(
        identity=identity,
        trust=trust,
    )


def make_task(data_class=DataClassification.PUBLIC):
    return TaskRequest(
        task_type=TaskType.LLM_INFERENCE,
        data_class=data_class,
    )


def test_trusted_node_is_eligible():
    node = make_node()
    task = make_task()

    result = evaluate_trust_eligibility(
        node, task, now=NOW
    )

    assert result.eligible is True
    assert result.reason_code == "eligible"
    assert result.node_id == "worker-001"
    assert result.trust_version == 3


@pytest.mark.parametrize(
    "status",
    [
        TrustStatus.PENDING,
        TrustStatus.UNTRUSTED,
        TrustStatus.REVOKED,
    ],
)
def test_non_trusted_node_is_rejected(status):
    node = make_node(status=status)

    result = evaluate_trust_eligibility(
        node, make_task(), now=NOW
    )

    assert result.eligible is False
    assert result.reason_code == "trust_status_not_trusted"


def test_missing_expiration_is_rejected():
    node = make_node(expires_at=None)

    result = evaluate_trust_eligibility(
        node, make_task(), now=NOW
    )

    assert result.eligible is False
    assert result.reason_code == "trust_expiration_missing"


def test_expired_trust_is_rejected():
    node = make_node(
        expires_at=NOW - timedelta(seconds=1)
    )

    result = evaluate_trust_eligibility(
        node, make_task(), now=NOW
    )

    assert result.eligible is False
    assert result.reason_code == "trust_expired"


def test_expiration_equal_to_now_is_rejected():
    node = make_node(expires_at=NOW)

    result = evaluate_trust_eligibility(
        node, make_task(), now=NOW
    )

    assert result.eligible is False
    assert result.reason_code == "trust_expired"


def test_naive_expiration_is_rejected():
    node = make_node(
        expires_at=datetime(2026, 12, 6, 11, 0)
    )

    result = evaluate_trust_eligibility(
        node, make_task(), now=NOW
    )

    assert result.eligible is False
    assert result.reason_code == "trust_expiration_invalid"


def test_naive_current_time_raises_error():
    node = make_node()

    with pytest.raises(ValueError):
        evaluate_trust_eligibility(
            node,
            make_task(),
            now=datetime(2026, 12, 6, 10, 0),
        )


def test_unauthorized_data_classification_is_rejected():
    node = make_node(
        allowed_data_classes=[DataClassification.PUBLIC]
    )

    task = make_task(DataClassification.CONFIDENTIAL)

    result = evaluate_trust_eligibility(
        node, task, now=NOW
    )

    assert result.eligible is False
    assert result.reason_code == "data_class_not_authorized"


def test_authorized_data_classification_is_allowed():
    node = make_node(
        allowed_data_classes=[
            DataClassification.PUBLIC,
            DataClassification.INTERNAL,
        ]
    )

    task = make_task(DataClassification.INTERNAL)

    result = evaluate_trust_eligibility(
        node, task, now=NOW
    )

    assert result.eligible is True


def test_timezone_offset_expiration_is_supported():
    expiry = datetime(
        2026, 12, 6, 20, 0,
        tzinfo=timezone(timedelta(hours=9)),
    )

    node = make_node(expires_at=expiry)

    result = evaluate_trust_eligibility(
        node, make_task(), now=NOW
    )

    assert result.eligible is True


def test_filter_returns_only_eligible_nodes():
    trusted = make_node()
    pending = make_node(status=TrustStatus.PENDING)
    expired = make_node(
        expires_at=NOW - timedelta(hours=1)
    )

    result = filter_trust_eligible_nodes(
        [trusted, pending, expired],
        make_task(),
        now=NOW,
    )

    assert len(result) == 1
    assert result[0].trust.status == TrustStatus.TRUSTED


def test_filter_preserves_input_order():
    first = make_node()
    second = make_node()
    second.identity.node_id = "worker-002"

    result = filter_trust_eligible_nodes(
        [first, second],
        make_task(),
        now=NOW,
    )

    assert [node.identity.node_id for node in result] == [
        "worker-001",
        "worker-002",
    ]


def test_filter_does_not_modify_node():
    node = make_node()
    original = node.model_dump(mode="python")

    filter_trust_eligible_nodes(
        [node],
        make_task(),
        now=NOW,
    )

    assert node.model_dump(mode="python") == original


def test_filter_rejects_naive_current_time():
    with pytest.raises(ValueError):
        filter_trust_eligible_nodes(
            [],
            make_task(),
            now=datetime(2026, 12, 6, 10, 0),
        )
