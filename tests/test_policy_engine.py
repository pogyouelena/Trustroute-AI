"""Focused tests for the Stage 4.4 unified Policy Engine and enforcement."""

from dataclasses import replace
from datetime import datetime, timedelta, timezone

import pytest

from backend.models.identity import NodeIdentity, NodeType
from backend.models.node import ComputeNode
from backend.models.runtime_state import NodeRuntime, RuntimeStatus
from backend.models.task import TaskRequest, TaskType
from backend.models.trust_state import (
    DataClassification,
    NodeTrust,
    TrustStatus,
)

from backend.security.policy_engine import (
    CAPABILITY_SATISFIED,
    CONTEXT_VALID,
    DATA_CLASS_AUTHORIZED,
    POLICY_ALLOWED,
    POLICY_CONTEXT_INVALID,
    POLICY_VERSION,
    PolicyContext,
    PolicyEngine,
)
from backend.scheduler.engine import SchedulerEngine


NOW = datetime(2026, 12, 8, 10, 0, tzinfo=timezone.utc)
PUBLIC = DataClassification.PUBLIC
INTERNAL = DataClassification.INTERNAL


def make_trust(
    *,
    status=TrustStatus.TRUSTED,
    allowed=(PUBLIC,),
    expires_at=NOW + timedelta(hours=1),
    version=3,
):
    return NodeTrust(
        status=status,
        allowed_data_classes=list(allowed),
        expires_at=expires_at,
        verified_by="policy-admin" if status is TrustStatus.TRUSTED else None,
        version=version,
    )


def make_node(
    *,
    node_id="worker-001",
    trust=None,
    runtime_status=RuntimeStatus.ONLINE,
    capabilities=("classification",),
):
    return ComputeNode(
        identity=NodeIdentity(
            node_id=node_id,
            name="Policy Test Worker",
            node_type=NodeType.EDGE_WORKER,
            endpoint="http://127.0.0.1:9301",
            capabilities=list(capabilities),
        ),
        trust=make_trust() if trust is None else trust,
        runtime=NodeRuntime(
            status=runtime_status,
            cpu_usage=10,
            memory_usage=20,
        ),
    )


def make_task(
    *,
    task_type=TaskType.CLASSIFICATION,
    data_class=PUBLIC,
    required_capabilities=("classification",),
):
    return TaskRequest(
        task_type=task_type,
        data_class=data_class,
        required_capabilities=list(required_capabilities),
    )


def make_context(*, node=None, task=None, evaluated_at=NOW):
    return PolicyContext.from_task_and_node(
        task if task is not None else make_task(),
        node if node is not None else make_node(),
        evaluated_at=evaluated_at,
    )


def evaluate(*, node=None, task=None, evaluated_at=NOW):
    engine = PolicyEngine()
    return engine.evaluate(
        make_context(node=node, task=task, evaluated_at=evaluated_at)
    )


# ======================================
# ALLOW / context
# ======================================


def test_trusted_authorized_online_worker_is_allowed():
    evaluation = evaluate()

    assert evaluation.allowed is True
    assert evaluation.reason_code == POLICY_ALLOWED
    assert evaluation.policy_version == POLICY_VERSION
    assert evaluation.evaluated_at == NOW
    assert [check.check for check in evaluation.checks] == [
        "context", "trust", "data", "runtime", "capability",
    ]
    assert all(check.allowed for check in evaluation.checks)
    assert evaluation.check("context").reason_code == CONTEXT_VALID
    assert evaluation.check("trust").reason_code == "eligible"
    assert evaluation.check("data").reason_code == DATA_CLASS_AUTHORIZED
    assert evaluation.check("capability").reason_code == CAPABILITY_SATISFIED


def test_context_excludes_payload_and_secrets():
    context = make_context()
    field_names = set(context.__dataclass_fields__)

    assert "payload" not in field_names
    assert "secret" not in field_names
    assert "api_key" not in field_names


# ======================================
# Trust policy
# ======================================


@pytest.mark.parametrize(
    "status",
    [TrustStatus.PENDING, TrustStatus.UNTRUSTED, TrustStatus.REVOKED],
)
def test_non_trusted_worker_is_denied(status):
    evaluation = evaluate(node=make_node(trust=make_trust(status=status)))

    assert evaluation.allowed is False
    assert evaluation.reason_code == "trust_status_not_trusted"
    assert evaluation.check("trust").allowed is False
    assert evaluation.check("runtime") is None


def test_expired_or_missing_expiration_trust_is_denied():
    expired = evaluate(
        node=make_node(trust=make_trust(
            expires_at=NOW - timedelta(seconds=1),
        ))
    )
    missing = evaluate(
        node=make_node(trust=make_trust(expires_at=None))
    )
    invalid = evaluate(
        node=make_node(trust=make_trust(
            expires_at=datetime(2026, 12, 8, 11, 0),
        ))
    )

    assert expired.reason_code == "trust_expired"
    assert missing.reason_code == "trust_expiration_missing"
    assert invalid.reason_code == "trust_expiration_invalid"


def test_invalid_trust_snapshot_fails_closed():
    context = make_context()
    evaluation = PolicyEngine().evaluate(
        replace(context, trust={"status": "trusted"})
    )

    assert evaluation.allowed is False
    assert evaluation.reason_code == "trust_state_invalid"


# ======================================
# Data policy
# ======================================


def test_unauthorized_data_classification_is_denied():
    evaluation = evaluate(
        node=make_node(trust=make_trust(allowed=(PUBLIC,))),
        task=make_task(data_class=INTERNAL),
    )

    assert evaluation.allowed is False
    assert evaluation.reason_code == "data_class_not_authorized"
    assert evaluation.check("trust").allowed is True
    assert evaluation.check("data").allowed is False
    assert evaluation.check("runtime") is None


def test_unknown_data_classification_is_denied():
    context = make_context()
    evaluation = PolicyEngine().evaluate(
        replace(context, data_class="top-secret")
    )

    assert evaluation.allowed is False
    assert evaluation.reason_code == "unknown_data_class"


# ======================================
# Runtime and capability policy
# ======================================


def test_offline_worker_is_denied_by_runtime_policy():
    evaluation = evaluate(
        node=make_node(runtime_status=RuntimeStatus.OFFLINE)
    )

    assert evaluation.allowed is False
    assert evaluation.reason_code == "runtime_status_offline"
    assert evaluation.check("trust").allowed is True
    assert evaluation.check("runtime").allowed is False
    assert evaluation.check("capability") is None


def test_missing_required_capability_is_denied():
    evaluation = evaluate(
        node=make_node(capabilities=("classification",)),
        task=make_task(
            task_type=TaskType.EMBEDDING,
            required_capabilities=("embedding",),
        ),
    )

    assert evaluation.allowed is False
    assert evaluation.reason_code == "required_capability_missing"
    assert evaluation.check("capability").allowed is False


def test_invalid_required_capability_declaration_is_denied():
    evaluation = evaluate(task=make_task(required_capabilities=("",)))

    assert evaluation.allowed is False
    assert evaluation.reason_code == "invalid_required_capability"


# ======================================
# Context validity and side effects
# ======================================


def test_invalid_policy_context_is_denied():
    naive = evaluate(evaluated_at=datetime(2026, 12, 8, 10, 0))
    malformed = PolicyEngine().evaluate(
        replace(make_context(), runtime="not-a-runtime")
    )
    not_context = PolicyEngine().evaluate(object())

    for evaluation in (naive, malformed, not_context):
        assert evaluation.allowed is False
        assert evaluation.reason_code == POLICY_CONTEXT_INVALID
        assert evaluation.check("context").allowed is False


def test_policy_evaluation_does_not_mutate_trust_or_runtime():
    node = make_node()
    before = node.model_dump(mode="python")
    context = make_context(node=node)

    PolicyEngine().evaluate(context)

    assert node.model_dump(mode="python") == before


def test_context_snapshots_are_detached_from_live_state():
    node = make_node()
    context = make_context(node=node)

    node.trust.version = 99
    node.runtime.status = RuntimeStatus.OFFLINE

    assert context.trust.version == 3
    assert context.runtime.status is RuntimeStatus.ONLINE
    assert PolicyEngine().evaluate(context).allowed is True


def test_evaluation_is_deterministic():
    context = make_context()

    first = PolicyEngine().evaluate(context)
    second = PolicyEngine().evaluate(context)

    assert first == second
    assert first.reason_code == POLICY_ALLOWED


# ======================================
# Scheduler integration
# ======================================


def test_scheduler_selects_only_policy_allowed_worker():
    authorized_node = make_node(
        node_id="worker-authorized",
        trust=make_trust(allowed=(PUBLIC, INTERNAL)),
    )
    unauthorized_node = make_node(
        node_id="worker-unauthorized",
        trust=make_trust(allowed=(PUBLIC,)),
    )
    internal_task = make_task(data_class=INTERNAL)

    result = SchedulerEngine().evaluate(
        [authorized_node, unauthorized_node],
        internal_task,
        now=NOW,
    )

    assert result.eligible_node_ids == ("worker-authorized",)
    assert result.rejected_node_ids == ("worker-unauthorized",)
    assert result.decisions[0].eligible is True
    assert result.decisions[1].reason_code == "data_class_not_authorized"


def test_scheduler_denies_offline_and_capability_mismatched_workers():
    offline = make_node(
        node_id="worker-offline",
        runtime_status=RuntimeStatus.OFFLINE,
    )
    wrong_capability = make_node(
        node_id="worker-caps",
        capabilities=("classification",),
    )
    task = make_task(
        task_type=TaskType.EMBEDDING,
        required_capabilities=("embedding",),
    )

    result = SchedulerEngine().evaluate(
        [offline, wrong_capability], task, now=NOW,
    )

    assert result.eligible_node_ids == ()
    assert result.decisions[0].reason_code == "runtime_status_offline"
    assert result.decisions[0].trust_reason_code == "eligible"
    assert result.decisions[1].reason_code == "required_capability_missing"
    assert result.decisions[1].trust_reason_code == "eligible"


def test_scheduler_keeps_existing_reason_codes_for_allowed_worker():
    node = make_node()

    result = SchedulerEngine().evaluate(
        [node], make_task(), now=NOW,
    )

    assert result.eligible_node_ids == ("worker-001",)
    decision = result.decisions[0]
    assert decision.reason_code == "eligible"
    assert decision.trust_reason_code == "eligible"
    assert decision.runtime_reason_code == "eligible"
