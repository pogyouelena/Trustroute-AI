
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

from backend.scheduler.engine import SchedulerEngine


NOW = datetime(
    2026, 12, 6, 10, 0,
    tzinfo=timezone.utc,
)


def make_node(
    node_id="worker-001",
    trust_status=TrustStatus.TRUSTED,
    runtime_status=RuntimeStatus.ONLINE,
    version=3,
):
    identity = NodeIdentity(
        node_id=node_id,
        name="Test Worker",
        node_type=NodeType.LOCAL_GPU,
        endpoint="http://127.0.0.1:9001",
        capabilities=["GPU", "LLM"],
    )

    trust = NodeTrust(
        status=trust_status,
        allowed_data_classes=[
            DataClassification.PUBLIC
        ],
        expires_at=NOW + timedelta(hours=1),
        version=version,
    )

    runtime = NodeRuntime(
        status=runtime_status,
    )

    return ComputeNode(
        identity=identity,
        trust=trust,
        runtime=runtime,
    )


def make_task():
    return TaskRequest(
        task_type=TaskType.LLM_INFERENCE,
        data_class=DataClassification.PUBLIC,
    )


@pytest.fixture
def engine():
    return SchedulerEngine()


def test_trusted_online_node_becomes_candidate(engine):
    node = make_node()

    result = engine.evaluate(
        [node],
        make_task(),
        now=NOW,
    )

    assert result.eligible_node_ids == ("worker-001",)
    assert result.rejected_node_ids == ()

    assert result.decisions[0].eligible is True
    assert result.decisions[0].reason_code == "eligible"


def test_busy_node_remains_candidate(engine):
    node = make_node(
        runtime_status=RuntimeStatus.BUSY
    )

    result = engine.evaluate(
        [node],
        make_task(),
        now=NOW,
    )

    assert result.eligible_node_ids == ("worker-001",)
    assert result.decisions[0].reason_code == "eligible_busy"


def test_pending_node_is_rejected_before_runtime_check(engine):
    node = make_node(
        trust_status=TrustStatus.PENDING
    )

    result = engine.evaluate(
        [node],
        make_task(),
        now=NOW,
    )

    decision = result.decisions[0]

    assert decision.eligible is False
    assert decision.reason_code == "trust_status_not_trusted"
    assert decision.runtime_reason_code is None


def test_offline_node_is_rejected_after_trust_check(engine):
    node = make_node(
        runtime_status=RuntimeStatus.OFFLINE
    )

    result = engine.evaluate(
        [node],
        make_task(),
        now=NOW,
    )

    decision = result.decisions[0]

    assert decision.eligible is False
    assert decision.trust_reason_code == "eligible"
    assert decision.runtime_reason_code == "runtime_status_offline"


def test_mixed_nodes_are_filtered_correctly(engine):
    nodes = [
        make_node("worker-001"),
        make_node(
            "worker-002",
            trust_status=TrustStatus.PENDING,
        ),
        make_node(
            "worker-003",
            runtime_status=RuntimeStatus.OFFLINE,
        ),
        make_node(
            "worker-004",
            runtime_status=RuntimeStatus.BUSY,
        ),
    ]

    result = engine.evaluate(
        nodes,
        make_task(),
        now=NOW,
    )

    assert result.eligible_node_ids == (
        "worker-001",
        "worker-004",
    )

    assert result.rejected_node_ids == (
        "worker-002",
        "worker-003",
    )


def test_trust_version_is_preserved_in_candidate(engine):
    node = make_node(version=7)

    result = engine.evaluate(
        [node],
        make_task(),
        now=NOW,
    )

    candidate = result.candidates[0]

    assert candidate.trust_version == 7
    assert candidate.node.trust.version == 7


def test_candidate_uses_detached_node_snapshot(engine):
    node = make_node(version=7)

    result = engine.evaluate(
        [node],
        make_task(),
        now=NOW,
    )

    candidate = result.candidates[0]

    assert candidate.node is not node

    node.trust.version = 8

    assert candidate.trust_version == 7
    assert candidate.node.trust.version == 7


def test_engine_does_not_modify_input_nodes(engine):
    nodes = [
        make_node("worker-001"),
        make_node(
            "worker-002",
            trust_status=TrustStatus.PENDING,
        ),
    ]

    original = [
        node.model_dump(mode="python")
        for node in nodes
    ]

    engine.evaluate(
        nodes,
        make_task(),
        now=NOW,
    )

    current = [
        node.model_dump(mode="python")
        for node in nodes
    ]

    assert current == original


def test_empty_node_list_returns_empty_result(engine):
    result = engine.evaluate(
        [],
        make_task(),
        now=NOW,
    )

    assert result.candidates == ()
    assert result.decisions == ()
    assert result.eligible_node_ids == ()


def test_naive_datetime_is_rejected_even_with_empty_nodes(engine):
    with pytest.raises(ValueError):
        engine.evaluate(
            [],
            make_task(),
            now=datetime(2026, 12, 6, 10, 0),
        )


def test_duplicate_node_ids_are_rejected(engine):
    nodes = [
        make_node("worker-001"),
        make_node("worker-001"),
    ]

    with pytest.raises(
        ValueError,
        match="Duplicate node ID",
    ):
        engine.evaluate(
            nodes,
            make_task(),
            now=NOW,
        )


def test_task_id_is_preserved(engine):
    task = make_task()

    result = engine.evaluate(
        [make_node()],
        task,
        now=NOW,
    )

    assert result.task_id == task.task_id
