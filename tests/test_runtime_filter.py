import pytest

from backend.models.identity import NodeIdentity, NodeType
from backend.models.node import ComputeNode
from backend.models.runtime_state import NodeRuntime, RuntimeStatus
from backend.models.task import TaskRequest, TaskType
from backend.models.identity import NodeIdentity, NodeType
from backend.models.node import ComputeNode
from backend.models.runtime_state import NodeRuntime, RuntimeStatus
from backend.models.task import TaskRequest, TaskType

from backend.scheduler.runtime_filter import (
    evaluate_runtime_eligibility,
    filter_runtime_eligible_nodes,
)


def make_node(
    node_id="worker-001",
    status=RuntimeStatus.ONLINE,
    capabilities=None,
    gpu_available=True,
    gpu_usage=25.0,
    gpu_total=8192.0,
    gpu_used=1024.0,
    latency=20.0,
):
    identity = NodeIdentity(
        node_id=node_id,
        name="Test Worker",
        node_type=NodeType.LOCAL_GPU,
        endpoint="http://127.0.0.1:9001",
        capabilities=capabilities or ["GPU", "LLM", "Embedding"],
    )

    runtime = NodeRuntime(
        status=status,
        cpu_usage=20.0,
        memory_usage=40.0,
        gpu_metrics_available=gpu_available,
        gpu_usage=gpu_usage,
        gpu_memory_total_mib=gpu_total,
        gpu_memory_used_mib=gpu_used,
        latency_ms=latency,
    )

    return ComputeNode(
        identity=identity,
        runtime=runtime,
    )


def make_task(**kwargs):
    return TaskRequest(
        task_type=TaskType.LLM_INFERENCE,
        **kwargs,
    )


def test_online_node_is_eligible():
    node = make_node()

    result = evaluate_runtime_eligibility(
        node, make_task()
    )

    assert result.eligible is True
    assert result.reason_code == "eligible"


def test_busy_node_is_eligible():
    node = make_node(status=RuntimeStatus.BUSY)

    result = evaluate_runtime_eligibility(
        node, make_task()
    )

    assert result.eligible is True
    assert result.reason_code == "eligible_busy"


@pytest.mark.parametrize(
    "status",
    [
        RuntimeStatus.DEGRADED,
        RuntimeStatus.OFFLINE,
        RuntimeStatus.MAINTENANCE,
    ],
)
def test_unavailable_runtime_status_is_rejected(status):
    node = make_node(status=status)

    result = evaluate_runtime_eligibility(
        node, make_task()
    )

    assert result.eligible is False
    assert result.reason_code == f"runtime_status_{status.value}"


def test_required_capabilities_are_case_insensitive():
    node = make_node()

    task = make_task(
        required_capabilities=["gpu", "llm"]
    )

    result = evaluate_runtime_eligibility(node, task)

    assert result.eligible is True


def test_missing_capability_is_rejected():
    node = make_node(capabilities=["GPU"])

    task = make_task(
        required_capabilities=["LLM"]
    )

    result = evaluate_runtime_eligibility(node, task)

    assert result.eligible is False
    assert result.reason_code == "required_capability_missing"


def test_blank_required_capability_is_rejected():
    node = make_node()

    task = make_task(
        required_capabilities=[" "]
    )

    result = evaluate_runtime_eligibility(node, task)

    assert result.eligible is False
    assert result.reason_code == "invalid_required_capability"


def test_non_gpu_task_does_not_require_gpu_metrics():
    node = make_node(gpu_available=False)

    task = make_task(requires_gpu=False)

    result = evaluate_runtime_eligibility(node, task)

    assert result.eligible is True


def test_gpu_task_requires_available_metrics():
    node = make_node(gpu_available=False)

    task = make_task(requires_gpu=True)

    result = evaluate_runtime_eligibility(node, task)

    assert result.eligible is False
    assert result.reason_code == "gpu_metrics_unavailable"


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("gpu_usage", None),
        ("gpu_memory_total_mib", None),
        ("gpu_memory_used_mib", None),
    ],
)
def test_incomplete_gpu_metrics_are_rejected(field, value):
    node = make_node()
    setattr(node.runtime, field, value)

    result = evaluate_runtime_eligibility(
        node, make_task(requires_gpu=True)
    )

    assert result.eligible is False
    assert result.reason_code == "gpu_metrics_incomplete"


def test_inconsistent_gpu_memory_is_rejected():
    node = make_node(
        gpu_total=4096,
        gpu_used=8192,
    )

    result = evaluate_runtime_eligibility(
        node, make_task(requires_gpu=True)
    )

    assert result.eligible is False
    assert result.reason_code == "gpu_metrics_invalid"


def test_sufficient_gpu_memory_is_accepted():
    node = make_node(
        gpu_total=8192,
        gpu_used=1024,
    )

    task = make_task(
        requires_gpu=True,
        min_gpu_memory_gb=7.0,
    )

    result = evaluate_runtime_eligibility(node, task)

    assert result.eligible is True


def test_insufficient_gpu_memory_is_rejected():
    node = make_node(
        gpu_total=8192,
        gpu_used=1024,
    )

    task = make_task(
        requires_gpu=True,
        min_gpu_memory_gb=7.1,
    )

    result = evaluate_runtime_eligibility(node, task)

    assert result.eligible is False
    assert result.reason_code == "insufficient_gpu_memory"


def test_minimum_memory_implies_gpu_requirement():
    node = make_node(gpu_available=False)

    task = make_task(
        min_gpu_memory_gb=2.0,
        requires_gpu=False,
    )

    result = evaluate_runtime_eligibility(node, task)

    assert result.eligible is False
    assert result.reason_code == "gpu_metrics_unavailable"


def test_latency_within_limit_is_accepted():
    node = make_node(latency=30.0)

    task = make_task(max_latency_ms=50.0)

    result = evaluate_runtime_eligibility(node, task)

    assert result.eligible is True


def test_latency_exceeding_limit_is_rejected():
    node = make_node(latency=80.0)

    task = make_task(max_latency_ms=50.0)

    result = evaluate_runtime_eligibility(node, task)

    assert result.eligible is False
    assert result.reason_code == "latency_requirement_not_met"


def test_missing_latency_is_rejected_when_required():
    node = make_node(latency=None)

    task = make_task(max_latency_ms=50.0)

    result = evaluate_runtime_eligibility(node, task)

    assert result.eligible is False
    assert result.reason_code == "latency_metrics_unavailable"


def test_missing_latency_is_allowed_without_requirement():
    node = make_node(latency=None)

    result = evaluate_runtime_eligibility(
        node, make_task()
    )

    assert result.eligible is True


def test_filter_returns_only_eligible_nodes():
    online = make_node(node_id="worker-001")
    busy = make_node(
        node_id="worker-002",
        status=RuntimeStatus.BUSY,
    )
    offline = make_node(
        node_id="worker-003",
        status=RuntimeStatus.OFFLINE,
    )

    result = filter_runtime_eligible_nodes(
        [online, busy, offline],
        make_task(),
    )

    assert [
        node.identity.node_id for node in result
    ] == ["worker-001", "worker-002"]


def test_filter_does_not_modify_nodes():
    node = make_node()

    original = node.model_dump(mode="python")

    filter_runtime_eligible_nodes(
        [node],
        make_task(requires_gpu=True),
    )

    assert node.model_dump(mode="python") == original
