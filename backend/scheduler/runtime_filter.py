
from collections.abc import Iterable
from dataclasses import dataclass
from math import isfinite

from backend.models.node import ComputeNode
from backend.models.runtime_state import RuntimeStatus
from backend.models.task import TaskRequest


@dataclass(frozen=True)
class RuntimeDecision:
    """Immutable result of a runtime eligibility check."""

    node_id: str
    eligible: bool
    reason_code: str
    runtime_status: RuntimeStatus


def evaluate_runtime_eligibility(
    node: ComputeNode,
    task: TaskRequest,
) -> RuntimeDecision:
    """
    Determine whether a node has sufficient runtime resources
    to execute a task.

    This function does not modify the node, task, or registry.
    """

    runtime = node.runtime

    def deny(reason_code: str) -> RuntimeDecision:
        return RuntimeDecision(
            node_id=node.identity.node_id,
            eligible=False,
            reason_code=reason_code,
            runtime_status=runtime.status,
        )

    # 1. Check runtime status.
    if runtime.status not in {
        RuntimeStatus.ONLINE,
        RuntimeStatus.BUSY,
    }:
        return deny(f"runtime_status_{runtime.status.value}")

    # 2. Check required capabilities.
    required_capabilities = set()

    for capability in task.required_capabilities:
        if not isinstance(capability, str) or not capability.strip():
            return deny("invalid_required_capability")

        required_capabilities.add(capability.strip().lower())

    available_capabilities = {
        capability.strip().lower()
        for capability in node.identity.capabilities
        if isinstance(capability, str) and capability.strip()
    }

    if not required_capabilities.issubset(available_capabilities):
        return deny("required_capability_missing")

    # 3. Determine whether GPU resources are required.
    gpu_required = (
        task.requires_gpu
        or task.min_gpu_memory_gb is not None
    )

    if gpu_required:

        # GPU monitoring must be available.
        if runtime.gpu_metrics_available is not True:
            return deny("gpu_metrics_unavailable")

        # Required GPU metrics must be present.
        if (
            runtime.gpu_usage is None
            or runtime.gpu_memory_total_mib is None
            or runtime.gpu_memory_used_mib is None
        ):
            return deny("gpu_metrics_incomplete")

        total = runtime.gpu_memory_total_mib
        used = runtime.gpu_memory_used_mib
        usage = runtime.gpu_usage

        # Validate resource consistency.
        if (
            not isfinite(total)
            or not isfinite(used)
            or not isfinite(usage)
            or total <= 0
            or used < 0
            or used > total
            or usage < 0
            or usage > 100
        ):
            return deny("gpu_metrics_invalid")

        # Calculate available GPU memory in GiB.
        available_memory_gib = (total - used) / 1024.0

        minimum_memory_gib = task.min_gpu_memory_gb or 0.0

        if (
            not isfinite(minimum_memory_gib)
            or minimum_memory_gib < 0
        ):
            return deny("invalid_gpu_memory_requirement")

        if available_memory_gib < minimum_memory_gib:
            return deny("insufficient_gpu_memory")

    # 4. Check latency requirements.
    if task.max_latency_ms is not None:

        latency_limit = task.max_latency_ms

        if (
            not isfinite(latency_limit)
            or latency_limit < 0
        ):
            return deny("invalid_latency_requirement")

        observed_latency = runtime.latency_ms

        if observed_latency is None:
            return deny("latency_metrics_unavailable")

        if (
            not isfinite(observed_latency)
            or observed_latency < 0
        ):
            return deny("latency_metrics_invalid")

        if observed_latency > latency_limit:
            return deny("latency_requirement_not_met")

    # 5. All runtime requirements passed.
    reason_code = (
        "eligible_busy"
        if runtime.status == RuntimeStatus.BUSY
        else "eligible"
    )

    return RuntimeDecision(
        node_id=node.identity.node_id,
        eligible=True,
        reason_code=reason_code,
        runtime_status=runtime.status,
    )


def filter_runtime_eligible_nodes(
    nodes: Iterable[ComputeNode],
    task: TaskRequest,
) -> list[ComputeNode]:
    """
    Return nodes satisfying runtime requirements.

    The input nodes are not modified.
    """

    return [
        node
        for node in nodes
        if evaluate_runtime_eligibility(node, task).eligible
    ]
