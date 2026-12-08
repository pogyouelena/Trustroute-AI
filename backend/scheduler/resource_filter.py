"""Deterministic resource-capacity eligibility checks for Stage 4.5.

This module never inspects Worker IDs or NodeTypes. It uses the actual
Runtime snapshot metrics and Controller-side resource reservations.
"""

from dataclasses import dataclass
from math import isfinite

from backend.models.node import ComputeNode
from backend.models.runtime_state import NodeRuntime
from backend.models.task import TaskRequest


REASON_RESOURCE_ELIGIBLE = "resource_eligible"
REASON_GPU_METRICS_UNAVAILABLE = "gpu_metrics_unavailable"
REASON_GPU_METRICS_INVALID = "gpu_metrics_invalid"
REASON_GPU_MEMORY_RESERVED = "gpu_memory_reserved"
REASON_INVALID_RESOURCE_RESERVATION = "invalid_resource_reservation"
REASON_RESOURCE_RESERVATION_MISSING = "resource_reservation_missing"


@dataclass(frozen=True)
class ResourceDecision:
    """Immutable result of a resource-capacity check."""

    node_id: str
    eligible: bool
    reason_code: str
    required_gpu_memory_gb: float
    available_gpu_memory_gb: float | None
    reserved_gpu_memory_gb: float


def gpu_resources_required(task: TaskRequest) -> bool:
    """Whether a task needs GPU resources at all."""

    return bool(task.requires_gpu or task.min_gpu_memory_gb is not None)


def required_gpu_memory_gb(task: TaskRequest) -> float:
    """Return the explicit GPU memory footprint a task needs to reserve."""

    required = task.min_gpu_memory_gb or 0.0

    if not isfinite(required) or required < 0:
        raise ValueError("Invalid GPU memory requirement")

    return float(required)


def available_gpu_memory_gib(runtime: NodeRuntime) -> float | None:
    """Return currently available GPU memory from actual metrics, if valid."""

    if runtime.gpu_metrics_available is not True:
        return None

    total = runtime.gpu_memory_total_mib
    used = runtime.gpu_memory_used_mib

    if (
        total is None
        or used is None
        or not isfinite(total)
        or not isfinite(used)
        or total <= 0
        or used < 0
        or used > total
    ):
        return None

    return max(0.0, (total - used) / 1024.0)


def evaluate_gpu_capacity(
    node: ComputeNode,
    task: TaskRequest,
    *,
    reserved_gpu_memory_gb: float = 0.0,
) -> ResourceDecision:
    """Check GPU memory availability after Controller-side reservations.

    Missing or invalid metrics and invalid reservation values fail closed.
    Non-GPU tasks are always resource-eligible.
    """

    try:
        required = required_gpu_memory_gb(task)
    except ValueError:
        return ResourceDecision(
            node_id=node.identity.node_id,
            eligible=False,
            reason_code="invalid_gpu_memory_requirement",
            required_gpu_memory_gb=0.0,
            available_gpu_memory_gb=None,
            reserved_gpu_memory_gb=0.0,
        )

    if not gpu_resources_required(task):
        return ResourceDecision(
            node_id=node.identity.node_id,
            eligible=True,
            reason_code=REASON_RESOURCE_ELIGIBLE,
            required_gpu_memory_gb=0.0,
            available_gpu_memory_gb=available_gpu_memory_gib(node.runtime),
            reserved_gpu_memory_gb=0.0,
        )

    if (
        not isfinite(reserved_gpu_memory_gb)
        or reserved_gpu_memory_gb < 0
    ):
        return ResourceDecision(
            node_id=node.identity.node_id,
            eligible=False,
            reason_code=REASON_INVALID_RESOURCE_RESERVATION,
            required_gpu_memory_gb=required,
            available_gpu_memory_gb=None,
            reserved_gpu_memory_gb=reserved_gpu_memory_gb,
        )

    available = available_gpu_memory_gib(node.runtime)

    if node.runtime.gpu_metrics_available is not True:
        return ResourceDecision(
            node_id=node.identity.node_id,
            eligible=False,
            reason_code=REASON_GPU_METRICS_UNAVAILABLE,
            required_gpu_memory_gb=required,
            available_gpu_memory_gb=None,
            reserved_gpu_memory_gb=reserved_gpu_memory_gb,
        )

    if available is None:
        return ResourceDecision(
            node_id=node.identity.node_id,
            eligible=False,
            reason_code=REASON_GPU_METRICS_INVALID,
            required_gpu_memory_gb=required,
            available_gpu_memory_gb=None,
            reserved_gpu_memory_gb=reserved_gpu_memory_gb,
        )

    remaining = max(0.0, available - reserved_gpu_memory_gb)

    if required > remaining:
        return ResourceDecision(
            node_id=node.identity.node_id,
            eligible=False,
            reason_code=REASON_GPU_MEMORY_RESERVED,
            required_gpu_memory_gb=required,
            available_gpu_memory_gb=available,
            reserved_gpu_memory_gb=reserved_gpu_memory_gb,
        )

    return ResourceDecision(
        node_id=node.identity.node_id,
        eligible=True,
        reason_code=REASON_RESOURCE_ELIGIBLE,
        required_gpu_memory_gb=required,
        available_gpu_memory_gb=available,
        reserved_gpu_memory_gb=reserved_gpu_memory_gb,
    )
