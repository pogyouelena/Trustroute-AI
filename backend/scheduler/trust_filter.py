
from dataclasses import dataclass
from datetime import datetime, timezone
from collections.abc import Iterable

from backend.models.node import ComputeNode
from backend.models.task import TaskRequest
from backend.security.policy import can_access_data


@dataclass(frozen=True)
class TrustDecision:
    """Immutable result of a node trust eligibility check."""

    node_id: str
    eligible: bool
    reason_code: str
    trust_version: int


def _to_utc(value: datetime) -> datetime | None:
    """Convert an aware datetime to UTC, rejecting invalid timestamps."""

    if not isinstance(value, datetime):
        return None

    try:
        if value.tzinfo is None or value.utcoffset() is None:
            return None

        return value.astimezone(timezone.utc)

    except (OverflowError, ValueError):
        return None


def evaluate_trust_eligibility(
    node: ComputeNode,
    task: TaskRequest,
    *,
    now: datetime | None = None,
) -> TrustDecision:
    """
    Determine whether a node is authorized to execute a task.

    Trust state and data authorization are evaluated by the shared policy
    module. This function does not modify the node, task, or registry.
    """

    current_time = now if now is not None else datetime.now(timezone.utc)

    decision = can_access_data(
        node.trust,
        task.data_class,
        now=current_time,
    )

    return TrustDecision(
        node_id=node.identity.node_id,
        eligible=decision.allowed,
        reason_code="eligible" if decision.allowed else decision.reason.value,
        trust_version=node.trust.version,
    )


def filter_trust_eligible_nodes(
    nodes: Iterable[ComputeNode],
    task: TaskRequest,
    *,
    now: datetime | None = None,
) -> list[ComputeNode]:
    """
    Return nodes authorized for the specified task.

    The input nodes are not modified.
    """

    current_time = now if now is not None else datetime.now(timezone.utc)

    if _to_utc(current_time) is None:
        raise ValueError("now must be timezone-aware")

    return [
        node
        for node in nodes
        if evaluate_trust_eligibility(
            node,
            task,
            now=current_time,
        ).eligible
    ]
