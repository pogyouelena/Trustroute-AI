
from dataclasses import dataclass
from datetime import datetime, timezone
from collections.abc import Iterable

from backend.models.node import ComputeNode
from backend.models.task import TaskRequest
from backend.models.trust_state import TrustStatus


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

    This function does not modify the node, task, or registry.
    """

    trust = node.trust

    def deny(reason_code: str) -> TrustDecision:
        return TrustDecision(
            node_id=node.identity.node_id,
            eligible=False,
            reason_code=reason_code,
            trust_version=trust.version,
        )

    # 1. Check trust status.
    if trust.status != TrustStatus.TRUSTED:
        return deny("trust_status_not_trusted")

    # 2. Check whether an expiration time exists.
    if trust.expires_at is None:
        return deny("trust_expiration_missing")

    # 3. Validate current time.
    current_time = now if now is not None else datetime.now(timezone.utc)
    current_utc = _to_utc(current_time)

    if current_utc is None:
        raise ValueError("now must be timezone-aware")

    # 4. Validate expiration timestamp.
    expiry_utc = _to_utc(trust.expires_at)

    if expiry_utc is None:
        return deny("trust_expiration_invalid")

    if expiry_utc <= current_utc:
        return deny("trust_expired")

    # 5. Check data classification authorization.
    if task.data_class not in trust.allowed_data_classes:
        return deny("data_class_not_authorized")

    # 6. All trust requirements passed.
    return TrustDecision(
        node_id=node.identity.node_id,
        eligible=True,
        reason_code="eligible",
        trust_version=trust.version,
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
