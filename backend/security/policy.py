"""Deterministic, side-effect-free data authorization policy.

Classification and authorization are separate responsibilities:

* ``DataClassification`` describes how sensitive a task's data is.
* ``NodeTrust.allowed_data_classes`` lists exactly which levels a trusted
  Worker may access.

This module answers one question without modifying trust, runtime, task, or
registry state:

    can_access_data(node_trust, task_data_class) -> PolicyDecision

Trust eligibility (status + expiration) is evaluated before data
authorization. Runtime availability is intentionally not an input: Runtime
state can neither grant nor revoke data authorization.
"""

from dataclasses import dataclass
from datetime import datetime, timezone
from enum import Enum

from backend.models.trust_state import (
    DataClassification,
    NodeTrust,
    TrustStatus,
)


class PolicyReason(str, Enum):
    """Stable machine-readable permission reason codes."""

    ALLOWED = "allowed"
    TRUST_STATE_INVALID = "trust_state_invalid"
    TRUST_STATUS_NOT_TRUSTED = "trust_status_not_trusted"
    TRUST_EXPIRATION_MISSING = "trust_expiration_missing"
    TRUST_EXPIRATION_INVALID = "trust_expiration_invalid"
    TRUST_EXPIRED = "trust_expired"
    DATA_CLASS_NOT_AUTHORIZED = "data_class_not_authorized"
    AUTHORIZATION_INVALID = "authorization_invalid"
    UNKNOWN_DATA_CLASS = "unknown_data_class"


@dataclass(frozen=True)
class PolicyDecision:
    """Immutable result of a data authorization check."""

    allowed: bool
    reason: PolicyReason
    task_data_class: DataClassification | None
    trust_status: TrustStatus | None
    trust_version: int | None
    allowed_data_classes: tuple[DataClassification, ...]
    expires_at: datetime | None


def _to_utc(value) -> datetime | None:
    """Convert an aware datetime to UTC, rejecting invalid timestamps."""

    if not isinstance(value, datetime):
        return None

    try:
        if value.tzinfo is None or value.utcoffset() is None:
            return None

        return value.astimezone(timezone.utc)

    except (OverflowError, ValueError):
        return None


def _decision(
    *,
    allowed: bool,
    reason: PolicyReason,
    node_trust,
    task_data_class,
) -> PolicyDecision:

    if isinstance(node_trust, NodeTrust):
        trust_status = node_trust.status
        trust_version = node_trust.version
        raw_classes = node_trust.allowed_data_classes
        expires_at = node_trust.expires_at
        allowed_classes = (
            tuple(raw_classes)
            if isinstance(raw_classes, (list, tuple))
            and all(
                type(value) is DataClassification
                for value in raw_classes
            )
            else ()
        )
    else:
        trust_status = None
        trust_version = None
        expires_at = None
        allowed_classes = ()

    valid_task_class = (
        task_data_class
        if type(task_data_class) is DataClassification
        else None
    )

    return PolicyDecision(
        allowed=allowed,
        reason=reason,
        task_data_class=valid_task_class,
        trust_status=trust_status,
        trust_version=trust_version,
        allowed_data_classes=allowed_classes,
        expires_at=expires_at,
    )


def can_access_data(
    node_trust,
    task_data_class,
    *,
    now: datetime | None = None,
) -> PolicyDecision:
    """Decide whether a Worker's current trust authorizes one data level.

    The check order is stable and matches the existing trust eligibility
    lifecycle: trust status, expiration presence, time validity, expiration,
    then explicit data-class authorization. The input models are only read.
    """

    # 1. Unknown/invalid task classification is never authorized.
    if type(task_data_class) is not DataClassification:
        return _decision(
            allowed=False,
            reason=PolicyReason.UNKNOWN_DATA_CLASS,
            node_trust=node_trust,
            task_data_class=task_data_class,
        )

    # 2. An invalid trust object is denied rather than treated as trusted.
    if not isinstance(node_trust, NodeTrust):
        return _decision(
            allowed=False,
            reason=PolicyReason.TRUST_STATE_INVALID,
            node_trust=node_trust,
            task_data_class=task_data_class,
        )

    # 3. Only an explicitly trusted node is eligible.
    if node_trust.status is not TrustStatus.TRUSTED:
        return _decision(
            allowed=False,
            reason=PolicyReason.TRUST_STATUS_NOT_TRUSTED,
            node_trust=node_trust,
            task_data_class=task_data_class,
        )

    # 4. Trust must carry an explicit, valid expiration.
    if node_trust.expires_at is None:
        return _decision(
            allowed=False,
            reason=PolicyReason.TRUST_EXPIRATION_MISSING,
            node_trust=node_trust,
            task_data_class=task_data_class,
        )

    current_time = now if now is not None else datetime.now(timezone.utc)
    current_utc = _to_utc(current_time)
    if current_utc is None:
        raise ValueError("now must be timezone-aware")

    expiry_utc = _to_utc(node_trust.expires_at)
    if expiry_utc is None:
        return _decision(
            allowed=False,
            reason=PolicyReason.TRUST_EXPIRATION_INVALID,
            node_trust=node_trust,
            task_data_class=task_data_class,
        )

    if expiry_utc <= current_utc:
        return _decision(
            allowed=False,
            reason=PolicyReason.TRUST_EXPIRED,
            node_trust=node_trust,
            task_data_class=task_data_class,
        )

    # 5. Authorization must be present, valid, and explicitly cover the level.
    raw_classes = node_trust.allowed_data_classes
    if not isinstance(raw_classes, (list, tuple)):
        return _decision(
            allowed=False,
            reason=PolicyReason.AUTHORIZATION_INVALID,
            node_trust=node_trust,
            task_data_class=task_data_class,
        )

    if not all(
        type(value) is DataClassification for value in raw_classes
    ):
        return _decision(
            allowed=False,
            reason=PolicyReason.AUTHORIZATION_INVALID,
            node_trust=node_trust,
            task_data_class=task_data_class,
        )

    if task_data_class not in raw_classes:
        return _decision(
            allowed=False,
            reason=PolicyReason.DATA_CLASS_NOT_AUTHORIZED,
            node_trust=node_trust,
            task_data_class=task_data_class,
        )

    return _decision(
        allowed=True,
        reason=PolicyReason.ALLOWED,
        node_trust=node_trust,
        task_data_class=task_data_class,
    )
