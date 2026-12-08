from datetime import datetime, timedelta, timezone
from enum import Enum
from typing import Annotated, Self
from uuid import UUID, uuid4

from pydantic import (
    UUID4,
    AwareDatetime,
    BaseModel,
    ConfigDict,
    Field,
    StringConstraints,
    field_validator,
    model_validator,
)

from backend.models.trust_state import TrustStatus


class AuditActorType(str, Enum):
    ADMIN = "admin"
    SYSTEM = "system"
    ANONYMOUS = "anonymous"


class AuditAction(str, Enum):
    TRUST_LIST = "trust.list"
    TRUST_GET = "trust.get"
    TRUST_APPROVE = "trust.approve"
    TRUST_REJECT = "trust.reject"
    TRUST_REQUEST_REVIEW = "trust.request_review"
    TRUST_REVOKE = "trust.revoke"
    ADMIN_SUCCESS = "auth.admin_success"
    ADMIN_FAILURE = "auth.admin_failure"
    TRUST_VERSION_CONFLICT = "trust.version_conflict"
    TRUST_TRANSITION_FAILURE = "trust.transition_failure"
    RECOVERY_DRAIN_CONFIRM = "recovery.drain_confirm"
    RECOVERY_COMPLETE = "recovery.complete"
    TASK_CANCEL = "task.cancel"


class AuditOutcome(str, Enum):
    SUCCESS = "SUCCESS"
    FAILURE = "FAILURE"


class AuditReason(str, Enum):
    VERIFICATION_PASSED = "verification_passed"
    VERIFICATION_FAILED = "verification_failed"
    RE_REVIEW_REQUESTED = "re_review_requested"
    POLICY_VIOLATION = "policy_violation"
    ACCESS_WITHDRAWN = "access_withdrawn"
    SYSTEM_POLICY = "system_policy"
    ADMINISTRATIVE_DECISION = "administrative_decision"


class AuditErrorCode(str, Enum):
    INVALID_ADMIN_CREDENTIALS = "invalid_admin_credentials"
    NODE_NOT_FOUND = "node_not_found"
    VERSION_CONFLICT = "version_conflict"
    INVALID_TRUST_TRANSITION = "invalid_trust_transition"
    INVALID_TRUST_CONFIGURATION = "invalid_trust_configuration"
    INTERNAL_ERROR = "internal_error"
    RECOVERY_EPOCH_MISMATCH = "recovery_epoch_mismatch"
    RECOVERY_NOT_ISOLATED = "recovery_not_isolated"
    RECOVERY_ACTIVE_EXECUTION = "recovery_active_execution"
    RECOVERY_ADMISSION_INACTIVE = "recovery_admission_inactive"
    TASK_NOT_FOUND = "task_not_found"
    TASK_CANCELLATION_CONFLICT = "task_cancellation_conflict"


AuditActorID = Annotated[
    str,
    StringConstraints(
        strict=True, min_length=1, max_length=200, pattern=r"^[\w.@-]+(?: [\w.@-]+)*$",
    ),
]
_NodeID = Annotated[
    str, StringConstraints(strict=True, pattern=r"^[A-Za-z0-9][A-Za-z0-9._-]{2,63}$")
]
_TrustVersion = Annotated[int, Field(strict=True, ge=0)]


class AuditEvent(BaseModel):
    """Server-generated event. Admin IDs must come from verified server identity."""

    model_config = ConfigDict(
        extra="forbid", frozen=True, hide_input_in_errors=True, revalidate_instances="always",
    )

    event_id: UUID4 = Field(default_factory=uuid4)
    timestamp: AwareDatetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    actor_id: AuditActorID | None = None
    actor_type: AuditActorType
    action: AuditAction
    attempted_action: AuditAction | None = None
    node_id: _NodeID | None = None
    previous_status: TrustStatus | None = None
    new_status: TrustStatus | None = None
    previous_version: _TrustVersion | None = None
    new_version: _TrustVersion | None = None
    reason: AuditReason | None = None
    outcome: AuditOutcome
    error_code: AuditErrorCode | None = None
    request_id: UUID | None = None

    @field_validator("timestamp", mode="before")
    @classmethod
    def _parse_timestamp(cls, value: object) -> datetime:
        if isinstance(value, datetime):
            return value
        if isinstance(value, str):
            try:
                return datetime.fromisoformat(value)
            except ValueError:
                raise ValueError("Audit timestamp must be a UTC datetime") from None
        raise ValueError("Audit timestamp must be a UTC datetime")

    @field_validator("timestamp")
    @classmethod
    def _require_utc(cls, value: datetime) -> datetime:
        if value.utcoffset() != timedelta(0):
            raise ValueError("Audit timestamp must use UTC")
        return value.astimezone(timezone.utc)

    @model_validator(mode="after")
    def _check_event(self) -> Self:
        anonymous = self.actor_type is AuditActorType.ANONYMOUS
        failed = self.outcome is AuditOutcome.FAILURE
        if anonymous != (self.actor_id is None):
            raise ValueError("Only anonymous events omit actor_id")
        if failed != (self.error_code is not None):
            raise ValueError("Only failed events require an error_code")

        if self.action is AuditAction.ADMIN_SUCCESS:
            if self.actor_type is not AuditActorType.ADMIN or failed:
                raise ValueError("Admin authentication success requires a verified admin")
        elif self.action is AuditAction.ADMIN_FAILURE:
            if not anonymous or not failed:
                raise ValueError("Admin authentication failure requires an anonymous actor")
        elif anonymous:
            raise ValueError("Trust events require an identified actor")
        elif self.action in {
            AuditAction.RECOVERY_DRAIN_CONFIRM,
            AuditAction.TASK_CANCEL,
        } and self.actor_type is not AuditActorType.ADMIN:
            raise ValueError("Administrative management events require an admin actor")
        elif (
            self.action is AuditAction.RECOVERY_DRAIN_CONFIRM
            and not failed
            and self.node_id is None
        ):
            raise ValueError("Successful drain confirmation requires node_id")
        elif self.action is AuditAction.RECOVERY_COMPLETE:
            if self.actor_type is not AuditActorType.SYSTEM or failed:
                raise ValueError(
                    "Controller recovery completion requires a successful system actor"
                )
        elif (
            not failed
            and self.action not in {
                AuditAction.TRUST_LIST,
                AuditAction.TASK_CANCEL,
                AuditAction.RECOVERY_COMPLETE,
            }
            and self.node_id is None
        ):
            raise ValueError("Successful node-specific trust events require node_id")

        if self.action in (
            AuditAction.TRUST_VERSION_CONFLICT, AuditAction.TRUST_TRANSITION_FAILURE,
        ) and not failed:
            raise ValueError("Trust conflicts and transition failures require a failure outcome")
        return self
