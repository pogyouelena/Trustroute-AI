import json
from datetime import datetime, timezone
from enum import Enum
from hashlib import sha256
from typing import Annotated, Literal, Self
from uuid import UUID, uuid4

from pydantic import (
    AfterValidator,
    AwareDatetime,
    BaseModel,
    BeforeValidator,
    ConfigDict,
    Field,
    JsonValue,
    StringConstraints,
    field_validator,
    model_validator,
)

from backend.models.task import TaskRequest, TaskStatus


def _require_explicit_timezone(value: object) -> object:
    # Numeric Unix timestamps accepted by Pydantic have no explicit timezone.
    if isinstance(value, datetime):
        return value
    if isinstance(value, str) and len(value) > 10 and value[10] in "Tt ":
        return value
    raise ValueError("Expected a datetime with an explicit timezone")


def _as_utc(value: datetime) -> datetime:
    return value.astimezone(timezone.utc)


_Timestamp = Annotated[
    AwareDatetime,
    BeforeValidator(_require_explicit_timezone),
    AfterValidator(_as_utc),
]
_Version = Annotated[int, Field(strict=True, ge=0)]
_Identifier = Annotated[str, StringConstraints(strict=True, min_length=1)]
_Digest = Annotated[str, StringConstraints(strict=True, pattern=r"^[0-9a-f]{64}$")]
_ErrorCode = Annotated[
    str,
    StringConstraints(strict=True, strip_whitespace=True, min_length=1, max_length=100),
]


class AttemptStatus(str, Enum):
    OFFERED = "offered"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"
    EXPIRED = "expired"


class _ExecutionModel(BaseModel):
    model_config = ConfigDict(
        extra="forbid",
        frozen=True,
        hide_input_in_errors=True,
        allow_inf_nan=False,
    )


class _AttemptIdentity(_ExecutionModel):
    attempt_id: UUID
    task_id: _Identifier
    worker_id: _Identifier
    controller_epoch: UUID


class _AttemptAssignment(_AttemptIdentity):
    selected_trust_version: _Version
    expires_at: _Timestamp


class ExecutionAttempt(_AttemptAssignment):
    """Controller-owned lifecycle and assignment for one execution attempt."""

    attempt_id: UUID = Field(default_factory=uuid4)
    status: AttemptStatus = AttemptStatus.OFFERED
    created_at: _Timestamp
    started_at: _Timestamp | None = None
    finished_at: _Timestamp | None = None
    result_digest: _Digest | None = None

    def with_updates(self, **changes: object) -> Self:
        """Build a replacement after validating the complete new snapshot."""
        data = self.model_dump(mode="python")
        data.update(changes)
        return type(self).model_validate(data)

    @model_validator(mode="after")
    def validate_lifecycle(self) -> Self:
        if self.expires_at <= self.created_at:
            raise ValueError("Attempt expiry must be after creation")
        if self.started_at is not None and not (
            self.created_at <= self.started_at < self.expires_at
        ):
            raise ValueError("Attempt start must be between creation and expiry")

        result_accepted = self.status in {AttemptStatus.COMPLETED, AttemptStatus.FAILED}
        terminal = self.status not in {AttemptStatus.OFFERED, AttemptStatus.RUNNING}
        if terminal != (self.finished_at is not None):
            raise ValueError("Only terminal attempts require a finish timestamp")
        if result_accepted != (self.result_digest is not None):
            raise ValueError("Only completed or failed results require a digest")
        if self.status is AttemptStatus.OFFERED and self.started_at is not None:
            raise ValueError("Offered attempts cannot have a start timestamp")
        if (self.status is AttemptStatus.RUNNING or result_accepted) and self.started_at is None:
            raise ValueError("Running and result-accepted attempts require a start timestamp")

        if self.finished_at is not None:
            if self.finished_at < (self.started_at or self.created_at):
                raise ValueError("Attempt finish cannot precede creation or start")
            if result_accepted and self.finished_at >= self.expires_at:
                raise ValueError("Results must be accepted before attempt expiry")
            if self.status is AttemptStatus.EXPIRED and self.finished_at < self.expires_at:
                raise ValueError("Expired attempts must finish at or after expiry")
        return self


class ExecutionOffer(_AttemptAssignment):
    """Assignment metadata available before the start grant."""

    @classmethod
    def from_attempt(cls, attempt: ExecutionAttempt) -> Self:
        return cls(
            attempt_id=attempt.attempt_id,
            task_id=attempt.task_id,
            worker_id=attempt.worker_id,
            controller_epoch=attempt.controller_epoch,
            selected_trust_version=attempt.selected_trust_version,
            expires_at=attempt.expires_at,
        )


class ExecutionRequest(_ExecutionModel):
    """An authorized task snapshot with its execution assignment."""

    offer: ExecutionOffer
    request: TaskRequest = Field(repr=False)

    @field_validator("request")
    @classmethod
    def snapshot_request(cls, request: TaskRequest) -> TaskRequest:
        return request.model_copy(deep=True)

    @model_validator(mode="after")
    def validate_task_id(self) -> Self:
        if self.request.task_id != self.offer.task_id:
            raise ValueError("Execution request and offer must reference the same task")
        return self


class ExecutionResponse(_ExecutionModel):
    """Untrusted result content. Worker identity is checked by the caller."""

    attempt_id: UUID
    task_id: _Identifier
    controller_epoch: UUID
    success: bool = Field(strict=True)
    output: JsonValue = Field(default=None, repr=False)
    latency_ms: float | None = Field(default=None, ge=0, strict=True)
    error_code: _ErrorCode | None = Field(default=None, repr=False)
    error_message: str | None = Field(default=None, repr=False)

    @model_validator(mode="after")
    def validate_result(self) -> Self:
        if self.success and (self.error_code is not None or self.error_message is not None):
            raise ValueError("Successful results cannot include errors")
        if not self.success and (self.error_code is None or self.output is not None):
            raise ValueError("Failed results require an error code and cannot include output")
        return self

    def result_digest(self) -> str:
        """Hash the canonical JSON representation for idempotency checks."""
        canonical = json.dumps(
            self.model_dump(mode="json"),
            allow_nan=False,
            sort_keys=True,
            separators=(",", ":"),
        )
        return sha256(canonical.encode("utf-8")).hexdigest()


class ResultReceipt(_AttemptIdentity):
    """Evidence that the Controller accepted one result for this attempt."""

    status: Literal[TaskStatus.COMPLETED, TaskStatus.FAILED]
    task_version: _Version
    result_digest: _Digest
    accepted_at: _Timestamp
