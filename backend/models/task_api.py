"""Request and response models for the authenticated Controller task API."""

from typing import Annotated

from pydantic import (
    AwareDatetime,
    BaseModel,
    ConfigDict,
    Field,
    JsonValue,
    StringConstraints,
)

from backend.models.execution import ExecutionAttempt, ResultReceipt
from backend.models.result import TaskResult
from backend.models.task import TaskStatus, TaskType
from backend.models.task_record import TaskRecord
from backend.models.trust_state import DataClassification


SUPPORTED_TASK_TYPES = frozenset({
    TaskType.CLASSIFICATION,
    TaskType.EMBEDDING,
    TaskType.LLM_INFERENCE,
})

MANDATORY_CAPABILITIES: dict[TaskType, tuple[str, ...]] = {
    TaskType.CLASSIFICATION: ("classification",),
    TaskType.EMBEDDING: ("embedding", "gpu_compute"),
    TaskType.LLM_INFERENCE: ("llm_generation", "cloud_llm"),
}

MAX_CAPABILITIES = 16

_Capability = Annotated[
    str,
    StringConstraints(
        strict=True,
        min_length=1,
        max_length=64,
        pattern=r"^[a-z0-9]+(?:[._-][a-z0-9]+)*$",
    ),
]


class TaskSubmitRequest(BaseModel):
    """One authenticated task submission; server owns task_id and timestamps."""

    model_config = ConfigDict(extra="forbid", hide_input_in_errors=True)

    task_type: TaskType
    payload: dict[str, JsonValue]
    data_class: DataClassification = DataClassification.PUBLIC
    required_capabilities: list[_Capability] | None = None
    priority: int = Field(default=5, ge=1, le=10, strict=True)
    requires_gpu: bool = Field(default=False, strict=True)
    min_gpu_memory_gb: float | None = Field(
        default=None, ge=0, strict=True,
    )
    max_latency_ms: float | None = Field(default=None, ge=0, strict=True)


class TaskCancelRequest(BaseModel):
    """Administrator cancellation of one Task using optimistic concurrency."""

    model_config = ConfigDict(extra="forbid")

    expected_version: int = Field(ge=0, strict=True)


class TaskStatusResponse(BaseModel):
    """Detached, non-sensitive view of one task record."""

    model_config = ConfigDict(extra="forbid")

    task_id: str
    task_type: TaskType
    status: TaskStatus
    task_version: int
    data_class: DataClassification
    priority: int
    required_capabilities: list[str]
    created_at: AwareDatetime
    updated_at: AwareDatetime
    started_at: AwareDatetime | None
    finished_at: AwareDatetime | None
    selected_node_id: str | None
    selected_trust_version: int | None
    error_code: str | None

    @classmethod
    def from_record(cls, record: TaskRecord) -> "TaskStatusResponse":

        request = record.request

        return cls(
            task_id=request.task_id,
            task_type=request.task_type,
            status=record.status,
            task_version=record.task_version,
            data_class=request.data_class,
            priority=request.priority,
            required_capabilities=list(request.required_capabilities),
            created_at=record.created_at,
            updated_at=record.updated_at,
            started_at=record.started_at,
            finished_at=record.finished_at,
            selected_node_id=record.selected_node_id,
            selected_trust_version=record.selected_trust_version,
            error_code=record.error_code,
        )


class TaskResultResponse(BaseModel):
    """Execution result, terminal status, and accepted receipt for one task."""

    model_config = ConfigDict(extra="forbid")

    task_id: str
    status: TaskStatus
    error_code: str | None
    result: TaskResult | None
    receipt: ResultReceipt | None
    finished_at: AwareDatetime | None


class TaskAttemptResponse(BaseModel):
    """Latest execution attempt, assigned Worker, and receipt for one task."""

    model_config = ConfigDict(extra="forbid")

    task_id: str
    status: TaskStatus
    selected_node_id: str | None
    selected_trust_version: int | None
    attempt: ExecutionAttempt | None
    receipt: ResultReceipt | None
