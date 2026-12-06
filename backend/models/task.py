
from datetime import datetime, timezone
from enum import Enum
from uuid import uuid4
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from backend.models.trust_state import DataClassification


class TaskType(str, Enum):
    LLM_INFERENCE = "llm_inference"
    EMBEDDING = "embedding"
    CLASSIFICATION = "classification"
    AGENT_TOOL = "agent_tool"


class TaskStatus(str, Enum):
    QUEUED = "queued"
    FILTERING = "filtering"
    SCHEDULED = "scheduled"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    REJECTED = "rejected"
    CANCELLED = "cancelled"


class TaskRequest(BaseModel):
    """Metadata and input for a compute task."""

    model_config = ConfigDict(extra="forbid")

    task_id: str = Field(
        default_factory=lambda: str(uuid4())
    )

    task_type: TaskType

    data_class: DataClassification = DataClassification.PUBLIC

    required_capabilities: list[str] = Field(
        default_factory=list
    )

    requires_gpu: bool = False

    min_gpu_memory_gb: float | None = Field(
        default=None, ge=0
    )

    max_latency_ms: float | None = Field(
        default=None, ge=0
    )

    priority: int = Field(
        default=5, ge=1, le=10
    )

    payload: Any | None = Field(
        default=None, repr=False
    )

    created_at: datetime = Field(
        default_factory=lambda: datetime.now(timezone.utc)
    )
