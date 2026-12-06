
from datetime import datetime, timezone
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from backend.models.task import TaskStatus


class TaskResult(BaseModel):
    """Execution result returned by a compute node."""

    model_config = ConfigDict(extra="forbid")

    task_id: str

    node_id: str | None = None

    status: TaskStatus

    success: bool

    output: Any | None = Field(
        default=None, repr=False
    )

    latency_ms: float | None = Field(
        default=None, ge=0
    )

    error_code: str | None = None

    error_message: str | None = None

    created_at: datetime = Field(
        default_factory=lambda: datetime.now(timezone.utc)
    )
