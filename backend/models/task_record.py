
from datetime import datetime, timezone
from typing import Self

from pydantic import (
    AwareDatetime,
    BaseModel,
    ConfigDict,
    Field,
    model_validator,
)

from backend.models.task import TaskRequest, TaskStatus
from backend.models.result import TaskResult


class TaskRecord(BaseModel):
    """
    Internal task record managed by the Controller.

    Stores:
    1. Original task request
    2. Task lifecycle status
    3. Scheduling decision
    4. Execution result
    5. Task concurrency version
    """

    model_config = ConfigDict(
        extra="forbid",
        validate_assignment=True,
    )

    # Original task request
    request: TaskRequest

    # Task lifecycle
    status: TaskStatus = TaskStatus.QUEUED

    # Controller-managed timestamps
    created_at: AwareDatetime = Field(
        default_factory=lambda: datetime.now(timezone.utc)
    )

    updated_at: AwareDatetime = Field(
        default_factory=lambda: datetime.now(timezone.utc)
    )

    started_at: AwareDatetime | None = None

    finished_at: AwareDatetime | None = None

    # Scheduling decision
    selected_node_id: str | None = Field(
        default=None,
        min_length=3,
        max_length=64,
        pattern=r"^[A-Za-z0-9][A-Za-z0-9._-]*$",
    )

    selected_trust_version: int | None = Field(
        default=None,
        ge=0,
    )

    # Execution result
    result: TaskResult | None = None

    error_code: str | None = Field(
        default=None,
        min_length=1,
        max_length=100,
    )

    # Optimistic concurrency version for task updates
    task_version: int = Field(
        default=0,
        ge=0,
    )

    @property
    def task_id(self) -> str:
        """Return the ID from the original task request."""
        return self.request.task_id

    def with_updates(self, **changes: object) -> Self:
        """Return a new record after validating all changes together."""
        data = self.model_dump(mode="python")
        data.update(changes)
        return type(self).model_validate(data)

    @model_validator(mode="after")
    def validate_consistency(self):

        # Selected node and trust version must be stored together.
        if (
            (self.selected_node_id is None)
            != (self.selected_trust_version is None)
        ):
            raise ValueError(
                "selected_node_id and selected_trust_version "
                "must be provided together"
            )

        # Result must belong to this task.
        if self.result is not None:

            if self.result.task_id != self.request.task_id:
                raise ValueError(
                    "Result task_id does not match TaskRecord"
                )

            # Prevent result attribution to another node.
            if (
                self.result.node_id is not None
                and self.selected_node_id is not None
                and self.result.node_id != self.selected_node_id
            ):
                raise ValueError(
                    "Result node_id does not match selected node"
                )

        return self
