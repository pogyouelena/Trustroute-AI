from datetime import datetime

from backend.models.task import TaskStatus
from backend.models.task_record import TaskRecord


_ALLOWED_TRANSITIONS: dict[TaskStatus, frozenset[TaskStatus]] = {
    TaskStatus.QUEUED: frozenset({TaskStatus.FILTERING, TaskStatus.CANCELLED}),
    TaskStatus.FILTERING: frozenset({
        TaskStatus.SCHEDULED, TaskStatus.REJECTED, TaskStatus.FAILED, TaskStatus.CANCELLED,
    }),
    TaskStatus.SCHEDULED: frozenset({TaskStatus.RUNNING, TaskStatus.FAILED, TaskStatus.CANCELLED}),
    TaskStatus.RUNNING: frozenset({TaskStatus.COMPLETED, TaskStatus.FAILED, TaskStatus.CANCELLED}),
    TaskStatus.COMPLETED: frozenset(),
    TaskStatus.FAILED: frozenset(),
    TaskStatus.REJECTED: frozenset(),
    TaskStatus.CANCELLED: frozenset(),
}


class InvalidTaskTransition(ValueError):
    """The requested lifecycle transition is invalid for the current record."""

    def __init__(
        self,
        task_id: str,
        current_status: TaskStatus,
        target_status: object,
        reason: str | None = None,
    ):
        target = target_status.value if isinstance(target_status, TaskStatus) else repr(target_status)
        message = f"Invalid task transition for {task_id}: {current_status.value} -> {target}"
        if reason is not None:
            message = f"{message} ({reason})"
        super().__init__(message)
        self.task_id = task_id
        self.current_status = current_status
        self.target_status = target_status


def prepare_transition(
    record: TaskRecord,
    changes: dict[str, object],
    now: datetime,
    *,
    target_status: TaskStatus,
) -> None:
    """Validate a transition and add lifecycle fields to a detached update."""
    try:
        target = TaskStatus(target_status)
    except ValueError:
        raise InvalidTaskTransition(record.task_id, record.status, target_status) from None

    if target not in _ALLOWED_TRANSITIONS[record.status]:
        raise InvalidTaskTransition(record.task_id, record.status, target)

    selected_node = changes.get("selected_node_id", record.selected_node_id)
    selected_version = changes.get("selected_trust_version", record.selected_trust_version)
    if record.selected_node_id is not None and (
        selected_node != record.selected_node_id or selected_version != record.selected_trust_version
    ):
        raise InvalidTaskTransition(
            record.task_id,
            record.status,
            target,
            "the selected node and trust version must be preserved",
        )
    if target is TaskStatus.SCHEDULED and (selected_node is None or selected_version is None):
        raise InvalidTaskTransition(
            record.task_id,
            record.status,
            target,
            "selected_node_id and selected_trust_version are required",
        )

    if {"started_at", "finished_at"}.intersection(changes):
        raise ValueError("The state machine sets started_at and finished_at during transitions")

    changes["status"] = target
    if target is TaskStatus.RUNNING:
        changes["started_at"] = now
    if not _ALLOWED_TRANSITIONS[target]:
        changes["finished_at"] = now
