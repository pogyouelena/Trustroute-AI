from copy import deepcopy
from datetime import datetime, timezone
from threading import Lock, RLock

from backend.models.task import TaskStatus
from backend.models.task_record import TaskRecord


_PROTECTED_FIELDS = frozenset({"request", "created_at", "updated_at", "task_version"})


class TaskNotFound(KeyError):
    """The requested task is absent from the registry."""

    def __init__(self, task_id: str):
        super().__init__(f"Task not found: {task_id}")
        self.task_id = task_id


class TaskAlreadyExists(ValueError):
    """A record with this task ID is already registered."""

    def __init__(self, task_id: str):
        super().__init__(f"Task already exists: {task_id}")
        self.task_id = task_id


class TaskVersionConflict(ValueError):
    """The expected task version differs from the stored version."""

    def __init__(self, task_id: str, expected_version: int, actual_version: int):
        super().__init__(
            f"Task version conflict for {task_id}: "
            f"expected {expected_version}, current {actual_version}"
        )
        self.task_id = task_id
        self.expected_version = expected_version
        self.actual_version = actual_version


class TaskRegistry:
    """Store task records and publish validated replacements in memory.

    Published records are never mutated in place. Readers take references under
    the registry lock and deep-copy them after releasing it.
    """

    def __init__(self):
        self._tasks: dict[str, TaskRecord] = {}
        self._task_locks: dict[str, Lock] = {}
        self._lock = RLock()

    def create_task(self, record: TaskRecord) -> TaskRecord:
        """Register a task and return a detached snapshot."""
        stored = record.model_copy(deep=True)
        snapshot = stored.model_copy(deep=True)
        task_id = stored.task_id
        with self._lock:
            if task_id in self._tasks:
                raise TaskAlreadyExists(task_id)
            self._task_locks[task_id] = Lock()
            self._tasks[task_id] = stored
        return snapshot

    def get_task(self, task_id: str) -> TaskRecord:
        """Return a detached snapshot of the current record."""
        with self._lock:
            record = self._tasks.get(task_id)
            if record is None:
                raise TaskNotFound(task_id)
        return record.model_copy(deep=True)

    def list_tasks(self, status: TaskStatus | None = None) -> list[TaskRecord]:
        """Snapshot matching tasks in creation order, breaking ties by task ID."""
        with self._lock:
            records = list(self._tasks.values())
        matches = (record for record in records if status is None or record.status == status)
        ordered = sorted(matches, key=lambda record: (record.created_at, record.task_id))
        return [record.model_copy(deep=True) for record in ordered]

    def update_task(
        self, task_id: str, expected_version: int, **changes: object,
    ) -> TaskRecord:
        """Validate and commit one update against the expected version."""
        with self._lock:
            task_lock = self._task_locks.get(task_id)
            if task_lock is None:
                raise TaskNotFound(task_id)

        # Acquire the task lock after releasing the registry lock. Task entries
        # and their locks remain registered for the lifetime of the registry.
        with task_lock:
            with self._lock:
                current = self._tasks[task_id]

            if type(expected_version) is not int or expected_version < 0:
                raise ValueError("expected_version must be a non-negative integer")
            if current.task_version != expected_version:
                raise TaskVersionConflict(task_id, expected_version, current.task_version)

            protected = _PROTECTED_FIELDS.intersection(changes)
            if protected:
                fields = ", ".join(sorted(protected))
                raise ValueError(f"Cannot update protected fields: {fields}")

            working = current.model_copy(deep=True)
            detached_changes = deepcopy(changes)
            # Preserve unchanged Python payloads that model_dump would serialize.
            detached_changes.setdefault("result", working.result)
            updated = working.with_updates(
                request=working.request,
                task_version=current.task_version + 1,
                updated_at=datetime.now(timezone.utc),
                **detached_changes,
            )
            snapshot = updated.model_copy(deep=True)

            with self._lock:
                self._tasks[task_id] = updated
            return snapshot
