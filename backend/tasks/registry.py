from collections.abc import Callable, Iterable
from copy import deepcopy
from datetime import datetime, timezone
from functools import partial
from threading import Lock, RLock

from backend.database.repository import (
    RepositoryTaskNotFound,
    RepositoryTaskVersionConflict,
    SQLiteRepository,
)
from backend.models.task import TaskStatus
from backend.models.task_record import TaskRecord
from backend.tasks.state_machine import prepare_transition


_PROTECTED_FIELDS = frozenset({"request", "created_at", "updated_at", "task_version", "status"})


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


class TaskExecutionOwned(ValueError):
    """A task's execution dispatcher owns its lifecycle and result metadata."""

    def __init__(self, task_id: str):
        super().__init__(f"Task is owned by execution: {task_id}")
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

    def __init__(self, repository: SQLiteRepository | None = None):
        if repository is not None and not isinstance(repository, SQLiteRepository):
            raise TypeError("repository must be a SQLiteRepository")
        self._tasks: dict[str, TaskRecord] = {}
        self._task_locks: dict[str, Lock] = {}
        self._execution_owners: dict[str, object] = {}
        self._lock = RLock()
        self._repository = repository

    @property
    def repository(self) -> SQLiteRepository | None:
        return self._repository

    def attach_repository(self, repository: SQLiteRepository) -> None:
        """Attach persistence for lifecycle transitions.

        Task submission remains a TaskService responsibility because it must
        atomically persist the task and its queue entry together.
        """
        if not isinstance(repository, SQLiteRepository):
            raise TypeError("repository must be a SQLiteRepository")
        if self._repository is not None and self._repository is not repository:
            raise ValueError("TaskRegistry already has a repository")
        self._repository = repository

    def hydrate(self, records: Iterable[TaskRecord]) -> None:
        """Restore validated task records without writing to persistence."""
        restored: dict[str, TaskRecord] = {}
        for record in records:
            if not isinstance(record, TaskRecord):
                raise ValueError("hydrate requires TaskRecord entries")
            if record.task_id in restored:
                raise ValueError(f"Duplicate persisted task: {record.task_id}")
            restored[record.task_id] = record.model_copy(deep=True)

        with self._lock:
            self._tasks = restored
            self._task_locks = {
                task_id: Lock() for task_id in restored
            }
            self._execution_owners.clear()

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
        return self._get_published_task(task_id).model_copy(deep=True)

    def _get_published_task(self, task_id: str) -> TaskRecord:
        """Borrow a read-only record internally without copying arbitrary input."""
        with self._lock:
            record = self._tasks.get(task_id)
            if record is None:
                raise TaskNotFound(task_id)
            return record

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
        """Update task metadata. Lifecycle changes go through transition_task."""
        return self._commit_update(task_id, expected_version, changes)

    def transition_task(
        self,
        task_id: str,
        expected_version: int,
        target_status: TaskStatus,
        **changes: object,
    ) -> TaskRecord:
        """Validate and commit a lifecycle transition against the expected version."""
        return self._commit_update(
            task_id,
            expected_version,
            changes,
            prepare=partial(prepare_transition, target_status=target_status),
        )

    def _transition_execution_task(
        self,
        task_id: str,
        expected_version: int,
        target_status: TaskStatus,
        *,
        owner: object,
        publish_only: bool = False,
        persistence: Callable[[TaskRecord], object] | None = None,
        **changes: object,
    ) -> TaskRecord | None:
        """Claim at scheduling and preserve ownership through terminal states."""
        if owner is None:
            raise ValueError("An execution owner is required")
        updated = self._commit_update(
            task_id,
            expected_version,
            changes,
            prepare=partial(prepare_transition, target_status=target_status),
            execution_owner=owner,
            claim_execution=target_status is TaskStatus.SCHEDULED,
            publish_only=publish_only,
            persistence=persistence,
        )
        return None if publish_only else updated

    def _commit_update(
        self,
        task_id: str,
        expected_version: int,
        changes: dict[str, object],
        *,
        prepare: Callable[[TaskRecord, dict[str, object], datetime], None] | None = None,
        execution_owner: object | None = None,
        claim_execution: bool = False,
        publish_only: bool = False,
        persistence: Callable[[TaskRecord], object] | None = None,
    ) -> TaskRecord:
        with self._lock:
            task_lock = self._task_locks.get(task_id)
            if task_lock is None:
                raise TaskNotFound(task_id)

        # Acquire the task lock after releasing the registry lock. Task entries
        # and their locks remain registered for the lifetime of the registry.
        with task_lock:
            with self._lock:
                current = self._tasks[task_id]
                current_owner = self._execution_owners.get(task_id)

            if type(expected_version) is not int or expected_version < 0:
                raise ValueError("expected_version must be a non-negative integer")
            if current.task_version != expected_version:
                raise TaskVersionConflict(task_id, expected_version, current.task_version)

            if current_owner is not execution_owner:
                if current_owner is not None:
                    raise TaskExecutionOwned(task_id)
                if not claim_execution:
                    raise ValueError(f"Task has not been claimed for execution: {task_id}")

            protected = _PROTECTED_FIELDS.intersection(changes)
            if protected:
                fields = ", ".join(sorted(protected))
                raise ValueError(f"Cannot update protected fields: {fields}")

            working = current if publish_only else current.model_copy(deep=True)
            detached_changes = deepcopy(changes)
            # Preserve unchanged Python payloads that model_dump would serialize.
            detached_changes.setdefault("result", working.result)
            now = datetime.now(timezone.utc)
            if prepare is not None:
                prepare(working, detached_changes, now)
            detached_changes.update(
                request=working.request, task_version=current.task_version + 1, updated_at=now,
            )
            if publish_only:
                # An HTTP Start only publishes lifecycle metadata. Keep the
                # protected input private without running any payload copy hooks.
                fields = working.model_dump(mode="python", exclude={"request", "result"})
                fields.update(detached_changes)
                updated = TaskRecord.model_validate(fields)
                snapshot = updated
            else:
                updated = working.with_updates(**detached_changes)
                snapshot = updated.model_copy(deep=True)

            write: Callable[[TaskRecord], object] | None = persistence
            if write is None and self._repository is not None:
                write = partial(
                    self._repository.update_task,
                    expected_version=current.task_version,
                    remove_queue_entry=(
                        updated.status is not TaskStatus.QUEUED
                    ),
                )

            if write is not None:
                try:
                    write(updated)
                except RepositoryTaskVersionConflict as error:
                    raise TaskVersionConflict(
                        task_id,
                        error.expected_version,
                        error.actual_version,
                    ) from None
                except RepositoryTaskNotFound:
                    raise TaskNotFound(task_id) from None

            with self._lock:
                if current_owner is None and execution_owner is not None:
                    self._execution_owners[task_id] = execution_owner
                self._tasks[task_id] = updated
            return snapshot
