from collections.abc import Callable
from datetime import datetime, timezone
from threading import RLock

from backend.database.repository import (
    RepositoryDataError,
    RepositoryDuplicateTask,
    SQLiteRepository,
)
from backend.models.task import TaskRequest, TaskStatus
from backend.models.task_record import TaskRecord
from backend.security.classifier import classify_task_data
from backend.tasks.registry import (
    TaskAlreadyExists,
    TaskNotFound,
    TaskRegistry,
    TaskVersionConflict,
)
from backend.tasks.state_machine import InvalidTaskTransition
from backend.tasks.task_queue import QueuedTask, TaskQueue


CONTROLLER_RESTART_ERROR_CODE = "controller_restart_execution_state_unknown"
_UNSAFE_RECOVERY_STATUSES = frozenset({
    TaskStatus.FILTERING,
    TaskStatus.SCHEDULED,
    TaskStatus.RUNNING,
})


class TaskService:
    """Coordinate one in-memory registry and queue within a single process.

    Compound operations are serialized through this service instance. Use one
    service for the pair; direct access to the components bypasses its lock.

    When a repository is supplied, submissions atomically persist the task and
    queue entry before publishing in memory, lifecycle transitions persist
    before publishing, and startup recovery restores only safe queued work.
    """

    def __init__(
        self,
        registry: TaskRegistry,
        queue: TaskQueue,
        repository: SQLiteRepository | None = None,
    ):
        if repository is not None and not isinstance(repository, SQLiteRepository):
            raise TypeError("repository must be a SQLiteRepository")
        if repository is None:
            repository = registry.repository
        if repository is not None:
            if registry.repository is None:
                registry.attach_repository(repository)
            elif registry.repository is not repository:
                raise ValueError("TaskService and TaskRegistry repositories differ")

        self._registry = registry
        self._queue = queue
        self._repository = repository
        self._lock = RLock()

    @property
    def repository(self) -> SQLiteRepository | None:
        return self._repository

    @property
    def registry(self) -> TaskRegistry:
        return self._registry

    @property
    def queue(self) -> TaskQueue:
        return self._queue

    def _has_execution_evidence(self, task: TaskRecord) -> bool:
        """Return whether durable metadata proves prior execution activity."""
        if task.status is not TaskStatus.QUEUED:
            return False
        if (
            task.started_at is not None
            or task.finished_at is not None
            or task.result is not None
            or task.selected_node_id is not None
            or task.error_code is not None
        ):
            return True
        return self._repository.has_attempt_evidence(task.task_id)

    def submit_task(self, request: TaskRequest) -> TaskRecord:
        """Queue and register a new task, persisting it first when enabled.

        The persisted data classification is the most restrictive of the
        caller's declared class and the structured-metadata classification.
        A declared lower class can never silently downgrade a payload whose
        field names indicate higher sensitivity.

        If the classifier cannot scan the payload completely, it raises
        ``ClassificationLimitExceeded``; the task is rejected before any
        TaskRecord is created, enqueued, or registered, and no dispatcher or
        scheduler work is triggered.
        """
        classification = classify_task_data(
            request.payload,
            request.data_class,
        )
        if classification.data_class is not request.data_class:
            request = request.model_copy(
                update={"data_class": classification.data_class}
            )

        record = TaskRecord(request=request.model_copy(deep=True), status=TaskStatus.QUEUED)

        with self._lock:
            if self._repository is None:
                entry = self._queue.enqueue(record.task_id, record.request.priority)
                try:
                    return self._registry.create_task(record)
                except Exception:
                    self._queue.remove(entry.task_id)
                    raise

            sequence = self._queue.next_sequence()
            try:
                self._repository.save_task_with_queue_entry(
                    record,
                    sequence=sequence,
                    enqueued_at=datetime.now(timezone.utc),
                )
            except RepositoryDuplicateTask:
                raise TaskAlreadyExists(record.task_id) from None

            try:
                self._queue.enqueue(
                    record.task_id,
                    record.request.priority,
                    sequence=sequence,
                )
                return self._registry.create_task(record)
            except Exception:
                self._queue.remove(record.task_id)
                # The database task/queue pair was committed as one unit; if the
                # in-memory publish fails, remove it rather than exposing an
                # orphaned pending task. Cleanup failure is never swallowed.
                self._repository.delete_task(record.task_id)
                raise

    def get_task(self, task_id: str) -> TaskRecord:
        with self._lock:
            return self._registry.get_task(task_id)

    def _get_published_task(self, task_id: str) -> TaskRecord:
        """Borrow a task for a read-only operation under execution coordination."""
        with self._lock:
            return self._registry._get_published_task(task_id)

    def list_tasks(self, status: TaskStatus | None = None) -> list[TaskRecord]:
        with self._lock:
            return self._registry.list_tasks(status)

    def claim_next_task(self) -> TaskRecord | None:
        """Claim the next queued task, skipping stale queue entries.

        If a failed transition leaves the task queued, retain its place and
        propagate the transition error.
        """
        with self._lock:
            while (entry := self._queue.peek()) is not None:
                current = self._queued_record(entry.task_id)
                if current is None:
                    self._queue.remove(entry.task_id)
                    continue

                # Retain the entry until commit so a failed claim preserves FIFO.
                try:
                    claimed = self._registry.transition_task(
                        entry.task_id, current.task_version, TaskStatus.FILTERING,
                    )
                except Exception as error:
                    if self._queued_record(entry.task_id) is not None:
                        raise
                    self._queue.remove(entry.task_id)
                    if isinstance(error, (
                        TaskNotFound,
                        TaskVersionConflict,
                        InvalidTaskTransition,
                    )):
                        continue
                    raise

                self._queue.remove(entry.task_id)
                return claimed
            return None

    def preview_queued_head(self) -> TaskRecord | None:
        """Return the current queue-head Task without consuming or mutating it.

        Stale queue entries whose Task is no longer QUEUED are discarded while
        the service lock is held. The returned record is a detached snapshot and
        must be revalidated by ``claim_queued_task``.
        """
        with self._lock:
            while (entry := self._queue.peek()) is not None:
                current = self._queued_record(entry.task_id)
                if current is None:
                    self._queue.remove(entry.task_id)
                    continue
                return current
            return None

    def claim_queued_task(
        self,
        task_id: str,
        expected_version: int,
    ) -> TaskRecord | None:
        """Claim a specific queue-head Task after a recovery admission preview.

        Returns None instead of consuming a different Task when the head or its
        version changed between preview and claim.
        """
        with self._lock:
            entry = self._queue.peek()
            if entry is None or entry.task_id != task_id:
                return None
            current = self._queued_record(task_id)
            if current is None:
                self._queue.remove(task_id)
                return None
            if current.task_version != expected_version:
                return None
            try:
                claimed = self._registry.transition_task(
                    task_id, current.task_version, TaskStatus.FILTERING,
                )
            except (TaskNotFound, TaskVersionConflict, InvalidTaskTransition):
                if self._queued_record(task_id) is None:
                    self._queue.remove(task_id)
                return None
            except Exception:
                if self._queued_record(task_id) is not None:
                    raise
                self._queue.remove(task_id)
                return None
            self._queue.remove(task_id)
            return claimed

    def transition_task(
        self,
        task_id: str,
        expected_version: int,
        target_status: TaskStatus,
        **changes: object,
    ) -> TaskRecord:
        """Apply a registry transition and remove any entry for the updated task."""
        with self._lock:
            updated = self._registry.transition_task(
                task_id, expected_version, target_status, **changes,
            )
            if updated.status is not TaskStatus.QUEUED:
                self._queue.remove(task_id)
            return updated

    def cancel_task(self, task_id: str, expected_version: int) -> TaskRecord:
        return self.transition_task(task_id, expected_version, TaskStatus.CANCELLED)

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
        """Apply a dispatcher transition for a task already removed from the queue."""
        with self._lock:
            return self._registry._transition_execution_task(
                task_id, expected_version, target_status, owner=owner,
                publish_only=publish_only, persistence=persistence, **changes,
            )

    def recover_from_repository(self) -> list[TaskRecord]:
        """Restore safe pending work and fail unsafe interrupted work.

        Only tasks proven to be queued with a matching queue entry are restored
        to the live queue. Tasks in FILTERING, SCHEDULED, or RUNNING state may
        have been offered/started and are marked failed with a stable recovery
        code; they are never retried automatically.

        All relationship/integrity validation happens before the in-memory
        registry is hydrated, and the scheduler is not started until this method
        completes.
        """
        repository = self._repository
        if repository is None:
            return []

        tasks = repository.load_tasks()
        entries = repository.load_pending_queue()

        by_id: dict[str, TaskRecord] = {}
        for task in tasks:
            if task.task_id in by_id:
                raise RepositoryDataError("Duplicate persisted task")
            by_id[task.task_id] = task

        unsafe_task_ids = {
            task.task_id
            for task in tasks
            if (
                task.status in _UNSAFE_RECOVERY_STATUSES
                or self._has_execution_evidence(task)
            )
        }

        queue_entry_ids: set[str] = set()
        sequences: set[int] = set()

        for entry in entries:
            if entry.task_id in queue_entry_ids:
                raise RepositoryDataError("Duplicate persisted queue task")
            if entry.sequence in sequences:
                raise RepositoryDataError("Duplicate persisted queue sequence")
            queue_entry_ids.add(entry.task_id)
            sequences.add(entry.sequence)

            task = by_id.get(entry.task_id)
            if task is None:
                raise RepositoryDataError(
                    "Persisted queue entry references a missing task"
                )
            if task.request.priority != entry.priority:
                raise RepositoryDataError(
                    "Persisted queue priority disagrees with task priority"
                )
            if task.task_id in unsafe_task_ids:
                # An interrupted/execution-tainted task may still have an
                # obsolete queue entry; recovery removes it and fails the task.
                continue
            if task.status is TaskStatus.QUEUED:
                continue
            raise RepositoryDataError(
                "Non-pending task appears in the active queue"
            )

        queued_task_ids = {
            task.task_id for task in tasks if task.status is TaskStatus.QUEUED
        }
        missing_entries = queued_task_ids - queue_entry_ids
        if missing_entries:
            raise RepositoryDataError(
                "Queued task is missing its persisted queue entry"
            )

        safe_queued_ids = queued_task_ids - unsafe_task_ids

        recovered: list[TaskRecord] = []
        now = datetime.now(timezone.utc)
        for task in tasks:
            if task.task_id in unsafe_task_ids:
                try:
                    failed = task.with_updates(
                        status=TaskStatus.FAILED,
                        error_code=CONTROLLER_RESTART_ERROR_CODE,
                        finished_at=now,
                        updated_at=now,
                        task_version=task.task_version + 1,
                    )
                except ValueError:
                    raise RepositoryDataError(
                        "Interrupted task cannot be recovered safely"
                    ) from None
                repository.update_task(
                    failed,
                    expected_version=task.task_version,
                    remove_queue_entry=True,
                )
                recovered.append(failed)
            else:
                recovered.append(task)

        self._registry.hydrate(recovered)
        self._queue.restore([
            QueuedTask(
                task_id=entry.task_id,
                priority=entry.priority,
                sequence=entry.sequence,
            )
            for entry in entries
            if entry.task_id in safe_queued_ids
        ])
        return [record.model_copy(deep=True) for record in recovered]

    def _queued_record(self, task_id: str) -> TaskRecord | None:
        try:
            record = self._registry.get_task(task_id)
        except TaskNotFound:
            return None
        return record if record.status is TaskStatus.QUEUED else None
