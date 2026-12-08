from threading import RLock

from backend.models.task import TaskRequest, TaskStatus
from backend.models.task_record import TaskRecord
from backend.security.classifier import classify_task_data
from backend.tasks.registry import TaskNotFound, TaskRegistry, TaskVersionConflict
from backend.tasks.state_machine import InvalidTaskTransition
from backend.tasks.task_queue import TaskQueue


class TaskService:
    """Coordinate one in-memory registry and queue within a single process.

    Compound operations are serialized through this service instance. Use one
    service for the pair; direct access to the components bypasses its lock.
    """

    def __init__(self, registry: TaskRegistry, queue: TaskQueue):
        self._registry = registry
        self._queue = queue
        self._lock = RLock()

    def submit_task(self, request: TaskRequest) -> TaskRecord:
        """Queue and register a new task, rolling back its entry if creation fails.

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
            entry = self._queue.enqueue(record.task_id, record.request.priority)
            try:
                return self._registry.create_task(record)
            except Exception:
                self._queue.remove(entry.task_id)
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
                    if isinstance(error, (TaskNotFound, TaskVersionConflict, InvalidTaskTransition)):
                        continue
                    raise

                self._queue.remove(entry.task_id)
                return claimed
            return None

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
        **changes: object,
    ) -> TaskRecord | None:
        """Apply a dispatcher transition for a task already removed from the queue."""
        with self._lock:
            return self._registry._transition_execution_task(
                task_id, expected_version, target_status, owner=owner,
                publish_only=publish_only, **changes,
            )

    def _queued_record(self, task_id: str) -> TaskRecord | None:
        try:
            record = self._registry.get_task(task_id)
        except TaskNotFound:
            return None
        return record if record.status is TaskStatus.QUEUED else None
