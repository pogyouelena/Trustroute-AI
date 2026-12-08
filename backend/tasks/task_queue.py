import heapq
from dataclasses import dataclass
from threading import Lock
from typing import Iterable


class TaskAlreadyQueued(ValueError):
    """A task with this ID is already active in the queue."""

    def __init__(self, task_id: str):
        super().__init__(f"Task already queued: {task_id}")
        self.task_id = task_id


class InvalidTaskPriority(ValueError):
    """The priority is outside the TaskRequest integer range."""


@dataclass(frozen=True, slots=True)
class QueuedTask:
    task_id: str
    priority: int
    sequence: int


def _dequeue_key(entry: QueuedTask) -> tuple[int, int]:
    return -entry.priority, entry.sequence


class TaskQueue:
    """A non-blocking, in-memory queue for task IDs and priorities."""

    def __init__(self):
        self._heap: list[tuple[tuple[int, int], QueuedTask]] = []
        self._active: dict[str, QueuedTask] = {}
        self._next_sequence = 0
        self._lock = Lock()

    def _validate_priority(self, priority: int) -> None:
        if type(priority) is not int or not 1 <= priority <= 10:
            raise InvalidTaskPriority("priority must be an integer from 1 to 10")

    def next_sequence(self) -> int:
        """Reserve a monotonically increasing sequence for persistence.

        The reservation happens under the queue lock. Sequence gaps are safe:
        the database enforces uniqueness and ordering is by priority/sequence.
        """
        with self._lock:
            sequence = self._next_sequence
            self._next_sequence += 1
            return sequence

    def enqueue(
        self,
        task_id: str,
        priority: int,
        *,
        sequence: int | None = None,
    ) -> QueuedTask:
        """Insert an ID with a priority from 1 to 10 and return its entry."""
        if not isinstance(task_id, str) or not task_id.strip():
            raise ValueError("task_id must be a non-blank string")
        self._validate_priority(priority)

        if sequence is not None:
            if type(sequence) is not int or sequence < 0:
                raise ValueError("sequence must be a non-negative integer")

        with self._lock:
            if task_id in self._active:
                raise TaskAlreadyQueued(task_id)

            if sequence is None:
                sequence = self._next_sequence
                self._next_sequence += 1
            elif sequence >= self._next_sequence:
                self._next_sequence = sequence + 1

            entry = QueuedTask(task_id, priority, sequence)
            heapq.heappush(self._heap, (_dequeue_key(entry), entry))
            self._active[task_id] = entry
            return entry

    def restore(self, entries: Iterable[QueuedTask]) -> None:
        """Replace the queue with validated persisted entries.

        Entry priority and sequence values are preserved exactly so queue
        ordering survives Controller restarts. Duplicate tasks or sequences
        are rejected before any in-memory state is changed.
        """
        restored: dict[str, QueuedTask] = {}
        sequences: set[int] = set()

        for entry in entries:
            if not isinstance(entry, QueuedTask):
                raise ValueError("restore requires QueuedTask entries")
            if not isinstance(entry.task_id, str) or not entry.task_id.strip():
                raise ValueError("task_id must be a non-blank string")
            self._validate_priority(entry.priority)
            if type(entry.sequence) is not int or entry.sequence < 0:
                raise ValueError("sequence must be a non-negative integer")
            if entry.task_id in restored:
                raise TaskAlreadyQueued(entry.task_id)
            if entry.sequence in sequences:
                raise ValueError("duplicate queue sequence")
            restored[entry.task_id] = entry
            sequences.add(entry.sequence)

        with self._lock:
            self._active = restored
            self._heap = [
                (_dequeue_key(entry), entry)
                for entry in restored.values()
            ]
            heapq.heapify(self._heap)
            self._next_sequence = (
                max(sequences) + 1 if sequences else 0
            )

    def dequeue(self) -> QueuedTask | None:
        """Remove and return the next active entry, or None when empty."""
        with self._lock:
            entry = self._next_active()
            if entry is None:
                return None
            heapq.heappop(self._heap)
            del self._active[entry.task_id]
            self._compact_heap()
            return entry

    def peek(self) -> QueuedTask | None:
        """Return the next active entry, or None when empty."""
        with self._lock:
            return self._next_active()

    def remove(self, task_id: str) -> bool:
        """Return True if the active entry was removed, or False if absent."""
        with self._lock:
            if self._active.pop(task_id, None) is None:
                return False
            self._compact_heap()
            return True

    def contains(self, task_id: str) -> bool:
        with self._lock:
            return task_id in self._active

    def qsize(self) -> int:
        with self._lock:
            return len(self._active)

    def empty(self) -> bool:
        return self.qsize() == 0

    def snapshot(self) -> list[QueuedTask]:
        """Return a point-in-time list of active entries in dequeue order."""
        with self._lock:
            entries = list(self._active.values())
        return sorted(entries, key=_dequeue_key)

    def _next_active(self) -> QueuedTask | None:
        while self._heap:
            _, entry = self._heap[0]
            active = self._active.get(entry.task_id)
            if active is not None and active.sequence == entry.sequence:
                return entry
            heapq.heappop(self._heap)
        return None

    def _compact_heap(self) -> None:
        # Rebuild when stale entries outnumber active entries.
        if len(self._heap) > 2 * len(self._active):
            self._heap = [(_dequeue_key(entry), entry) for entry in self._active.values()]
            heapq.heapify(self._heap)
