from concurrent.futures import ThreadPoolExecutor
from dataclasses import FrozenInstanceError
from threading import Barrier

import pytest

from backend.models.task import TaskRequest, TaskType
from backend.tasks.task_queue import InvalidTaskPriority, QueuedTask, TaskAlreadyQueued, TaskQueue


def test_empty_queue_has_no_entries():
    queue = TaskQueue()

    assert queue.empty()
    assert queue.qsize() == 0
    assert queue.peek() is None
    assert queue.dequeue() is None
    assert queue.snapshot() == []
    assert not queue.contains("missing-task")
    assert queue.remove("missing-task") is False


def test_enqueue_accepts_task_request_values_and_returns_an_immutable_entry():
    queue = TaskQueue()
    request = TaskRequest(task_id=" task-01 ", task_type=TaskType.LLM_INFERENCE)

    entry = queue.enqueue(request.task_id, request.priority)

    assert isinstance(entry, QueuedTask)
    assert entry.task_id == request.task_id
    assert entry.priority == request.priority == 5
    assert queue.contains(request.task_id)
    assert queue.qsize() == 1
    assert not queue.empty()
    with pytest.raises(FrozenInstanceError):
        entry.priority = 10
    assert queue.peek() == entry


def test_higher_priorities_are_dequeued_first_across_multiple_levels():
    queue = TaskQueue()
    low = queue.enqueue("low", 1)
    medium = queue.enqueue("medium", 5)
    high = queue.enqueue("high", 10)
    intermediate = queue.enqueue("intermediate", 7)

    assert [queue.dequeue() for _ in range(4)] == [high, intermediate, medium, low]
    assert queue.empty()


def test_equal_priorities_follow_insertion_order():
    queue = TaskQueue()
    entries = [queue.enqueue(task_id, 5) for task_id in ("z", "a", "m")]

    assert entries[0].sequence < entries[1].sequence < entries[2].sequence
    assert [queue.dequeue() for _ in entries] == entries


def test_peek_preserves_entry_and_size_then_dequeue_removes_it():
    queue = TaskQueue()
    low = queue.enqueue("low", 1)
    high = queue.enqueue("high", 10)

    assert queue.peek() == high
    assert queue.peek() == high
    assert queue.qsize() == 2
    assert queue.contains(high.task_id)
    assert queue.dequeue() == high
    assert not queue.contains(high.task_id)
    assert queue.qsize() == 1
    assert queue.peek() == low


def test_remove_returns_whether_an_active_task_was_removed():
    queue = TaskQueue()
    removed = queue.enqueue("removed", 10)
    remaining = queue.enqueue("remaining", 4)

    assert queue.remove(removed.task_id) is True
    assert queue.remove(removed.task_id) is False
    assert not queue.contains(removed.task_id)
    assert queue.qsize() == 1
    assert queue.dequeue() == remaining
    assert queue.dequeue() is None
    assert queue.empty()


def test_snapshot_is_independent_and_matches_dequeue_order():
    queue = TaskQueue()
    early = queue.enqueue("early", 4)
    high = queue.enqueue("high", 10)
    later = queue.enqueue("later", 4)
    expected = [high, early, later]

    snapshot = queue.snapshot()
    assert snapshot == expected
    snapshot.reverse()
    snapshot.pop()

    assert queue.snapshot() == expected
    assert queue.qsize() == len(expected)
    assert [queue.dequeue() for _ in expected] == expected


@pytest.mark.parametrize("priority", [0, 11, True, False, 5.0, "5", None])
def test_invalid_priority_is_rejected_without_inserting_an_entry(priority):
    queue = TaskQueue()

    with pytest.raises(InvalidTaskPriority):
        queue.enqueue("task-01", priority)

    assert queue.empty()
    assert not queue.contains("task-01")


@pytest.mark.parametrize("task_id", ["", " \t\n", None, 17])
def test_invalid_task_id_is_rejected_without_inserting_an_entry(task_id):
    queue = TaskQueue()

    with pytest.raises(ValueError):
        queue.enqueue(task_id, 5)

    assert queue.empty()


def test_duplicate_enqueue_leaves_the_original_entry_active():
    queue = TaskQueue()
    original = queue.enqueue("duplicate", 1)

    with pytest.raises(TaskAlreadyQueued) as error:
        queue.enqueue("duplicate", 10)

    assert error.value.task_id == original.task_id
    assert queue.snapshot() == [original]
    assert queue.dequeue() == original


def test_removed_task_reinserts_with_new_priority_and_fifo_position():
    queue = TaskQueue()
    removed = queue.enqueue("returning", 10)
    medium = queue.enqueue("medium", 5)
    earlier = queue.enqueue("earlier", 2)

    assert queue.remove(removed.task_id)
    replacement = queue.enqueue(removed.task_id, 2)

    assert replacement.sequence > earlier.sequence > removed.sequence
    assert queue.qsize() == 3
    assert queue.peek() == medium
    assert queue.snapshot() == [medium, earlier, replacement]
    assert [queue.dequeue() for _ in range(3)] == [medium, earlier, replacement]
    assert queue.dequeue() is None


def test_dequeued_task_id_can_be_enqueued_again():
    queue = TaskQueue()
    original = queue.enqueue("returning", 5)
    earlier = queue.enqueue("earlier", 5)
    assert queue.dequeue() == original

    replacement = queue.enqueue(original.task_id, 5)

    assert replacement.sequence > earlier.sequence
    assert queue.dequeue() == earlier
    assert queue.dequeue() == replacement


def test_concurrent_producers_preserve_every_entry_and_fifo_by_sequence():
    queue = TaskQueue()
    producer_count = 4
    tasks_per_producer = 8
    start = Barrier(producer_count, timeout=5)

    def produce(worker):
        entries = []
        for index in range(tasks_per_producer):
            start.wait()
            entries.append(queue.enqueue(f"task-{worker}-{index}", 5))
        return entries

    with ThreadPoolExecutor(max_workers=producer_count) as workers:
        futures = [workers.submit(produce, worker) for worker in range(producer_count)]
        inserted = [entry for future in futures for entry in future.result(timeout=10)]

    expected_count = producer_count * tasks_per_producer
    assert len({entry.sequence for entry in inserted}) == expected_count
    assert queue.qsize() == expected_count
    expected_order = sorted(inserted, key=lambda entry: entry.sequence)
    assert queue.snapshot() == expected_order
    assert [queue.dequeue() for _ in inserted] == expected_order
    assert queue.empty()


def test_concurrent_consumers_claim_each_entry_once_in_priority_fifo_order():
    queue = TaskQueue()
    consumer_count = 4
    tasks_per_consumer = 8
    task_count = consumer_count * tasks_per_consumer
    inserted = [queue.enqueue(f"task-{index}", index % 3 + 1) for index in range(task_count)]
    expected_order = sorted(inserted, key=lambda entry: (-entry.priority, entry.sequence))
    round_start = Barrier(consumer_count, timeout=5)

    def consume():
        entries = []
        for _ in range(tasks_per_consumer):
            round_start.wait()
            entries.append(queue.dequeue())
        return entries

    with ThreadPoolExecutor(max_workers=consumer_count) as workers:
        futures = [workers.submit(consume) for _ in range(consumer_count)]
        batches = [future.result(timeout=10) for future in futures]

    for index, round_entries in enumerate(zip(*batches, strict=True)):
        offset = index * consumer_count
        assert set(round_entries) == set(expected_order[offset:offset + consumer_count])

    assert queue.qsize() == 0
    assert queue.empty()
    assert queue.dequeue() is None


def test_concurrent_duplicate_enqueues_have_exactly_one_winner():
    queue = TaskQueue()
    attempts = 6
    start = Barrier(attempts, timeout=5)

    def attempt(priority):
        start.wait()
        try:
            return queue.enqueue("shared", priority)
        except TaskAlreadyQueued as error:
            return error

    with ThreadPoolExecutor(max_workers=attempts) as workers:
        futures = [workers.submit(attempt, priority) for priority in range(1, attempts + 1)]
        results = [future.result(timeout=10) for future in futures]

    winners = [result for result in results if isinstance(result, QueuedTask)]
    duplicates = [result for result in results if isinstance(result, TaskAlreadyQueued)]
    assert len(winners) == 1
    assert len(duplicates) == attempts - 1
    assert all(error.task_id == "shared" for error in duplicates)
    assert queue.qsize() == 1
    assert queue.dequeue() == winners[0]
    assert queue.empty()
