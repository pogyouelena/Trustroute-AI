from concurrent.futures import ThreadPoolExecutor
from threading import Barrier, Event, RLock, current_thread

import pytest

from backend.models.task import TaskRequest, TaskStatus, TaskType
from backend.models.task_record import TaskRecord
from backend.tasks import service as service_module
from backend.tasks.registry import TaskAlreadyExists, TaskNotFound, TaskRegistry, TaskVersionConflict
from backend.tasks.service import TaskService
from backend.tasks.state_machine import InvalidTaskTransition
from backend.tasks.task_queue import TaskAlreadyQueued, TaskQueue


TIMEOUT = 5


def make_request(task_id="task-a", priority=5):
    return TaskRequest(
        task_id=task_id,
        task_type=TaskType.LLM_INFERENCE,
        priority=priority,
        payload={"messages": ["original"]},
    )


@pytest.fixture
def components():
    registry = TaskRegistry()
    queue = TaskQueue()
    return TaskService(registry, queue), registry, queue


def test_submit_creates_a_queued_record_and_preserves_priority(components):
    service, registry, queue = components
    request = make_request(priority=8)

    submitted = service.submit_task(request)

    assert isinstance(submitted, TaskRecord)
    assert submitted.status is TaskStatus.QUEUED
    assert submitted.task_version == 0
    assert submitted == registry.get_task(request.task_id)
    assert [(entry.task_id, entry.priority) for entry in queue.snapshot()] == [(request.task_id, 8)]
    request.payload["messages"].append("caller edit")
    submitted.request.payload["messages"].append("snapshot edit")
    assert service.get_task(request.task_id).request.payload == {"messages": ["original"]}


def test_duplicate_pending_submission_preserves_existing_entry_and_record(components):
    service, registry, queue = components
    original = service.submit_task(make_request())
    entry = queue.peek()

    with pytest.raises(TaskAlreadyQueued):
        service.submit_task(make_request(priority=10))

    assert queue.snapshot() == [entry]
    assert registry.get_task(original.task_id) == original


def test_duplicate_submission_after_claim_rolls_back_only_new_enqueue(components):
    service, registry, queue = components
    service.submit_task(make_request())
    claimed = service.claim_next_task()

    with pytest.raises(TaskAlreadyExists):
        service.submit_task(make_request(priority=10))

    assert queue.empty()
    assert registry.get_task(claimed.task_id) == claimed


def test_submit_compensates_registry_failure_without_removing_other_tasks(components, monkeypatch):
    service, registry, queue = components
    existing = service.submit_task(make_request("existing"))
    entry = queue.peek()

    def fail(record):
        assert record.status is TaskStatus.QUEUED
        assert queue.contains(record.task_id)
        raise RuntimeError("registry write failed")

    monkeypatch.setattr(registry, "create_task", fail)
    with pytest.raises(RuntimeError, match="registry write failed"):
        service.submit_task(make_request("rejected", 9))

    assert queue.snapshot() == [entry]
    assert service.list_tasks() == [existing]
    with pytest.raises(TaskNotFound):
        service.get_task("rejected")


def test_get_and_list_return_independent_snapshots_with_registry_filtering(components):
    service, registry, _ = components
    later_claim = service.submit_task(make_request("task-b", 3))
    first_claim = service.submit_task(make_request("task-a", 9))
    claimed = service.claim_next_task()

    assert claimed.task_id == first_claim.task_id
    assert service.get_task(later_claim.task_id) == later_claim
    assert service.list_tasks() == registry.list_tasks()
    assert service.list_tasks(status=TaskStatus.QUEUED) == [later_claim]
    assert service.list_tasks(status=TaskStatus.FILTERING) == [claimed]
    retrieved = service.get_task(later_claim.task_id)
    listed = service.list_tasks(TaskStatus.QUEUED)[0]
    retrieved.request.payload["messages"].append("get edit")
    listed.request.payload["messages"].append("list edit")
    assert service.get_task(later_claim.task_id) == later_claim
    with pytest.raises(TaskNotFound):
        service.get_task("missing")


def test_claim_respects_priority_fifo_and_returns_filtering_snapshots(components):
    service, registry, queue = components
    assert service.claim_next_task() is None
    for task_id, priority in [("low", 1), ("first-high", 10), ("second-high", 10), ("medium", 5)]:
        service.submit_task(make_request(task_id, priority))

    claimed = [service.claim_next_task() for _ in range(4)]

    assert [task.task_id for task in claimed] == ["first-high", "second-high", "medium", "low"]
    for task in claimed:
        assert task.status is TaskStatus.FILTERING
        assert task.task_version == 1
        assert registry.get_task(task.task_id) == task
    claimed[0].request.payload["messages"].append("claim edit")
    assert service.get_task("first-high").request.payload == {"messages": ["original"]}
    assert queue.empty()
    assert service.claim_next_task() is None


def test_claim_discards_missing_and_nonqueued_entries(components):
    service, registry, queue = components
    queue.enqueue("missing", 10)
    stale = service.submit_task(make_request("cancelled", 9))
    registry.transition_task(stale.task_id, 0, TaskStatus.CANCELLED)
    next_task = service.submit_task(make_request("next", 4))

    claimed = service.claim_next_task()

    assert claimed.task_id == next_task.task_id
    assert registry.get_task(stale.task_id).status is TaskStatus.CANCELLED
    assert queue.empty()
    assert service.claim_next_task() is None


def test_claim_uses_the_current_registry_version(components):
    service, registry, _ = components
    task = service.submit_task(make_request())
    modified = registry.update_task(task.task_id, 0, error_code="metadata-edit")

    claimed = service.claim_next_task()

    assert claimed.task_version == modified.task_version + 1
    assert claimed.status is TaskStatus.FILTERING
    assert claimed.error_code == "metadata-edit"


def test_failed_claim_preserves_original_queued_entry_and_fifo_position(components, monkeypatch):
    service, registry, queue = components
    first = service.submit_task(make_request("first"))
    service.submit_task(make_request("second"))
    original_entries = queue.snapshot()
    transition = registry.transition_task

    def conflict(task_id, expected_version, target_status, **changes):
        registry.update_task(task_id, expected_version, error_code="concurrent-edit")
        return transition(task_id, expected_version, target_status, **changes)

    with monkeypatch.context() as patch:
        patch.setattr(registry, "transition_task", conflict)
        with pytest.raises(TaskVersionConflict):
            service.claim_next_task()

    assert queue.snapshot() == original_entries
    record = service.get_task(first.task_id)
    assert record.status is TaskStatus.QUEUED
    assert record.task_version == 1
    claimed = service.claim_next_task()
    assert claimed.task_id == first.task_id
    assert claimed.task_version == 2


def test_claim_skips_a_task_that_is_cancelled_during_transition(components, monkeypatch):
    service, registry, queue = components
    stale = service.submit_task(make_request("stale", 10))
    next_task = service.submit_task(make_request("next", 5))
    transition = registry.transition_task

    def cancel_first(task_id, expected_version, target_status, **changes):
        if task_id == stale.task_id:
            transition(task_id, expected_version, TaskStatus.CANCELLED)
        return transition(task_id, expected_version, target_status, **changes)

    monkeypatch.setattr(registry, "transition_task", cancel_first)
    claimed = service.claim_next_task()

    assert claimed.task_id == next_task.task_id
    assert service.get_task(stale.task_id).status is TaskStatus.CANCELLED
    assert queue.empty()


def test_unexpected_claim_error_surfaces_and_retains_queued_work(components, monkeypatch):
    service, registry, queue = components
    submitted = service.submit_task(make_request())
    entry = queue.peek()

    def fail(*args, **kwargs):
        raise RuntimeError("unexpected transition failure")

    monkeypatch.setattr(registry, "transition_task", fail)
    with pytest.raises(RuntimeError, match="unexpected transition failure"):
        service.claim_next_task()

    assert queue.snapshot() == [entry]
    assert service.get_task(submitted.task_id) == submitted


def test_state_transitions_and_cancellation_are_delegated_to_registry(components, monkeypatch):
    service, registry, queue = components
    submitted = service.submit_task(make_request())
    transition = registry.transition_task
    calls = []

    def observe(task_id, expected_version, target_status, **changes):
        calls.append((task_id, expected_version, target_status, changes))
        return transition(task_id, expected_version, target_status, **changes)

    monkeypatch.setattr(registry, "transition_task", observe)
    filtering = service.transition_task(submitted.task_id, 0, TaskStatus.FILTERING)
    assert queue.empty()
    assert filtering.task_version == 1
    scheduled = service.transition_task(
        submitted.task_id, 1, TaskStatus.SCHEDULED,
        selected_node_id="worker-01", selected_trust_version=0,
    )
    cancelled = service.cancel_task(submitted.task_id, scheduled.task_version)

    assert cancelled.status is TaskStatus.CANCELLED
    assert cancelled.task_version == 3
    assert cancelled.finished_at is not None
    assert calls == [
        (submitted.task_id, 0, TaskStatus.FILTERING, {}),
        (submitted.task_id, 1, TaskStatus.SCHEDULED,
         {"selected_node_id": "worker-01", "selected_trust_version": 0}),
        (submitted.task_id, 2, TaskStatus.CANCELLED, {}),
    ]


def test_failed_transitions_preserve_pending_queue_and_registry_state(components):
    service, registry, queue = components
    submitted = service.submit_task(make_request())
    entry = queue.peek()

    with pytest.raises(TaskVersionConflict):
        service.cancel_task(submitted.task_id, 1)
    with pytest.raises(InvalidTaskTransition):
        service.transition_task(submitted.task_id, 0, TaskStatus.RUNNING)

    assert registry.get_task(submitted.task_id) == submitted
    assert queue.snapshot() == [entry]


def test_cancel_queued_task_removes_entry_and_prevents_claim(components):
    service, registry, queue = components
    submitted = service.submit_task(make_request())

    cancelled = service.cancel_task(submitted.task_id, submitted.task_version)

    assert cancelled.status is TaskStatus.CANCELLED
    assert cancelled.task_version == 1
    assert registry.get_task(submitted.task_id) == cancelled
    assert not queue.contains(submitted.task_id)
    assert service.claim_next_task() is None
    cancelled.request.payload["messages"].append("cancel edit")
    assert service.get_task(submitted.task_id).request.payload == {"messages": ["original"]}


def test_claim_waits_until_submission_has_a_registry_record(monkeypatch):
    registry = TaskRegistry()
    queue = TaskQueue()
    creating = Event()
    release_creation = Event()
    creation_finished = Event()
    claim_waiting = Event()
    real_lock = RLock()

    class ObservedLock:
        def __enter__(self):
            if current_thread().name.startswith("task-claimer") and not claim_waiting.is_set():
                acquired = real_lock.acquire(blocking=False)
                if acquired:
                    real_lock.release()
                claim_waiting.set()
                assert not acquired
            return real_lock.__enter__()

        def __exit__(self, *exc):
            return real_lock.__exit__(*exc)

    monkeypatch.setattr(service_module, "RLock", ObservedLock)
    service = TaskService(registry, queue)
    create = registry.create_task
    get = registry.get_task

    def paused_create(record):
        creating.set()
        assert release_creation.wait(TIMEOUT)
        created = create(record)
        creation_finished.set()
        return created

    def read(task_id):
        assert creation_finished.is_set()
        return get(task_id)

    monkeypatch.setattr(registry, "create_task", paused_create)
    monkeypatch.setattr(registry, "get_task", read)
    with ThreadPoolExecutor(max_workers=1) as submitter, ThreadPoolExecutor(
        max_workers=1, thread_name_prefix="task-claimer",
    ) as claimer:
        submitting = submitter.submit(service.submit_task, make_request())
        try:
            assert creating.wait(TIMEOUT)
            assert queue.qsize() == 1
            claiming = claimer.submit(service.claim_next_task)
            assert claim_waiting.wait(TIMEOUT)
        finally:
            release_creation.set()
        submitted = submitting.result(timeout=TIMEOUT)
        claimed = claiming.result(timeout=TIMEOUT)

    assert submitted.status is TaskStatus.QUEUED
    assert claimed.task_id == submitted.task_id
    assert claimed.status is TaskStatus.FILTERING
    assert queue.empty()


def test_concurrent_submissions_and_claims_return_each_task_once(components):
    service, registry, queue = components
    worker_count = 4
    rounds = 3
    ready = Barrier(worker_count, timeout=TIMEOUT)

    def submit_batch(worker):
        for index in range(rounds):
            ready.wait()
            service.submit_task(make_request(f"task-{worker}-{index}", priority=worker + 1))

    def claim_batch():
        claimed = []
        for _ in range(rounds):
            ready.wait()
            claimed.append(service.claim_next_task())
        return claimed

    with ThreadPoolExecutor(max_workers=worker_count) as workers:
        submissions = [workers.submit(submit_batch, worker) for worker in range(worker_count)]
        for submission in submissions:
            submission.result(timeout=TIMEOUT * 2)
        pending = queue.snapshot()
        claims = [workers.submit(claim_batch) for _ in range(worker_count)]
        batches = [claim.result(timeout=TIMEOUT * 2) for claim in claims]

    assert len(pending) == worker_count * rounds == len(registry.list_tasks())
    for index, batch in enumerate(zip(*batches, strict=True)):
        offset = index * worker_count
        assert {task.task_id for task in batch} == {
            entry.task_id for entry in pending[offset:offset + worker_count]
        }
    assert {task.status for task in registry.list_tasks()} == {TaskStatus.FILTERING}
    assert {task.task_version for task in registry.list_tasks()} == {1}
    assert queue.empty()


def test_concurrent_claim_and_cancel_respect_same_version(components):
    service, registry, queue = components
    submitted = service.submit_task(make_request())
    ready = Barrier(2, timeout=TIMEOUT)

    def claim():
        ready.wait()
        return service.claim_next_task()

    def cancel():
        ready.wait()
        try:
            return service.cancel_task(submitted.task_id, submitted.task_version)
        except TaskVersionConflict as error:
            return error

    with ThreadPoolExecutor(max_workers=2) as workers:
        claiming = workers.submit(claim)
        cancelling = workers.submit(cancel)
        claimed = claiming.result(timeout=TIMEOUT * 2)
        cancelled = cancelling.result(timeout=TIMEOUT * 2)

    stored = registry.get_task(submitted.task_id)
    assert stored.task_version == 1
    if isinstance(cancelled, TaskVersionConflict):
        assert claimed == stored
        assert stored.status is TaskStatus.FILTERING
        assert (cancelled.expected_version, cancelled.actual_version) == (0, 1)
    else:
        assert cancelled == stored
        assert stored.status is TaskStatus.CANCELLED
        assert claimed is None
    assert queue.empty()
