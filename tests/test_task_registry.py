from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from threading import Barrier

import pytest
from pydantic import BaseModel, ValidationError

from backend.models.result import TaskResult
from backend.models.task import TaskRequest, TaskStatus, TaskType
from backend.models.task_record import TaskRecord
from backend.tasks.registry import (
    TaskAlreadyExists,
    TaskNotFound,
    TaskRegistry,
    TaskVersionConflict,
)


CREATED_AT = datetime(2020, 1, 1, tzinfo=timezone.utc)
STARTED_AT = CREATED_AT + timedelta(seconds=1)


def make_record(
    task_id="task-a", *, status=TaskStatus.QUEUED, created_at=CREATED_AT, task_version=0,
):
    return TaskRecord(
        request=TaskRequest(
            task_id=task_id,
            task_type=TaskType.LLM_INFERENCE,
            payload={"messages": ["original message"]},
        ),
        status=status,
        created_at=created_at,
        updated_at=created_at,
        task_version=task_version,
    )


def make_completed_record(task_id="task-a"):
    return make_record(task_id).with_updates(
        status=TaskStatus.COMPLETED,
        result=TaskResult(
            task_id=task_id,
            status=TaskStatus.COMPLETED,
            success=True,
            output={"items": ["original result"]},
        ),
    )


def test_create_task_returns_an_independent_snapshot():
    registry = TaskRegistry()
    record = make_completed_record()

    created = registry.create_task(record)

    assert created == record
    assert created is not record
    created.request.payload["messages"].append("outside")
    created.result.output["items"].append("outside")
    assert registry.get_task(record.task_id) == record


def test_create_task_does_not_retain_input_aliases():
    registry = TaskRegistry()
    record = make_completed_record()
    stored = registry.create_task(record)

    record.request.task_id = "changed-id"
    record.request.payload["messages"].append("changed input")
    record.result.output["items"].append("changed output")

    assert registry.get_task(stored.task_id) == stored


def test_duplicate_task_id_is_rejected_without_replacing_the_record():
    registry = TaskRegistry()
    stored = registry.create_task(make_record())

    with pytest.raises(TaskAlreadyExists) as error:
        registry.create_task(make_record(status=TaskStatus.FAILED))

    assert error.value.task_id == stored.task_id
    assert registry.get_task(stored.task_id) == stored


def test_get_task_returns_an_independent_snapshot():
    registry = TaskRegistry()
    stored = registry.create_task(make_completed_record())

    retrieved = registry.get_task(stored.task_id)

    assert retrieved == stored
    retrieved.request.payload["messages"].append("different message")
    retrieved.result.output["items"].append("different result")
    retrieved.error_code = "changed-on-caller"
    assert registry.get_task(stored.task_id) == stored


def test_get_task_raises_for_an_unknown_id():
    with pytest.raises(TaskNotFound) as error:
        TaskRegistry().get_task("missing-task")

    assert error.value.task_id == "missing-task"


def test_list_tasks_orders_by_created_at_then_task_id_and_filters_by_status():
    registry = TaskRegistry()
    assert registry.list_tasks() == []
    first = registry.create_task(make_record("task-z"))
    later = CREATED_AT + timedelta(seconds=1)
    third = registry.create_task(make_record("task-b", created_at=later))
    second = registry.create_task(
        make_record("task-a", status=TaskStatus.RUNNING, created_at=later)
    )

    assert registry.list_tasks() == [first, second, third]
    assert registry.list_tasks(status=TaskStatus.QUEUED) == [first, third]
    assert registry.list_tasks(status=TaskStatus.RUNNING) == [second]
    assert registry.list_tasks(status=TaskStatus.FAILED) == []


def test_list_tasks_returns_independent_snapshots():
    registry = TaskRegistry()
    stored = registry.create_task(make_completed_record())

    listed = registry.list_tasks(status=TaskStatus.COMPLETED)
    listed[0].request.payload["messages"].append("changed through list")
    listed[0].result.output["items"].append("changed through list")
    listed.clear()

    assert registry.list_tasks() == [stored]


def test_update_task_commits_related_fields_and_increments_version_once():
    registry = TaskRegistry()
    original = registry.create_task(make_record(task_version=4))

    updated = registry.update_task(
        original.task_id,
        expected_version=4,
        status=TaskStatus.SCHEDULED,
        selected_node_id="worker-01",
        selected_trust_version=0,
    )

    assert updated.status is TaskStatus.SCHEDULED
    assert (updated.selected_node_id, updated.selected_trust_version) == ("worker-01", 0)
    assert updated.task_version == 5
    assert updated.updated_at > original.updated_at
    assert updated.updated_at.utcoffset() == timedelta(0)
    assert updated.created_at == original.created_at
    assert updated.request == original.request
    assert registry.get_task(original.task_id) == updated
    assert original.task_version == 4
    assert original.selected_node_id is None


def test_update_task_rejects_a_stale_version():
    registry = TaskRegistry()
    task = registry.create_task(make_record())
    winner = registry.update_task(task.task_id, expected_version=0, status=TaskStatus.RUNNING)

    with pytest.raises(TaskVersionConflict) as error:
        registry.update_task(task.task_id, expected_version=0, status=TaskStatus.CANCELLED)

    assert error.value.task_id == task.task_id
    assert error.value.expected_version == 0
    assert error.value.actual_version == 1
    assert registry.get_task(task.task_id) == winner


def test_update_task_raises_for_an_unknown_id():
    with pytest.raises(TaskNotFound) as error:
        TaskRegistry().update_task("missing-task", expected_version=0, status=TaskStatus.RUNNING)

    assert error.value.task_id == "missing-task"


@pytest.mark.parametrize(
    "invalid_changes",
    [
        {"selected_node_id": "worker-01"},
        {
            "result": TaskResult(task_id="other-task", status=TaskStatus.COMPLETED, success=True),
        },
        {"unknown_field": "unknown"},
    ],
    ids=["incomplete-node-pair", "wrong-result-task", "unknown-field"],
)
def test_invalid_update_preserves_entire_record_and_version(invalid_changes):
    registry = TaskRegistry()
    original = registry.create_task(make_record())

    with pytest.raises(ValidationError):
        registry.update_task(
            original.task_id, expected_version=0, status=TaskStatus.RUNNING, **invalid_changes,
        )

    assert registry.get_task(original.task_id) == original
    assert registry.update_task(original.task_id, expected_version=0).task_version == 1


def test_failed_update_does_not_publish_changes_to_working_data(monkeypatch):
    registry = TaskRegistry()
    original = registry.create_task(make_record())

    def fail_validation(working, **changes):
        working.request.payload["messages"].append("changed during validation")
        raise ValueError("simulated validation failure")

    monkeypatch.setattr(TaskRecord, "with_updates", fail_validation)

    with pytest.raises(ValueError, match="simulated validation failure"):
        registry.update_task(original.task_id, expected_version=0, status=TaskStatus.RUNNING)

    assert registry.get_task(original.task_id) == original


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("request", TaskRequest(task_id="other-task", task_type=TaskType.LLM_INFERENCE)),
        ("created_at", STARTED_AT),
        ("updated_at", STARTED_AT),
        ("task_version", 99),
    ],
)
def test_update_task_rejects_protected_fields(field, value):
    registry = TaskRegistry()
    original = registry.create_task(make_record())

    with pytest.raises(ValueError, match=field):
        registry.update_task(original.task_id, expected_version=0, **{field: value})

    assert registry.get_task(original.task_id) == original


@pytest.mark.parametrize("invalid_version", [-1, False, "0", 0.0])
def test_update_task_rejects_invalid_version_arguments(invalid_version):
    registry = TaskRegistry()
    original = registry.create_task(make_record())

    with pytest.raises(ValueError) as error:
        registry.update_task(original.task_id, expected_version=invalid_version)

    assert not isinstance(error.value, TaskVersionConflict)
    assert registry.get_task(original.task_id) == original


def test_updated_result_is_detached_from_update_input_and_returned_record():
    registry = TaskRegistry()
    original = registry.create_task(make_record())
    result = TaskResult(
        task_id=original.task_id,
        status=TaskStatus.COMPLETED,
        success=True,
        output={"items": ["original result"]},
    )

    updated = registry.update_task(
        original.task_id, expected_version=0, status=TaskStatus.COMPLETED, result=result,
    )
    result.output["items"].append("changed input")
    updated.result.output["items"].append("changed returned result")
    updated.request.payload["messages"].append("changed returned request")

    stored = registry.get_task(original.task_id)
    assert stored.result.output == {"items": ["original result"]}
    assert stored.request.payload == original.request.payload


def test_update_preserves_model_values_in_unchanged_payload_and_output():
    class Message(BaseModel):
        items: list[str]

    registry = TaskRegistry()
    record = make_completed_record()
    record.request.payload = Message(items=["input"])
    record.result.output = Message(items=["output"])
    registry.create_task(record)

    updated = registry.update_task(record.task_id, expected_version=0, finished_at=STARTED_AT)

    assert updated.request.payload == Message(items=["input"])
    assert updated.result.output == Message(items=["output"])
    assert registry.get_task(record.task_id) == updated


def test_concurrent_updates_of_one_task_allow_one_winner_and_preserve_changes_on_retry():
    registry = TaskRegistry()
    task = registry.create_task(make_record())
    start = Barrier(2, timeout=5)
    updates = [{"status": TaskStatus.RUNNING}, {"started_at": STARTED_AT}]

    def attempt(changes):
        start.wait()
        try:
            return registry.update_task(task.task_id, expected_version=0, **changes)
        except TaskVersionConflict as error:
            return error

    with ThreadPoolExecutor(max_workers=2) as workers:
        futures = [workers.submit(attempt, changes) for changes in updates]
        results = [future.result(timeout=10) for future in futures]

    winners = [result for result in results if isinstance(result, TaskRecord)]
    losers = [
        (result, changes) for result, changes in zip(results, updates, strict=True)
        if isinstance(result, TaskVersionConflict)
    ]
    assert len(winners) == 1
    assert len(losers) == 1
    winner = winners[0]
    conflict, losing_changes = losers[0]
    assert conflict.task_id == task.task_id
    assert (conflict.expected_version, conflict.actual_version) == (0, 1)
    assert winner.task_version == 1
    assert registry.get_task(task.task_id) == winner

    retried = registry.update_task(
        task.task_id, expected_version=conflict.actual_version, **losing_changes,
    )
    assert retried.task_version == 2
    assert retried.status is TaskStatus.RUNNING
    assert retried.started_at == STARTED_AT
    assert registry.get_task(task.task_id) == retried


def test_different_tasks_can_run_update_validation_independently(monkeypatch):
    registry = TaskRegistry()
    first = registry.create_task(make_record("task-a"))
    second = registry.create_task(make_record("task-b"))
    validating = Barrier(2, timeout=5)
    with_updates = TaskRecord.with_updates

    def synchronize_validation(record, **changes):
        validating.wait()
        return with_updates(record, **changes)

    monkeypatch.setattr(TaskRecord, "with_updates", synchronize_validation)

    with ThreadPoolExecutor(max_workers=2) as workers:
        first_update = workers.submit(
            registry.update_task, first.task_id, expected_version=0, status=TaskStatus.RUNNING,
        )
        second_update = workers.submit(
            registry.update_task, second.task_id, expected_version=0, status=TaskStatus.CANCELLED,
        )
        updated_first = first_update.result(timeout=10)
        updated_second = second_update.result(timeout=10)

    assert updated_first.task_version == updated_second.task_version == 1
    assert updated_first.status is TaskStatus.RUNNING
    assert updated_second.status is TaskStatus.CANCELLED
    assert registry.get_task(first.task_id) == updated_first
    assert registry.get_task(second.task_id) == updated_second
