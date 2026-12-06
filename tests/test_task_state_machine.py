from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from itertools import product
from threading import Barrier

import pytest
from pydantic import ValidationError

from backend.models.result import TaskResult
from backend.models.task import TaskRequest, TaskStatus, TaskType
from backend.models.task_record import TaskRecord
from backend.tasks.registry import TaskNotFound, TaskRegistry, TaskVersionConflict
from backend.tasks.state_machine import InvalidTaskTransition


CREATED_AT = datetime(2020, 1, 1, tzinfo=timezone.utc)
STARTED_AT = CREATED_AT + timedelta(seconds=1)
TERMINAL_STATES = {
    TaskStatus.COMPLETED, TaskStatus.FAILED, TaskStatus.REJECTED, TaskStatus.CANCELLED,
}
ALLOWED_TRANSITIONS = {
    TaskStatus.QUEUED: {TaskStatus.FILTERING, TaskStatus.CANCELLED},
    TaskStatus.FILTERING: {
        TaskStatus.SCHEDULED, TaskStatus.REJECTED, TaskStatus.FAILED, TaskStatus.CANCELLED,
    },
    TaskStatus.SCHEDULED: {TaskStatus.RUNNING, TaskStatus.FAILED, TaskStatus.CANCELLED},
    TaskStatus.RUNNING: {TaskStatus.COMPLETED, TaskStatus.FAILED, TaskStatus.CANCELLED},
}
ALLOWED_PAIRS = []
FORBIDDEN_PAIRS = []
for current, target in product(TaskStatus, repeat=2):
    case = pytest.param(current, target, id=f"{current.value}-to-{target.value}")
    if target in ALLOWED_TRANSITIONS.get(current, ()):
        ALLOWED_PAIRS.append(case)
    else:
        FORBIDDEN_PAIRS.append(case)


@pytest.fixture
def create_task():
    registry = TaskRegistry()

    def register(status=TaskStatus.QUEUED, *, assigned=True, version=0):
        record = registry.create_task(TaskRecord(
            request=TaskRequest(
                task_id="task-01",
                task_type=TaskType.LLM_INFERENCE,
                payload={"messages": ["original message"]},
            ),
            status=status,
            created_at=CREATED_AT,
            updated_at=CREATED_AT,
            started_at=STARTED_AT if status is TaskStatus.RUNNING else None,
            selected_node_id="worker-01" if assigned else None,
            selected_trust_version=0 if assigned else None,
            task_version=version,
        ))
        return registry, record

    return register


@pytest.mark.parametrize(("current", "target"), ALLOWED_PAIRS)
def test_allowed_transition_commits_lifecycle_metadata(current, target, create_task):
    assigned = current in {TaskStatus.SCHEDULED, TaskStatus.RUNNING} or target is TaskStatus.SCHEDULED
    registry, original = create_task(current, assigned=assigned, version=4)

    updated = registry.transition_task(original.task_id, 4, target)

    assert updated.status is target
    assert updated.task_version == 5
    assert updated.updated_at > original.updated_at
    assert updated.updated_at.utcoffset() == timedelta(0)
    assert updated.created_at == original.created_at
    assert updated.request == original.request
    assert updated.selected_node_id == original.selected_node_id
    assert updated.selected_trust_version == original.selected_trust_version
    assert updated.started_at == (
        updated.updated_at if target is TaskStatus.RUNNING else original.started_at
    )
    assert updated.finished_at == (
        updated.updated_at if target in TERMINAL_STATES else original.finished_at
    )
    assert registry.get_task(original.task_id) == updated
    assert original.status is current
    assert original.task_version == 4


@pytest.mark.parametrize(("current", "target"), FORBIDDEN_PAIRS)
def test_invalid_transition_preserves_record_and_reports_both_statuses(
    current, target, create_task,
):
    registry, original = create_task(current)

    with pytest.raises(InvalidTaskTransition) as error:
        registry.transition_task(original.task_id, 0, target)

    assert error.value.task_id == original.task_id
    assert error.value.current_status is current
    assert error.value.target_status is target
    assert registry.get_task(original.task_id) == original


@pytest.mark.parametrize("target", ["unknown-status", None])
def test_unknown_status_does_not_commit_a_transition(target, create_task):
    registry, original = create_task()

    with pytest.raises(InvalidTaskTransition) as error:
        registry.transition_task(original.task_id, 0, target)

    assert error.value.target_status == target
    assert registry.get_task(original.task_id) == original


@pytest.mark.parametrize("status", [TaskStatus.QUEUED, TaskStatus.FILTERING])
def test_update_task_cannot_write_status_directly(status, create_task):
    registry, original = create_task()

    with pytest.raises(ValueError):
        registry.update_task(original.task_id, 0, status=status)

    assert registry.get_task(original.task_id) == original


@pytest.mark.parametrize(
    "changes",
    [{}, {"selected_node_id": "worker-01"}, {"selected_trust_version": 0}],
    ids=["neither", "node-only", "version-only"],
)
def test_scheduling_requires_both_selection_fields(changes, create_task):
    registry, original = create_task(TaskStatus.FILTERING, assigned=False)

    with pytest.raises(InvalidTaskTransition):
        registry.transition_task(original.task_id, 0, TaskStatus.SCHEDULED, **changes)

    assert registry.get_task(original.task_id) == original


def test_scheduling_can_record_the_initial_selection_atomically(create_task):
    registry, original = create_task(TaskStatus.FILTERING, assigned=False)

    updated = registry.transition_task(
        original.task_id, 0, TaskStatus.SCHEDULED,
        selected_node_id="worker-01", selected_trust_version=0,
    )

    assert (updated.selected_node_id, updated.selected_trust_version) == ("worker-01", 0)
    assert updated.status is TaskStatus.SCHEDULED
    assert updated.task_version == 1
    assert registry.get_task(original.task_id) == updated


@pytest.mark.parametrize(
    "changes",
    [
        {"selected_node_id": "worker-02"},
        {"selected_trust_version": 1},
        {"selected_node_id": None, "selected_trust_version": None},
    ],
    ids=["different-node", "different-version", "clear-pair"],
)
def test_transition_cannot_change_an_existing_selection(changes, create_task):
    registry, original = create_task(TaskStatus.SCHEDULED)

    with pytest.raises(InvalidTaskTransition):
        registry.transition_task(original.task_id, 0, TaskStatus.RUNNING, **changes)

    assert registry.get_task(original.task_id) == original


@pytest.mark.parametrize("field", ["started_at", "finished_at"])
def test_transition_rejects_caller_supplied_lifecycle_timestamps(field, create_task):
    registry, original = create_task(TaskStatus.SCHEDULED)

    with pytest.raises(ValueError):
        registry.transition_task(
            original.task_id, 0, TaskStatus.RUNNING, **{field: STARTED_AT},
        )

    assert registry.get_task(original.task_id) == original


def test_stale_version_takes_precedence_over_transition_validation(create_task):
    registry, original = create_task(version=2)

    with pytest.raises(TaskVersionConflict) as error:
        registry.transition_task(original.task_id, 1, TaskStatus.COMPLETED)

    assert (error.value.expected_version, error.value.actual_version) == (1, 2)
    assert registry.get_task(original.task_id) == original


def test_unknown_task_cannot_transition():
    with pytest.raises(TaskNotFound):
        TaskRegistry().transition_task("missing-task", 0, TaskStatus.FILTERING)


def test_invalid_result_rolls_back_a_legal_transition(create_task):
    registry, original = create_task(TaskStatus.RUNNING)
    bad_result = TaskResult(task_id="different-task", status=TaskStatus.COMPLETED, success=True)

    with pytest.raises(ValidationError):
        registry.transition_task(original.task_id, 0, TaskStatus.COMPLETED, result=bad_result)

    assert registry.get_task(original.task_id) == original
    assert registry.transition_task(original.task_id, 0, TaskStatus.COMPLETED).task_version == 1


def test_transition_copies_result_input_and_returns_a_deep_snapshot(create_task):
    registry, original = create_task(TaskStatus.RUNNING)
    result = TaskResult(
        task_id=original.task_id,
        node_id=original.selected_node_id,
        status=TaskStatus.COMPLETED,
        success=True,
        output={"answers": ["answer"]},
    )

    updated = registry.transition_task(original.task_id, 0, TaskStatus.COMPLETED, result=result)
    updated.request.payload["messages"].append("changed snapshot")
    updated.result.output["answers"].append("changed snapshot")
    result.output["answers"].append("changed input")

    stored = registry.get_task(original.task_id)
    assert stored.request.payload == {"messages": ["original message"]}
    assert stored.result.output == {"answers": ["answer"]}


def test_concurrent_transitions_with_same_version_commit_exactly_once(create_task):
    registry, original = create_task()
    start = Barrier(2, timeout=5)

    def attempt(target):
        start.wait()
        try:
            return registry.transition_task(original.task_id, 0, target)
        except TaskVersionConflict as error:
            return error

    with ThreadPoolExecutor(max_workers=2) as workers:
        futures = [workers.submit(attempt, target) for target in (
            TaskStatus.FILTERING, TaskStatus.CANCELLED,
        )]
        results = [future.result(timeout=10) for future in futures]

    winners = [result for result in results if isinstance(result, TaskRecord)]
    conflicts = [result for result in results if isinstance(result, TaskVersionConflict)]
    assert len(winners) == len(conflicts) == 1
    assert winners[0].task_version == 1
    assert registry.get_task(original.task_id) == winners[0]
    assert (conflicts[0].expected_version, conflicts[0].actual_version) == (0, 1)
