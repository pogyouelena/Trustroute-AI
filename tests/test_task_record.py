
from datetime import datetime

import pytest
from pydantic import ValidationError

from backend.models.task import TaskRequest, TaskStatus, TaskType
from backend.models.result import TaskResult
from backend.models.task_record import TaskRecord


def make_request():
    return TaskRequest(
        task_type=TaskType.LLM_INFERENCE,
    )


def test_task_record_default_values():

    request = make_request()
    record = TaskRecord(request=request)

    assert record.task_id == request.task_id
    assert record.status == TaskStatus.QUEUED
    assert record.task_version == 0

    assert record.selected_node_id is None
    assert record.selected_trust_version is None
    assert record.result is None

    assert record.created_at.tzinfo is not None
    assert record.updated_at.tzinfo is not None


def test_task_record_rejects_unknown_fields():

    with pytest.raises(ValidationError):
        TaskRecord(
            request=make_request(),
            unknown_field="invalid",
        )


@pytest.mark.parametrize(
    "field",
    [
        "created_at",
        "updated_at",
        "started_at",
        "finished_at",
    ],
)
def test_timestamps_must_be_timezone_aware(field):

    with pytest.raises(ValidationError):
        TaskRecord(
            request=make_request(),
            **{field: datetime(2026, 12, 6)},
        )


@pytest.mark.parametrize(
    ("node_id", "trust_version"),
    [
        ("worker-01", None),
        (None, 0),
    ],
)
def test_selected_node_and_trust_version_must_match(
    node_id,
    trust_version,
):

    with pytest.raises(ValidationError):
        TaskRecord(
            request=make_request(),
            selected_node_id=node_id,
            selected_trust_version=trust_version,
        )


def test_negative_trust_version_rejected():

    with pytest.raises(ValidationError):
        TaskRecord(
            request=make_request(),
            selected_node_id="worker-01",
            selected_trust_version=-1,
        )


def test_negative_task_version_rejected():

    with pytest.raises(ValidationError):
        TaskRecord(
            request=make_request(),
            task_version=-1,
        )


def test_result_must_belong_to_same_task():

    result = TaskResult(
        task_id="another-task",
        status=TaskStatus.COMPLETED,
        success=True,
    )

    with pytest.raises(ValidationError):
        TaskRecord(
            request=make_request(),
            result=result,
        )


def test_result_node_must_match_selected_node():

    request = make_request()

    result = TaskResult(
        task_id=request.task_id,
        node_id="worker-02",
        status=TaskStatus.COMPLETED,
        success=True,
    )

    with pytest.raises(ValidationError):
        TaskRecord(
            request=request,
            selected_node_id="worker-01",
            selected_trust_version=0,
            result=result,
        )


def test_valid_task_record_with_result():

    request = make_request()

    result = TaskResult(
        task_id=request.task_id,
        node_id="worker-01",
        status=TaskStatus.COMPLETED,
        success=True,
    )

    record = TaskRecord(
        request=request,
        status=TaskStatus.COMPLETED,
        selected_node_id="worker-01",
        selected_trust_version=3,
        result=result,
    )

    assert record.task_id == request.task_id
    assert record.selected_node_id == "worker-01"
    assert record.selected_trust_version == 3
    assert record.result.success is True


def test_task_record_atomic_update():

    record = TaskRecord(request=make_request())

    updated = record.with_updates(
        selected_node_id="worker-01",
        selected_trust_version=3,
        task_version=1,
    )

    assert record.selected_node_id is None
    assert record.selected_trust_version is None
    assert record.task_version == 0

    assert updated.selected_node_id == "worker-01"
    assert updated.selected_trust_version == 3
    assert updated.task_version == 1


def test_task_record_atomic_update_rejects_inconsistent_state():

    record = TaskRecord(request=make_request())

    with pytest.raises(ValidationError):
        record.with_updates(
            selected_node_id="worker-01",
        )

    assert record.selected_node_id is None
    assert record.selected_trust_version is None


def test_task_record_atomic_update_preserves_task_identity():

    record = TaskRecord(request=make_request())

    updated = record.with_updates(
        status=TaskStatus.SCHEDULED,
        selected_node_id="worker-01",
        selected_trust_version=5,
        task_version=1,
    )

    assert updated.task_id == record.task_id
