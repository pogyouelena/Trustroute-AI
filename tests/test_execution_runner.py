from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from threading import get_ident
from unittest.mock import Mock, call

import anyio
import pytest

from backend.models.execution import AttemptStatus
from backend.models.identity import NodeIdentity, NodeType
from backend.models.runtime_state import ResourceSnapshot
from backend.models.task import TaskRequest, TaskStatus, TaskType
from backend.models.trust_state import DataClassification
from backend.nodes.registry import NodeRegistry
from backend.scheduler.engine import SchedulerEngine
from backend.scheduler.router import SchedulerRouter
from backend.scheduler.scorer import SchedulerScorer
from backend.services.attempt_registry import AttemptRegistry
from backend.services.execution import ExecutionDispatcher
from backend.services.execution_runner import ExecutionRunner
from backend.tasks.registry import TaskRegistry
from backend.tasks.service import TaskService
from backend.tasks.task_queue import TaskQueue


LOGGER = "backend.services.execution_runner"
WORKER_ID = "worker-runner"


@dataclass
class Clock:
    now: datetime

    def __call__(self) -> datetime:
        return self.now


@pytest.fixture
def anyio_backend():
    return "asyncio"


@pytest.fixture
def execution():
    clock = Clock(datetime.now(timezone.utc))
    tasks = TaskService(TaskRegistry(), TaskQueue())
    nodes = NodeRegistry(clock=lambda: 0.0)
    attempts = AttemptRegistry()
    dispatcher = ExecutionDispatcher(
        tasks, nodes, SchedulerEngine(), SchedulerScorer(), SchedulerRouter(), attempts, clock,
    )
    node = nodes.register(NodeIdentity(
        node_id=WORKER_ID,
        name="Runner Worker",
        node_type=NodeType.EDGE_WORKER,
        endpoint="http://127.0.0.1:9001",
        capabilities=["classification"],
    ))
    nodes.approve_node(
        WORKER_ID,
        expected_version=node.trust.version,
        approved_by="test-admin",
        allowed_data_classes=[DataClassification.PUBLIC],
        expires_at=clock.now + timedelta(hours=1),
    )
    nodes.update_runtime(WORKER_ID, ResourceSnapshot(
        gpu_metrics_available=False,
        cpu_usage=12,
        memory_usage=18,
        latency_ms=12,
        collected_at=clock.now,
    ))
    return dispatcher, tasks, clock


def submit(tasks: TaskService, priority: int = 5) -> str:
    task = tasks.submit_task(TaskRequest(
        task_type=TaskType.CLASSIFICATION,
        required_capabilities=["classification"],
        priority=priority,
    ))
    return task.task_id


@pytest.mark.anyio
async def test_tick_expires_first_and_workers_stop_at_empty_queue_off_event_loop():
    loop_thread = get_ident()
    worker_threads = []

    def observe_thread():
        worker_threads.append(get_ident())

    dispatcher = Mock(spec=ExecutionDispatcher)
    dispatcher.expire_attempts.side_effect = observe_thread
    dispatcher.schedule_next.side_effect = observe_thread
    runner = ExecutionRunner(dispatcher, max_tasks_per_tick=3)

    assert await runner.tick() is True

    assert dispatcher.mock_calls == [call.expire_attempts(), call.schedule_next()]
    assert len(worker_threads) == 2
    assert loop_thread not in worker_threads


@pytest.mark.anyio
async def test_tick_schedules_tasks_submitted_between_ticks(execution):
    dispatcher, tasks, _ = execution
    runner = ExecutionRunner(dispatcher)

    first = submit(tasks)
    assert await runner.tick() is True
    assert tasks.get_task(first).status is TaskStatus.SCHEDULED

    second = submit(tasks)
    assert tasks.get_task(second).status is TaskStatus.QUEUED
    assert await runner.tick() is True
    assert tasks.get_task(second).status is TaskStatus.SCHEDULED


@pytest.mark.anyio
async def test_tick_limits_claims_and_preserves_priority_fifo(execution, monkeypatch):
    dispatcher, tasks, _ = execution
    runner = ExecutionRunner(dispatcher, max_tasks_per_tick=2)
    low = submit(tasks, priority=1)
    high_first = submit(tasks, priority=10)
    high_second = submit(tasks, priority=10)
    middle = submit(tasks, priority=5)
    schedule_next = dispatcher.schedule_next
    scheduled = []

    def observe_schedule():
        task = schedule_next()
        scheduled.append(task.task_id if task is not None else None)
        return task

    monkeypatch.setattr(dispatcher, "schedule_next", observe_schedule)

    assert await runner.tick() is True
    assert scheduled == [high_first, high_second]
    assert tasks.get_task(low).status is TaskStatus.QUEUED
    assert tasks.get_task(middle).status is TaskStatus.QUEUED

    assert await runner.tick() is True
    assert scheduled == [high_first, high_second, middle, low]
    assert all(tasks.get_task(task_id).status is TaskStatus.SCHEDULED for task_id in scheduled)


@pytest.mark.anyio
async def test_tick_expires_offered_and_running_attempts_at_exact_deadline(execution):
    dispatcher, tasks, clock = execution
    runner = ExecutionRunner(dispatcher)

    offered_id = submit(tasks)
    running_id = submit(tasks)
    assert await runner.tick() is True
    offer = dispatcher.get_offer(running_id)
    assert offer is not None
    dispatcher.start(running_id, offer.attempt_id, offer.worker_id)

    clock.now += timedelta(seconds=1)
    later_id = submit(tasks)
    assert await runner.tick() is True

    clock.now = offer.expires_at - timedelta(microseconds=1)
    assert await runner.tick() is True
    assert dispatcher.get_execution_snapshot(offered_id).attempt.status is AttemptStatus.OFFERED
    assert dispatcher.get_execution_snapshot(running_id).attempt.status is AttemptStatus.RUNNING

    clock.now = offer.expires_at
    assert await runner.tick() is True

    expired = [dispatcher.get_execution_snapshot(task_id) for task_id in (offered_id, running_id)]
    for snapshot in expired:
        assert snapshot.attempt.status is AttemptStatus.EXPIRED
        assert snapshot.attempt.finished_at == offer.expires_at
        assert snapshot.task.status is TaskStatus.FAILED
        assert snapshot.task.error_code == "execution_timeout"
    assert dispatcher.get_execution_snapshot(later_id).attempt.status is AttemptStatus.OFFERED
    assert tasks.get_task(later_id).status is TaskStatus.SCHEDULED

    assert await runner.tick() is True
    assert [dispatcher.get_execution_snapshot(task_id) for task_id in (offered_id, running_id)] == expired


@pytest.mark.anyio
@pytest.mark.parametrize("operation", ["expire_attempts", "schedule_next"])
async def test_tick_logs_dispatch_failure_and_allows_later_ticks(operation, caplog):
    dispatcher = Mock(spec=ExecutionDispatcher)
    dispatcher.expire_attempts.return_value = []
    dispatcher.schedule_next.return_value = None
    failed_call = getattr(dispatcher, operation)
    failed_call.side_effect = RuntimeError("sensitive exception detail")
    runner = ExecutionRunner(dispatcher, max_tasks_per_tick=3)

    with caplog.at_level("WARNING", logger=LOGGER):
        assert await runner.tick() is False

    assert dispatcher.mock_calls == [call.expire_attempts(), call.schedule_next()]
    [record] = [
        record for record in caplog.records
        if getattr(record, "execution_operation", None) == operation
    ]
    assert record.error_type == "RuntimeError"
    assert "sensitive exception detail" not in caplog.text

    failed_call.side_effect = None
    assert await runner.tick() is True
    assert dispatcher.mock_calls == [call.expire_attempts(), call.schedule_next()] * 2


@pytest.mark.anyio
async def test_recovered_tick_does_not_retry_failed_or_rejected_tasks(execution, monkeypatch):
    dispatcher, tasks, _ = execution
    runner = ExecutionRunner(dispatcher)
    failed_id = submit(tasks)
    rejected = tasks.submit_task(TaskRequest(
        task_type=TaskType.CLASSIFICATION,
        required_capabilities=["unavailable-capability"],
    ))
    next_id = submit(tasks)
    scheduler = dispatcher._scheduler
    evaluate = scheduler.evaluate

    def fail_scheduling(*args, **kwargs):
        raise RuntimeError("scheduler failed")

    monkeypatch.setattr(scheduler, "evaluate", fail_scheduling)
    assert await runner.tick() is False
    failed = tasks.get_task(failed_id)
    assert failed.status is TaskStatus.FAILED
    assert failed.error_code == "scheduler_failure"
    assert tasks.get_task(rejected.task_id).status is TaskStatus.QUEUED

    monkeypatch.setattr(scheduler, "evaluate", evaluate)
    assert await runner.tick() is True
    rejected = tasks.get_task(rejected.task_id)
    assert rejected.status is TaskStatus.REJECTED
    assert tasks.get_task(next_id).status is TaskStatus.SCHEDULED

    assert await runner.tick() is True
    assert tasks.get_task(failed_id) == failed
    assert tasks.get_task(rejected.task_id) == rejected


@pytest.mark.anyio
async def test_run_backs_off_to_a_cap_then_resets_after_recovery(monkeypatch, caplog):
    dispatcher = Mock(spec=ExecutionDispatcher)
    dispatcher.expire_attempts.return_value = []
    dispatcher.schedule_next.side_effect = [RuntimeError()] * 6 + [None]
    runner = ExecutionRunner(dispatcher, tick_interval=4.0)
    delays = []

    async def control_wait(delay):
        delays.append(delay)
        assert len(delays) <= 8
        if len(delays) == 8:
            runner.request_stop()

    monkeypatch.setattr(runner, "_wait_for_next_tick", control_wait)

    with caplog.at_level("WARNING", logger=LOGGER), anyio.fail_after(5):
        await runner.run()

    assert delays == [4.0, 8.0, 16.0, 30.0, 30.0, 30.0, 30.0, 4.0]
    assert dispatcher.schedule_next.call_count == dispatcher.expire_attempts.call_count == 7
    backoffs = [record for record in caplog.records if hasattr(record, "retry_delay_seconds")]
    assert [record.retry_delay_seconds for record in backoffs] == delays[1:-1]
    assert [record.consecutive_failed_ticks for record in backoffs] == list(range(1, 7))
