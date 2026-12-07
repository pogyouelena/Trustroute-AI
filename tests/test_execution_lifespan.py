from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from threading import Event, get_ident
from typing import Annotated

import anyio
import pytest
from fastapi import Depends, FastAPI
from fastapi.testclient import TestClient

from backend.api.dependencies import get_execution_dispatcher, get_task_service
from backend.main import create_app
from backend.models.identity import NodeIdentity, NodeType
from backend.models.runtime_state import ResourceSnapshot
from backend.models.task import TaskRequest, TaskStatus, TaskType
from backend.models.trust_state import DataClassification
from backend.nodes.registry import NodeRegistry
from backend.services.execution import ExecutionDispatcher
from backend.services.execution_runner import ExecutionRunner
from backend.tasks.registry import TaskNotFound
from backend.tasks.service import TaskService


WORKER_ID = "lifespan-worker"
TASK_SERVICE_PROBE = "/_test/task-service"
DISPATCHER_PROBE = "/_test/execution-dispatcher"
IDLE_INTERVAL = 3600.0
WATCHDOG_TIMEOUT = 5.0


@pytest.fixture
def app() -> FastAPI:
    controller = create_app(node_secrets={}, execution_tick_interval=IDLE_INTERVAL)

    @controller.get(TASK_SERVICE_PROBE)
    def task_service_probe(service: Annotated[TaskService, Depends(get_task_service)]):
        return {"instance": id(service)}

    @controller.get(DISPATCHER_PROBE)
    def dispatcher_probe(dispatcher: Annotated[ExecutionDispatcher, Depends(get_execution_dispatcher)]):
        return {"instance": id(dispatcher)}

    return controller


def register_ready_worker(registry: NodeRegistry) -> None:
    now = datetime.now(timezone.utc)
    node = registry.register(NodeIdentity(
        node_id=WORKER_ID,
        name="Lifespan Worker",
        node_type=NodeType.EDGE_WORKER,
        endpoint="http://127.0.0.1:9001",
        capabilities=["classification"],
    ))
    registry.approve_node(
        WORKER_ID,
        expected_version=node.trust.version,
        approved_by="test-admin",
        allowed_data_classes=[DataClassification.PUBLIC],
        expires_at=now + timedelta(hours=1),
    )
    registry.update_runtime(WORKER_ID, ResourceSnapshot(
        gpu_metrics_available=False,
        cpu_usage=12,
        memory_usage=18,
        latency_ms=12,
        collected_at=now,
    ))


def test_lifespan_publishes_shared_services_and_dependencies_reuse_them(app):
    assert not hasattr(app.state, "task_service")
    assert not hasattr(app.state, "execution_dispatcher")
    assert not hasattr(app.state, "execution_runner")

    with TestClient(app) as client:
        service = app.state.task_service
        dispatcher = app.state.execution_dispatcher

        assert isinstance(service, TaskService)
        assert isinstance(dispatcher, ExecutionDispatcher)
        assert dispatcher._tasks is service
        assert dispatcher._nodes is app.state.node_registry
        assert isinstance(app.state.execution_runner, ExecutionRunner)

        for path, instance in ((TASK_SERVICE_PROBE, service), (DISPATCHER_PROBE, dispatcher)):
            for _ in range(2):
                response = client.get(path)
                assert response.status_code == 200
                assert response.json() == {"instance": id(instance)}


def test_lifespan_uses_replaced_node_registry_and_shared_task_queue(app):
    original_registry = app.state.node_registry
    replacement = NodeRegistry(clock=lambda: 0.0)
    app.state.node_registry = replacement
    register_ready_worker(replacement)

    with TestClient(app) as client:
        service = app.state.task_service
        dispatcher = app.state.execution_dispatcher
        assert dispatcher._nodes is replacement
        assert dispatcher._nodes is not original_registry
        assert client.get(f"/api/v1/nodes/{WORKER_ID}").status_code == 200

        task = service.submit_task(TaskRequest(
            task_type=TaskType.CLASSIFICATION,
            required_capabilities=["classification"],
            payload={"items": ["sample"]},
        ))
        assert service.get_task(task.task_id).status is TaskStatus.QUEUED

        scheduled = dispatcher.schedule_next()
        assert scheduled is not None
        assert scheduled.task_id == task.task_id
        assert scheduled.status is TaskStatus.SCHEDULED
        assert scheduled.selected_node_id == WORKER_ID
        assert service.get_task(task.task_id) == scheduled

        offer = dispatcher.get_offer(task.task_id)
        assert offer is not None
        assert offer.worker_id == WORKER_ID


def test_concurrent_app_lifespans_have_independent_stacks(app):
    other_app = create_app(node_secrets={}, execution_tick_interval=IDLE_INTERVAL)

    with TestClient(app), TestClient(other_app):
        service = app.state.task_service
        dispatcher = app.state.execution_dispatcher
        other_service = other_app.state.task_service
        other_dispatcher = other_app.state.execution_dispatcher

        assert other_service is not service
        assert other_dispatcher is not dispatcher
        assert other_app.state.execution_runner is not app.state.execution_runner
        assert other_dispatcher._nodes is other_app.state.node_registry
        assert other_dispatcher._nodes is not dispatcher._nodes
        assert other_dispatcher._attempts.controller_epoch != dispatcher._attempts.controller_epoch

        task = service.submit_task(TaskRequest(task_type=TaskType.CLASSIFICATION))
        with pytest.raises(TaskNotFound):
            other_service.get_task(task.task_id)
        assert other_dispatcher.schedule_next() is None
        assert service.get_task(task.task_id).status is TaskStatus.QUEUED


@pytest.mark.parametrize("path", [TASK_SERVICE_PROBE, DISPATCHER_PROBE])
def test_execution_dependencies_return_503_outside_lifespan(app, path):
    # Starlette only runs lifespan when entering the TestClient context manager.
    client = TestClient(app)
    before_startup = client.get(path)
    client.close()
    assert before_startup.status_code == 503
    assert before_startup.json() == {"detail": "Execution services are unavailable"}

    with TestClient(app) as active_client:
        assert active_client.get(path).status_code == 200

    assert not hasattr(app.state, "task_service")
    assert not hasattr(app.state, "execution_dispatcher")
    client = TestClient(app)
    after_shutdown = client.get(path)
    client.close()
    assert after_shutdown.status_code == 503
    assert after_shutdown.json() == {"detail": "Execution services are unavailable"}


def test_lifespan_reentry_has_a_fresh_queue_task_registry_and_epoch(app):
    request = TaskRequest(task_type=TaskType.CLASSIFICATION)

    with TestClient(app):
        first_service = app.state.task_service
        first_dispatcher = app.state.execution_dispatcher
        first_runner = app.state.execution_runner
        first_service.submit_task(request)

    assert not hasattr(app.state, "execution_runner")

    with TestClient(app):
        new_service = app.state.task_service
        new_dispatcher = app.state.execution_dispatcher
        assert new_service is not first_service
        assert new_dispatcher is not first_dispatcher
        assert app.state.execution_runner is not first_runner
        assert new_dispatcher._attempts.controller_epoch != first_dispatcher._attempts.controller_epoch
        assert new_dispatcher._nodes is app.state.node_registry
        assert new_dispatcher.schedule_next() is None
        with pytest.raises(TaskNotFound):
            new_service.get_task(request.task_id)
        assert new_service.submit_task(request).task_id == request.task_id


def test_lifespan_starts_one_runner_and_interrupts_the_idle_timer(app, monkeypatch):
    waiting = Event()
    wait_completed = Event()
    waiting_runners = []
    original_wait = ExecutionRunner._wait_for_next_tick

    async def observe_wait(self, delay):
        waiting_runners.append((self, delay))
        waiting.set()
        with anyio.fail_after(WATCHDOG_TIMEOUT):
            await original_wait(self, delay)
        wait_completed.set()

    monkeypatch.setattr(ExecutionRunner, "_wait_for_next_tick", observe_wait)

    with TestClient(app) as client:
        runner = app.state.execution_runner
        assert waiting.wait(WATCHDOG_TIMEOUT)
        assert client.get("/health").status_code == 200
        assert waiting_runners == [(runner, IDLE_INTERVAL)]
        assert not wait_completed.is_set()

    assert wait_completed.is_set()
    assert waiting_runners == [(runner, IDLE_INTERVAL)]
    assert not hasattr(app.state, "execution_runner")


def test_overlapping_lifespan_leaves_the_active_runner_in_place(app):
    def start_duplicate():
        with TestClient(app):
            pytest.fail("A second lifespan started for the same application")

    with ThreadPoolExecutor(max_workers=1) as executor:
        with TestClient(app) as client:
            runner = app.state.execution_runner
            dispatcher = app.state.execution_dispatcher
            duplicate = executor.submit(start_duplicate)

            with pytest.raises(RuntimeError, match="lifespan is already active"):
                duplicate.result(timeout=WATCHDOG_TIMEOUT)

            assert app.state.execution_runner is runner
            assert app.state.execution_dispatcher is dispatcher
            assert client.get(DISPATCHER_PROBE).json() == {"instance": id(dispatcher)}

    assert not hasattr(app.state, "execution_runner")


def test_lifespan_shutdown_joins_in_flight_schedule_without_starting_another(monkeypatch):
    app = create_app(
        node_secrets={},
        execution_tick_interval=IDLE_INTERVAL,
        execution_max_tasks_per_tick=3,
    )
    register_ready_worker(app.state.node_registry)
    schedule_started = Event()
    release_schedule = Event()
    schedule_finished = Event()
    stop_requested = Event()
    loop_threads = []
    schedule_threads = []
    original_wait = ExecutionRunner._wait_for_next_tick
    original_stop = ExecutionRunner.request_stop
    original_schedule = ExecutionDispatcher.schedule_next

    async def advance_first_tick(self, delay):
        if not loop_threads:
            loop_threads.append(get_ident())
            return
        with anyio.fail_after(WATCHDOG_TIMEOUT):
            await original_wait(self, delay)

    def observe_stop(self):
        original_stop(self)
        stop_requested.set()

    def observe_schedule(self):
        schedule_threads.append(get_ident())
        if len(schedule_threads) == 1:
            schedule_started.set()
            assert release_schedule.wait(WATCHDOG_TIMEOUT)
            result = original_schedule(self)
            schedule_finished.set()
            return result
        return original_schedule(self)

    def run_lifespan():
        with TestClient(app):
            service = app.state.task_service
            tasks = [
                service.submit_task(TaskRequest(task_type=TaskType.CLASSIFICATION))
                for _ in range(2)
            ]
            assert schedule_started.wait(WATCHDOG_TIMEOUT)
        return service, tasks

    monkeypatch.setattr(ExecutionRunner, "_wait_for_next_tick", advance_first_tick)
    monkeypatch.setattr(ExecutionRunner, "request_stop", observe_stop)
    monkeypatch.setattr(ExecutionDispatcher, "schedule_next", observe_schedule)

    with ThreadPoolExecutor(max_workers=1) as executor:
        lifespan = executor.submit(run_lifespan)
        try:
            assert stop_requested.wait(WATCHDOG_TIMEOUT)
            assert schedule_started.is_set()
            assert not schedule_finished.is_set()
            assert not lifespan.done()
            assert hasattr(app.state, "execution_runner")
            assert schedule_threads[0] != loop_threads[0]
        finally:
            release_schedule.set()

        service, tasks = lifespan.result(timeout=WATCHDOG_TIMEOUT)

    assert schedule_finished.is_set()
    assert len(schedule_threads) == 1
    assert service.get_task(tasks[0].task_id).status is TaskStatus.SCHEDULED
    assert service.get_task(tasks[1].task_id).status is TaskStatus.QUEUED
    assert not hasattr(app.state, "execution_runner")
    assert not hasattr(app.state, "execution_dispatcher")
