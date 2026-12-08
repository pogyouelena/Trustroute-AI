"""Focused tests for Stage 4.5 secure, resource-aware scheduling."""

from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from uuid import uuid4

import pytest

from backend.models.execution import AttemptStatus, ExecutionResponse
from backend.models.identity import NodeIdentity, NodeType
from backend.models.node import ComputeNode
from backend.models.runtime_state import (
    NodeRuntime,
    ResourceSnapshot,
    RuntimeStatus,
)
from backend.models.task import TaskRequest, TaskStatus, TaskType
from backend.models.trust_state import (
    DataClassification,
    NodeTrust,
    TrustStatus,
)
from backend.nodes.registry import NodeRegistry
from backend.scheduler.engine import SchedulerCandidate, SchedulerEngine
from backend.scheduler.resource_filter import evaluate_gpu_capacity
from backend.scheduler.router import SchedulerRouter
from backend.scheduler.scorer import SchedulerScorer
from backend.services.attempt_registry import AttemptRegistry
from backend.services.execution import ExecutionDenied, ExecutionDispatcher
from backend.services.resource_reservations import ResourceReservationRegistry
from backend.tasks.registry import TaskRegistry
from backend.tasks.service import TaskService
from backend.tasks.task_queue import TaskQueue


NOW = datetime.now(timezone.utc).replace(microsecond=0)
PUBLIC = DataClassification.PUBLIC
GPU_WORKER = "gpu-worker-001"
CPU_WORKER = "cpu-worker-001"


class Clock:
    def __init__(self, now):
        self.now = now

    def __call__(self):
        return self.now

    def advance(self, seconds):
        if isinstance(self.now, datetime):
            self.now = self.now + timedelta(seconds=seconds)
        else:
            self.now = self.now + float(seconds)


@pytest.fixture
def system():
    clock = Clock(NOW)
    node_clock = Clock(0.0)
    tasks = TaskService(TaskRegistry(), TaskQueue())
    nodes = NodeRegistry(clock=node_clock, heartbeat_timeout=15)
    reservations = ResourceReservationRegistry()
    attempts = AttemptRegistry()
    scheduler = SchedulerEngine()
    scorer = SchedulerScorer()
    router = SchedulerRouter()
    dispatcher = ExecutionDispatcher(
        tasks,
        nodes,
        scheduler,
        scorer,
        router,
        attempts,
        clock,
        resource_reservations=reservations,
    )
    return SimpleNamespace(
        clock=clock,
        node_clock=node_clock,
        tasks=tasks,
        nodes=nodes,
        reservations=reservations,
        attempts=attempts,
        scheduler=scheduler,
        scorer=scorer,
        router=router,
        dispatcher=dispatcher,
    )


def register_gpu_worker(
    system,
    *,
    node_id=GPU_WORKER,
    gpu_total_mib=8192.0,
    gpu_used_mib=0.0,
    gpu_usage=10.0,
    latency_ms=10.0,
    approved=True,
    capabilities=("embedding", "gpu_compute"),
):
    node = system.nodes.register(NodeIdentity(
        node_id=node_id,
        name="Secure Scheduler GPU Worker",
        node_type=NodeType.LOCAL_GPU,
        endpoint="http://127.0.0.1:9401",
        capabilities=list(capabilities),
    ))

    if approved:
        system.nodes.approve_node(
            node_id,
            expected_version=node.trust.version,
            approved_by="scheduler-admin",
            allowed_data_classes=[PUBLIC],
            expires_at=NOW + timedelta(hours=1),
        )

    return system.nodes.update_runtime(
        node_id,
        ResourceSnapshot(
            gpu_metrics_available=gpu_used_mib is not None,
            gpu_usage=gpu_usage,
            gpu_memory_total_mib=gpu_total_mib,
            gpu_memory_used_mib=gpu_used_mib,
            cpu_usage=10,
            memory_usage=20,
            latency_ms=latency_ms,
            collected_at=NOW,
        ),
    )


def gpu_task(*, min_gpu_memory_gb=4.0, priority=5):
    return TaskRequest(
        task_type=TaskType.EMBEDDING,
        data_class=PUBLIC,
        required_capabilities=["embedding", "gpu_compute"],
        requires_gpu=True,
        min_gpu_memory_gb=min_gpu_memory_gb,
        priority=priority,
        payload={"schema_version": 1, "texts": ["hello"]},
    )


def response_for(offer, *, success=True):
    data = {
        "task_id": offer.task_id,
        "attempt_id": offer.attempt_id,
        "controller_epoch": offer.controller_epoch,
        "success": success,
        "latency_ms": 5.0,
    }
    if success:
        data["output"] = {"label": "ok"}
    else:
        data["error_code"] = "execution_failed"
    return ExecutionResponse(**data)


# ======================================
# Resource filtering
# ======================================


def test_gpu_requirement_is_satisfied_by_real_metrics(system):
    node = register_gpu_worker(system)
    task = gpu_task(min_gpu_memory_gb=4.0)

    decision = evaluate_gpu_capacity(node, task)

    assert decision.eligible is True
    assert decision.reason_code == "resource_eligible"
    assert decision.required_gpu_memory_gb == 4.0
    assert decision.available_gpu_memory_gb == 8.0


def test_insufficient_gpu_memory_after_reservations_is_rejected(system):
    node = register_gpu_worker(system)
    task = gpu_task(min_gpu_memory_gb=4.0)

    decision = evaluate_gpu_capacity(
        node, task, reserved_gpu_memory_gb=6.0,
    )

    assert decision.eligible is False
    assert decision.reason_code == "gpu_memory_reserved"


def test_missing_or_invalid_gpu_metrics_fail_closed(system):
    node = register_gpu_worker(system)
    task = gpu_task(min_gpu_memory_gb=1.0)

    no_metrics = node.model_copy(update={
        "runtime": NodeRuntime(status=RuntimeStatus.ONLINE),
    })
    invalid_runtime = NodeRuntime.model_construct(
        status=RuntimeStatus.ONLINE,
        gpu_metrics_available=True,
        gpu_memory_total_mib=100.0,
        gpu_memory_used_mib=200.0,
        cpu_usage=10,
        memory_usage=20,
    )
    invalid_metrics = node.model_copy(update={"runtime": invalid_runtime})

    assert evaluate_gpu_capacity(
        no_metrics, task,
    ).reason_code == "gpu_metrics_unavailable"
    assert evaluate_gpu_capacity(
        invalid_metrics, task,
    ).reason_code == "gpu_metrics_invalid"


def test_latency_requirement_is_enforced_by_policy_runtime_rules(system):
    node = register_gpu_worker(system, latency_ms=50.0)
    task = gpu_task(min_gpu_memory_gb=1.0)
    task = task.model_copy(update={"max_latency_ms": 10.0})

    result = SchedulerEngine().evaluate([node], task, now=NOW)

    assert result.eligible_node_ids == ()
    assert result.decisions[0].reason_code == "latency_requirement_not_met"


def test_stale_heartbeat_removes_worker_from_candidates(system):
    register_gpu_worker(system)
    task = system.tasks.submit_task(gpu_task(min_gpu_memory_gb=1.0))

    system.node_clock.advance(20.0)
    rejected = system.dispatcher.schedule_next()

    assert rejected.task_id == task.task_id
    assert rejected.status is TaskStatus.REJECTED
    assert rejected.error_code == "no_candidates"
    assert system.nodes.get(GPU_WORKER).runtime.status is RuntimeStatus.OFFLINE


def test_scheduler_resource_capacity_denial_is_deterministic(system):
    node = register_gpu_worker(system)
    task = gpu_task(min_gpu_memory_gb=6.0)

    first = SchedulerEngine().evaluate(
        [node], task, now=NOW,
        reserved_gpu_memory_gb=lambda _worker: 4.0,
    )
    second = SchedulerEngine().evaluate(
        [node], task, now=NOW,
        reserved_gpu_memory_gb=lambda _worker: 4.0,
    )

    assert first.eligible_node_ids == ()
    assert first.decisions[0].reason_code == "gpu_memory_reserved"
    assert first.decisions == second.decisions


# ======================================
# Scoring
# ======================================


def make_candidate(node_id, *, cpu_usage=20.0, gpu_used=4096.0, latency=20.0):
    return SchedulerCandidate(
        node=ComputeNode(
            identity=NodeIdentity(
                node_id=node_id,
                name="Scoring Worker",
                node_type=NodeType.LOCAL_GPU,
                endpoint="http://127.0.0.1:9501",
                capabilities=["embedding", "gpu_compute"],
            ),
            trust=NodeTrust(
                status=TrustStatus.TRUSTED,
                allowed_data_classes=[PUBLIC],
                expires_at=NOW + timedelta(hours=1),
                version=3,
            ),
            runtime=NodeRuntime(
                status=RuntimeStatus.ONLINE,
                cpu_usage=cpu_usage,
                memory_usage=20.0,
                gpu_metrics_available=True,
                gpu_usage=20.0,
                gpu_memory_total_mib=8192.0,
                gpu_memory_used_mib=gpu_used,
                latency_ms=latency,
                queue_depth=1,
            ),
        ),
        trust_version=3,
        runtime_status=RuntimeStatus.ONLINE,
    )


def test_scorer_prefers_lower_utilization_and_router_is_deterministic():
    scorer = SchedulerScorer()
    router = SchedulerRouter()
    task = TaskRequest(
        task_type=TaskType.CLASSIFICATION,
        data_class=PUBLIC,
        required_capabilities=["classification"],
    )
    better = make_candidate("worker-a", cpu_usage=10.0)
    worse = make_candidate("worker-b", cpu_usage=80.0)

    scores = scorer.score_all([worse, better], task)
    route = router.route(task, scores)

    assert scores[1].score > scores[0].score
    assert route.selected_node_id == "worker-a"
    assert route.reason_code == "selected"


def test_gpu_memory_reservation_lowers_resource_score():
    scorer = SchedulerScorer()
    task = gpu_task(min_gpu_memory_gb=2.0)
    candidate = make_candidate("worker-a", gpu_used=1024.0)

    unreserved = scorer.score(candidate, task)
    reserved = scorer.score(
        candidate, task, reserved_gpu_memory_gb=5.0,
    )

    assert unreserved.score > reserved.score

    unreserved_memory = next(
        item for item in unreserved.components if item.name == "gpu_memory"
    )
    reserved_memory = next(
        item for item in reserved.components if item.name == "gpu_memory"
    )
    assert unreserved_memory.raw_score == 100.0
    assert reserved_memory.raw_score < unreserved_memory.raw_score


def test_invalid_scoring_inputs_never_produce_an_invalid_score():
    scorer = SchedulerScorer()
    task = TaskRequest(
        task_type=TaskType.CLASSIFICATION,
        data_class=PUBLIC,
    )
    invalid_runtime = NodeRuntime.model_construct(
        status=RuntimeStatus.ONLINE,
        cpu_usage=float("nan"),
        memory_usage=float("inf"),
        gpu_metrics_available=False,
        gpu_usage=None,
        gpu_memory_total_mib=None,
        gpu_memory_used_mib=None,
        latency_ms=None,
        queue_depth=None,
    )
    candidate = SchedulerCandidate(
        node=ComputeNode.model_construct(
            identity=NodeIdentity(
                node_id="invalid-worker",
                name="Invalid Metrics Worker",
                node_type=NodeType.EDGE_WORKER,
                endpoint="http://127.0.0.1:9601",
                capabilities=["classification"],
            ),
            trust=NodeTrust(),
            runtime=invalid_runtime,
        ),
        trust_version=0,
        runtime_status=RuntimeStatus.ONLINE,
    )

    scored = scorer.score(
        candidate, task, reserved_gpu_memory_gb=float("nan"),
    )

    assert scored.score is None
    assert scored.reason_code == "insufficient_metrics"


def test_equal_scores_use_deterministic_node_id_tie_breaking():
    scorer = SchedulerScorer()
    router = SchedulerRouter()
    task = TaskRequest(task_type=TaskType.CLASSIFICATION, data_class=PUBLIC)
    first = make_candidate("worker-b")
    second = make_candidate("worker-a")

    route = router.route(task, scorer.score_all([first, second], task))

    assert route.ranked_candidates[0].score == route.ranked_candidates[1].score
    assert route.selected_node_id == "worker-a"


def test_policy_denied_worker_is_not_scored_or_selected(system):
    register_gpu_worker(system, approved=False)
    task = gpu_task(min_gpu_memory_gb=1.0)

    result = system.scheduler.evaluate([system.nodes.get(GPU_WORKER)], task, now=NOW)

    assert result.eligible_node_ids == ()
    assert result.decisions[0].reason_code == "trust_status_not_trusted"


# ======================================
# Secure assignment and reservations
# ======================================


def test_scheduling_creates_attempt_and_resource_reservation(system):
    register_gpu_worker(system)
    queued = system.tasks.submit_task(gpu_task(min_gpu_memory_gb=4.0))

    scheduled = system.dispatcher.schedule_next()

    assert scheduled.task_id == queued.task_id
    assert scheduled.status is TaskStatus.SCHEDULED
    assert scheduled.selected_node_id == GPU_WORKER

    attempt = system.attempts.get_for_task(queued.task_id)
    assert attempt.status is AttemptStatus.OFFERED

    reservation = system.reservations.get(attempt.attempt_id)
    assert reservation is not None
    assert reservation.task_id == queued.task_id
    assert reservation.worker_id == GPU_WORKER
    assert reservation.gpu_memory_gb == 4.0
    assert system.reservations.reserved_gpu_memory_gb(GPU_WORKER) == 4.0

    system.dispatcher.cancel(queued.task_id, scheduled.task_version)
    assert len(system.reservations) == 0


def test_duplicate_assignment_is_prevented(system):
    register_gpu_worker(system)
    queued = system.tasks.submit_task(gpu_task(min_gpu_memory_gb=1.0))

    scheduled = system.dispatcher.schedule_next()

    assert scheduled.status is TaskStatus.SCHEDULED
    assert system.dispatcher.schedule_next() is None
    assert len(system.reservations) == 1
    assert len(system.attempts.list_offers_for_worker(GPU_WORKER)) == 1
    assert system.tasks.get_task(queued.task_id).status is TaskStatus.SCHEDULED


def test_resource_overcommit_is_rejected(system):
    register_gpu_worker(system)
    first = system.tasks.submit_task(gpu_task(min_gpu_memory_gb=6.0))
    second = system.tasks.submit_task(gpu_task(min_gpu_memory_gb=6.0))

    scheduled = system.dispatcher.schedule_next()
    rejected = system.dispatcher.schedule_next()

    assert scheduled.task_id == first.task_id
    assert scheduled.status is TaskStatus.SCHEDULED
    assert rejected.task_id == second.task_id
    assert rejected.status is TaskStatus.REJECTED
    assert rejected.error_code == "gpu_memory_reserved"
    assert len(system.reservations) == 1
    assert system.reservations.reserved_gpu_memory_gb(GPU_WORKER) == 6.0


def test_concurrent_scheduling_cannot_overcommit_resources(system):
    register_gpu_worker(system)
    first = system.tasks.submit_task(gpu_task(min_gpu_memory_gb=6.0))
    second = system.tasks.submit_task(gpu_task(min_gpu_memory_gb=6.0))

    def schedule():
        return system.dispatcher.schedule_next()

    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(lambda _: schedule(), range(2)))

    statuses = sorted(result.status.value for result in results)
    task_ids = {first.task_id, second.task_id}
    assert {result.task_id for result in results} == task_ids
    assert statuses == ["rejected", "scheduled"]
    assert len(system.reservations) == 1
    assert system.reservations.reserved_gpu_memory_gb(GPU_WORKER) == 6.0


def test_reservation_is_released_after_attempt_expiry(system):
    register_gpu_worker(system)
    queued = system.tasks.submit_task(gpu_task(min_gpu_memory_gb=2.0))
    system.dispatcher.schedule_next()
    attempt = system.attempts.get_for_task(queued.task_id)
    assert system.reservations.get(attempt.attempt_id) is not None

    system.clock.advance(301)
    expired = system.dispatcher.expire_attempts()

    assert len(expired) == 1
    assert len(system.reservations) == 0
    assert system.tasks.get_task(queued.task_id).status is TaskStatus.FAILED


def test_reservation_is_released_on_cancel(system):
    register_gpu_worker(system)
    queued = system.tasks.submit_task(gpu_task(min_gpu_memory_gb=2.0))
    scheduled = system.dispatcher.schedule_next()

    system.dispatcher.cancel(queued.task_id, scheduled.task_version)

    assert len(system.reservations) == 0
    assert system.tasks.get_task(queued.task_id).status is TaskStatus.CANCELLED


def test_reservation_is_released_after_result(system):
    register_gpu_worker(system)
    queued = system.tasks.submit_task(gpu_task(min_gpu_memory_gb=2.0))
    scheduled = system.dispatcher.schedule_next()
    offer = system.dispatcher.get_offer(queued.task_id)

    system.dispatcher.start(offer.task_id, offer.attempt_id, offer.worker_id)
    assert len(system.reservations) == 1

    receipt = system.dispatcher.submit_result(
        offer.worker_id, response_for(offer, success=True),
    )

    assert receipt.status is TaskStatus.COMPLETED
    assert len(system.reservations) == 0
    assert system.tasks.get_task(queued.task_id).status is TaskStatus.COMPLETED
    assert scheduled.status is TaskStatus.SCHEDULED


def test_reservation_is_released_after_failed_result(system):
    register_gpu_worker(system)
    queued = system.tasks.submit_task(gpu_task(min_gpu_memory_gb=2.0))
    system.dispatcher.schedule_next()
    offer = system.dispatcher.get_offer(queued.task_id)
    system.dispatcher.start(offer.task_id, offer.attempt_id, offer.worker_id)

    receipt = system.dispatcher.submit_result(
        offer.worker_id, response_for(offer, success=False),
    )

    assert receipt.status is TaskStatus.FAILED
    assert system.tasks.get_task(queued.task_id).status is TaskStatus.FAILED
    assert len(system.reservations) == 0


# ======================================
# Dynamic revalidation
# ======================================


def test_offer_is_withdrawn_after_resource_degradation(system):
    register_gpu_worker(system)
    queued = system.tasks.submit_task(gpu_task(min_gpu_memory_gb=2.0))
    system.dispatcher.schedule_next()

    assert system.dispatcher.get_offer_for_worker(GPU_WORKER) is not None

    system.node_clock.advance(20.0)

    assert system.dispatcher.get_offer_for_worker(GPU_WORKER) is None


def test_start_is_denied_after_resource_degradation(system):
    register_gpu_worker(system)
    queued = system.tasks.submit_task(gpu_task(min_gpu_memory_gb=2.0))
    scheduled = system.dispatcher.schedule_next()
    offer = system.dispatcher.get_offer(queued.task_id)

    system.node_clock.advance(20.0)

    with pytest.raises(ExecutionDenied) as error:
        system.dispatcher.start(
            offer.task_id, offer.attempt_id, offer.worker_id,
        )

    assert error.value.reason_code == "runtime_status_offline"
    snapshot = system.dispatcher.get_execution_snapshot(queued.task_id)
    assert snapshot.task.status is TaskStatus.SCHEDULED
    assert scheduled.task_version == snapshot.task.task_version
    assert snapshot.attempt.status is AttemptStatus.OFFERED
    assert len(system.reservations) == 1


def test_start_revalidates_reserved_capacity(system):
    register_gpu_worker(system)
    queued = system.tasks.submit_task(gpu_task(min_gpu_memory_gb=4.0))
    system.dispatcher.schedule_next()
    offer = system.dispatcher.get_offer(queued.task_id)

    # Simulate another Controller-side commitment consuming GPU memory.
    system.reservations.reserve(
        attempt_id=uuid4(),
        task_id="external-task",
        worker_id=GPU_WORKER,
        gpu_memory_gb=6.0,
        created_at=NOW,
    )

    assert system.dispatcher.get_offer_for_worker(GPU_WORKER) is None

    with pytest.raises(ExecutionDenied) as error:
        system.dispatcher.start(
            offer.task_id, offer.attempt_id, offer.worker_id,
        )

    assert error.value.reason_code == "gpu_memory_reserved"
    snapshot = system.dispatcher.get_execution_snapshot(queued.task_id)
    assert snapshot.task.status is TaskStatus.SCHEDULED
    assert snapshot.attempt.status is AttemptStatus.OFFERED


def test_running_task_can_still_complete_after_resource_degradation(system):
    register_gpu_worker(system)
    queued = system.tasks.submit_task(gpu_task(min_gpu_memory_gb=2.0))
    system.dispatcher.schedule_next()
    offer = system.dispatcher.get_offer(queued.task_id)
    system.dispatcher.start(offer.task_id, offer.attempt_id, offer.worker_id)

    running = system.tasks.get_task(queued.task_id)
    assert running.status is TaskStatus.RUNNING

    system.node_clock.advance(20.0)
    receipt = system.dispatcher.submit_result(
        offer.worker_id, response_for(offer, success=True),
    )

    assert receipt.status is TaskStatus.COMPLETED
    assert system.tasks.get_task(queued.task_id).status is TaskStatus.COMPLETED
    assert len(system.reservations) == 0


def test_gpu_attempt_without_reservation_cannot_be_offered_or_started(system):
    register_gpu_worker(system)
    queued = system.tasks.submit_task(gpu_task(min_gpu_memory_gb=2.0))
    system.dispatcher.schedule_next()
    offer = system.dispatcher.get_offer(queued.task_id)

    # Simulate a missing reservation (e.g. a future internal bypass/bug).
    assert system.reservations.release(offer.attempt_id) is True

    assert system.dispatcher.get_offer_for_worker(GPU_WORKER) is None

    with pytest.raises(ExecutionDenied) as error:
        system.dispatcher.start(
            offer.task_id, offer.attempt_id, offer.worker_id,
        )

    assert error.value.reason_code == "resource_reservation_missing"
    snapshot = system.dispatcher.get_execution_snapshot(queued.task_id)
    assert snapshot.task.status is TaskStatus.SCHEDULED
    assert snapshot.attempt.status is AttemptStatus.OFFERED
