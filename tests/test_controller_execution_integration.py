from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from queue import Queue

import anyio
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from backend.main import create_app
from backend.models.execution import (
    AttemptStatus,
    ExecutionOffer,
    ExecutionRequest,
    ExecutionResponse,
    ResultReceipt,
)
from backend.models.identity import NodeIdentity, NodeType
from backend.models.node import ComputeNode
from backend.models.runtime_state import ResourceSnapshot, RuntimeStatus
from backend.models.task import TaskRequest, TaskStatus, TaskType
from backend.models.task_record import TaskRecord
from backend.models.trust_state import DataClassification, TrustStatus
from backend.monitoring.heartbeat import create_heartbeat
from backend.nodes.registry import NodeRegistry
from backend.security.execution_body import execution_body_digest
from backend.security.identity import IdentityAuthenticator, create_signature, generate_node_secret
from backend.services.attempt_registry import AttemptExpired, ResultConflict
from backend.services.execution import ExecutionDenied, ExecutionDispatcher
from backend.services.execution_runner import ExecutionRunner
from backend.tasks.registry import TaskExecutionOwned, TaskNotFound
from backend.tasks.service import TaskService
from backend.tasks.state_machine import InvalidTaskTransition
from scripts.register_node import register_node


WORKER_A = "worker-execution-a"
WORKER_B = "worker-execution-b"
WORKER_C = "worker-execution-c"


@dataclass
class Clock:
    now: datetime

    def __call__(self) -> datetime:
        return self.now


@dataclass
class Controller:
    app: FastAPI
    client: TestClient
    secrets: dict[str, str] = field(repr=False)
    clock: Clock

    def __post_init__(self):
        self.dispatcher._clock = self.clock

    @property
    def dispatcher(self) -> ExecutionDispatcher:
        return self.app.state.execution_dispatcher

    @property
    def tasks(self) -> TaskService:
        return self.app.state.task_service

    @property
    def nodes(self) -> NodeRegistry:
        return self.app.state.node_registry

    @property
    def authenticator(self) -> IdentityAuthenticator:
        return self.app.state.identity_authenticator

    @property
    def runner(self) -> ExecutionRunner:
        return self.app.state.execution_runner

    def register_worker(
        self, worker_id: str, *, capability: str = "classification",
        trusted: bool = True, online: bool = True,
    ) -> ComputeNode:
        def post(path, payload):
            response = self.client.post(path, json=payload)
            return response.status_code, response.json()

        identity = NodeIdentity(
            node_id=worker_id,
            name=worker_id,
            node_type=NodeType.EDGE_WORKER,
            endpoint="http://127.0.0.1:9001",
            capabilities=[capability],
        )
        secret = self.secrets[worker_id]
        registered = ComputeNode.model_validate(register_node(identity, secret, post=post))
        assert registered.trust.status is TrustStatus.PENDING
        if trusted:
            self.nodes.approve_node(
                worker_id,
                expected_version=registered.trust.version,
                approved_by="integration-admin",
                allowed_data_classes=[DataClassification.PUBLIC, DataClassification.INTERNAL],
                expires_at=self.clock.now + timedelta(hours=1),
            )
        if online:
            status, challenge = post("/api/v1/runtime/challenge", {"node_id": worker_id})
            assert status == 200
            heartbeat = create_heartbeat(
                worker_id, challenge["nonce"], secret,
                ResourceSnapshot(
                    gpu_metrics_available=False,
                    cpu_usage=12,
                    memory_usage=18,
                    latency_ms=12,
                    collected_at=self.clock.now,
                ),
            )
            status, _ = post("/api/v1/runtime/heartbeat", heartbeat.model_dump(mode="json"))
            assert status == 200
        node = self.nodes.get_live_snapshot(worker_id)
        assert node is not None
        return node

    def submit(self, **changes: object) -> TaskRecord:
        fields = {
            "task_type": TaskType.CLASSIFICATION,
            "data_class": DataClassification.INTERNAL,
            "required_capabilities": ["classification"],
            "payload": {"items": ["sample"]},
        }
        fields.update(changes)
        return self.tasks.submit_task(TaskRequest(**fields))

    def tick(self) -> bool:
        assert self.client.portal is not None
        return self.client.portal.call(self.runner.tick)

    def issue_proof(
        self, worker_id: str, purpose: str, body: dict[str, object], *,
        signing_secret: str | None = None,
    ) -> tuple[str, str]:
        challenge = self.authenticator.issue_challenge(worker_id, purpose=purpose)
        secret = self.secrets[worker_id] if signing_secret is None else signing_secret
        signature = create_signature(
            worker_id, challenge.nonce, secret,
            purpose=purpose, payload_digest=execution_body_digest(body),
        )
        return challenge.nonce, signature

    def verify(
        self, worker_id: str, purpose: str, body: dict[str, object], proof: tuple[str, str],
    ) -> str | None:
        return self.authenticator.verify_execution(worker_id, *proof, purpose=purpose, body=body)

    def authenticate(self, worker_id: str, purpose: str, body: dict[str, object]) -> str:
        subject = self.verify(worker_id, purpose, body, self.issue_proof(worker_id, purpose, body))
        assert subject == worker_id
        return subject

    def poll(self, worker_id: str) -> ExecutionOffer | None:
        subject = self.authenticate(worker_id, "worker_poll", {})
        return self.dispatcher.get_offer_for_worker(subject)

    def schedule_offer(self, worker_id: str = WORKER_A, **changes: object) -> ExecutionOffer:
        task = self.submit(**changes)
        assert self.tick()
        offer = self.poll(worker_id)
        assert offer is not None and offer.task_id == task.task_id
        return offer

    def start(self, offer: ExecutionOffer, worker_id: str | None = None) -> ExecutionRequest:
        subject = self.authenticate(worker_id or offer.worker_id, "worker_start", start_body(offer))
        return self.dispatcher.start(offer.task_id, offer.attempt_id, subject)

    def submit_result(self, worker_id: str, response: ExecutionResponse) -> ResultReceipt:
        body = response.model_dump(mode="json")
        subject = self.authenticate(worker_id, "worker_result", body)
        return self.dispatcher.submit_result(subject, response)


def start_body(offer: ExecutionOffer) -> dict[str, object]:
    return {
        "task_id": offer.task_id,
        "attempt_id": str(offer.attempt_id),
        "controller_epoch": str(offer.controller_epoch),
    }


def result_for(offer: ExecutionOffer, **changes: object) -> ExecutionResponse:
    fields = {**start_body(offer), "success": True}
    fields.update(changes)
    return ExecutionResponse.model_validate(fields)


@pytest.fixture
def controller_app():
    secrets = {worker: generate_node_secret() for worker in (WORKER_A, WORKER_B, WORKER_C)}
    app = create_app(node_secrets=secrets, execution_tick_interval=3600.0)
    app.state.node_registry = NodeRegistry(clock=lambda: 0.0)
    return app, secrets, Clock(datetime.now(timezone.utc))


@pytest.fixture
def controller(controller_app, monkeypatch):
    # Let the test drive the app-created runner's public single-tick interface.
    async def wait_for_shutdown(runner):
        await runner._wake.wait()

    monkeypatch.setattr(ExecutionRunner, "run", wait_for_shutdown)
    app, secrets, clock = controller_app
    with TestClient(app) as client:
        yield Controller(app, client, secrets, clock)


def test_controller_executes_authenticated_workflow(controller, monkeypatch):
    eligible = controller.register_worker(WORKER_A)
    controller.register_worker(WORKER_B, trusted=False)
    controller.register_worker(WORKER_C, online=False)
    assert eligible.trust.status is TrustStatus.TRUSTED
    assert eligible.runtime.status is RuntimeStatus.ONLINE

    scheduler = controller.dispatcher._scheduler
    evaluate = scheduler.evaluate
    decisions = {}

    def capture_decisions(nodes, task, *, now=None):
        evaluated = evaluate(nodes, task, now=now)
        decisions.update((decision.node_id, decision) for decision in evaluated.decisions)
        return evaluated

    monkeypatch.setattr(scheduler, "evaluate", capture_decisions)
    task = controller.submit(payload={"items": ["alpha", "beta"]})
    assert task.status is TaskStatus.QUEUED
    assert controller.dispatcher.get_execution_snapshot(task.task_id).attempt is None
    assert controller.poll(WORKER_A) is None

    assert controller.tick()
    scheduled = controller.dispatcher.get_execution_snapshot(task.task_id)
    assert scheduled.task.status is TaskStatus.SCHEDULED
    assert scheduled.task.task_version == task.task_version + 2
    assert scheduled.task.selected_node_id == WORKER_A
    assert scheduled.task.selected_trust_version == eligible.trust.version
    assert scheduled.attempt is not None and scheduled.attempt.status is AttemptStatus.OFFERED
    assert scheduled.receipt is None
    assert decisions[WORKER_A].eligible
    assert decisions[WORKER_B].trust_reason_code == "trust_status_not_trusted"
    assert decisions[WORKER_B].runtime_reason_code is None
    assert decisions[WORKER_C].runtime_reason_code == "runtime_status_offline"

    offer = controller.poll(WORKER_A)
    assert offer is not None and offer.attempt_id == scheduled.attempt.attempt_id
    assert set(offer.model_dump()) == {
        "task_id", "attempt_id", "worker_id", "controller_epoch", "selected_trust_version", "expires_at",
    }
    grant = controller.start(offer)
    running = controller.dispatcher.get_execution_snapshot(task.task_id)
    assert running.task.status is TaskStatus.RUNNING
    assert running.task.task_version == scheduled.task.task_version + 1
    assert running.attempt is not None and running.attempt.status is AttemptStatus.RUNNING
    assert grant.offer == offer
    assert grant.request.payload == {"items": ["alpha", "beta"]}
    assert controller.poll(WORKER_A) is None

    response = result_for(offer, output={"item_count": len(grant.request.payload["items"])})
    receipt = controller.submit_result(WORKER_A, response)
    completed = controller.dispatcher.get_execution_snapshot(task.task_id)
    assert completed.task.status is TaskStatus.COMPLETED
    assert completed.task.result is not None
    assert completed.task.result.output == {"item_count": 2}
    assert completed.task.result.node_id == WORKER_A
    assert completed.attempt is not None and completed.attempt.status is AttemptStatus.COMPLETED
    assert completed.receipt == receipt
    assert receipt.worker_id == WORKER_A
    assert receipt.status is TaskStatus.COMPLETED
    assert receipt.task_version == completed.task.task_version == running.task.task_version + 1
    assert receipt.attempt_id == offer.attempt_id
    assert receipt.result_digest == completed.attempt.result_digest == response.result_digest()


def test_verified_worker_subject_scopes_poll_and_start(controller):
    controller.register_worker(WORKER_A)
    controller.register_worker(WORKER_B, capability="embedding")
    offer_a = controller.schedule_offer(WORKER_A)
    offer_b = controller.schedule_offer(WORKER_B, required_capabilities=["embedding"])

    assert controller.poll(WORKER_A) == offer_a
    assert controller.poll(WORKER_B) == offer_b

    body = {"worker_id": WORKER_B, "task_id": offer_b.task_id}
    proof = controller.issue_proof(WORKER_A, "worker_poll", body)
    assert controller.verify(WORKER_B, "worker_poll", body, proof) is None
    subject = controller.verify(WORKER_A, "worker_poll", body, proof)
    assert subject == WORKER_A
    assert controller.dispatcher.get_offer_for_worker(subject) == offer_a

    before = controller.dispatcher.get_execution_snapshot(offer_b.task_id)
    with pytest.raises(ExecutionDenied, match="worker_mismatch"):
        controller.start(offer_b, worker_id=WORKER_A)
    assert controller.dispatcher.get_execution_snapshot(offer_b.task_id) == before


def test_start_accepts_only_a_fresh_proof_for_the_same_body(controller):
    controller.register_worker(WORKER_A)
    payload = {"sample": [1, 2, 3]}
    offer = controller.schedule_offer(WORKER_A, payload=payload)
    before = controller.dispatcher.get_execution_snapshot(offer.task_id)
    body = start_body(offer)

    wrong_mac = controller.issue_proof(
        WORKER_A, "worker_start", body, signing_secret="invalid-test-signing-key",
    )
    assert controller.verify(WORKER_A, "worker_start", body, wrong_mac) is None

    proof = controller.issue_proof(WORKER_A, "worker_start", body)
    modified = {**body, "task_id": "different-task-id"}
    assert controller.verify(WORKER_A, "worker_start", modified, proof) is None
    assert controller.verify(WORKER_A, "worker_start", body, proof) is None
    assert controller.dispatcher.get_execution_snapshot(offer.task_id) == before

    fresh_proof = controller.issue_proof(WORKER_A, "worker_start", body)
    subject = controller.verify(WORKER_A, "worker_start", body, fresh_proof)
    assert subject == WORKER_A
    grant = controller.dispatcher.start(offer.task_id, offer.attempt_id, subject)
    assert grant.request.payload == payload
    running = controller.dispatcher.get_execution_snapshot(offer.task_id)

    assert controller.verify(WORKER_A, "worker_start", body, fresh_proof) is None
    assert running.task.status is TaskStatus.RUNNING
    assert running.task.task_version == before.task.task_version + 1
    assert running.attempt.status is AttemptStatus.RUNNING
    assert controller.dispatcher.get_execution_snapshot(offer.task_id) == running


def test_revoked_worker_can_authenticate_but_cannot_start(controller):
    controller.register_worker(WORKER_A)
    offer = controller.schedule_offer(WORKER_A)
    before = controller.dispatcher.get_execution_snapshot(offer.task_id)
    controller.nodes.revoke_node(
        WORKER_A,
        expected_version=offer.selected_trust_version,
        revoked_by="test-admin",
        reason="Trust withdrawn before execution",
    )

    assert controller.poll(WORKER_A) is None
    with pytest.raises(ExecutionDenied, match="trust_status_not_trusted"):
        controller.start(offer)
    assert controller.dispatcher.get_execution_snapshot(offer.task_id) == before


def test_valid_start_proof_cannot_override_expired_attempt(controller):
    controller.register_worker(WORKER_A)
    offer = controller.schedule_offer(WORKER_A)
    before = controller.dispatcher.get_execution_snapshot(offer.task_id)
    controller.clock.now = offer.expires_at

    assert controller.poll(WORKER_A) is None
    assert controller.dispatcher.get_execution_snapshot(offer.task_id) == before
    with pytest.raises(AttemptExpired):
        controller.start(offer)

    expired = controller.dispatcher.get_execution_snapshot(offer.task_id)
    assert expired.task.status is TaskStatus.FAILED
    assert expired.task.error_code == "execution_timeout"
    assert expired.task.task_version == before.task.task_version + 1
    assert expired.attempt.status is AttemptStatus.EXPIRED
    assert expired.attempt.started_at is None
    assert expired.receipt is None


def test_valid_start_proof_cannot_override_live_trust_version(controller, monkeypatch):
    controller.register_worker(WORKER_A)
    offer = controller.schedule_offer(WORKER_A)
    before = controller.dispatcher.get_execution_snapshot(offer.task_id)
    get_node = controller.nodes.get

    def newer_trust_snapshot(node_id, **kwargs):
        node = get_node(node_id, **kwargs)
        if node_id == WORKER_A:
            assert node is not None
            # Exercise stale-version rejection without adding an approval renewal transition.
            node.trust.version = offer.selected_trust_version + 1
        return node

    monkeypatch.setattr(controller.nodes, "get", newer_trust_snapshot)

    with pytest.raises(ExecutionDenied, match="trust_version_changed"):
        controller.start(offer)
    assert controller.dispatcher.get_execution_snapshot(offer.task_id) == before


def test_authenticated_result_retry_preserves_the_first_receipt(controller):
    controller.register_worker(WORKER_A)
    controller.register_worker(WORKER_B, trusted=False)
    offer = controller.schedule_offer(WORKER_A)
    controller.start(offer)
    response = result_for(offer, output={"labels": ["ready"], "model": "fixture"})

    receipt = controller.submit_result(WORKER_A, response)
    before_retry = controller.dispatcher.get_execution_snapshot(offer.task_id)
    assert before_retry.receipt == receipt
    assert before_retry.task.status is TaskStatus.COMPLETED

    controller.clock.now = offer.expires_at
    # Each submission is signed with a fresh nonce, including the equivalent retry.
    equivalent = result_for(offer, output={"model": "fixture", "labels": ["ready"]})
    assert controller.submit_result(WORKER_A, equivalent) == receipt

    with pytest.raises(ExecutionDenied, match="worker_mismatch"):
        controller.submit_result(WORKER_B, equivalent)
    with pytest.raises(ResultConflict):
        controller.submit_result(WORKER_A, result_for(offer, output={"labels": ["changed"]}))

    assert controller.dispatcher.get_execution_snapshot(offer.task_id) == before_retry


@pytest.mark.parametrize("end", ["cancelled", "expired"])
def test_authenticated_late_result_cannot_finalize_the_attempt(controller, end):
    controller.register_worker(WORKER_A)
    offer = controller.schedule_offer(WORKER_A)
    controller.start(offer)
    running = controller.tasks.get_task(offer.task_id)

    if end == "cancelled":
        controller.dispatcher.cancel(offer.task_id, running.task_version)
        expected_error = ExecutionDenied
        reason = "attempt_not_running"
        task_status = TaskStatus.CANCELLED
        attempt_status = AttemptStatus.CANCELLED
    else:
        controller.clock.now = offer.expires_at
        assert controller.tick() is True
        expected_error = AttemptExpired
        reason = "Execution attempt expired"
        task_status = TaskStatus.FAILED
        attempt_status = AttemptStatus.EXPIRED

    terminal = controller.dispatcher.get_execution_snapshot(offer.task_id)
    assert terminal.task.status is task_status
    assert terminal.task.task_version == running.task_version + 1
    assert terminal.attempt.status is attempt_status
    assert terminal.task.result is None
    assert terminal.receipt is None
    if end == "expired":
        assert terminal.task.error_code == "execution_timeout"
        assert terminal.attempt.finished_at == offer.expires_at

    with pytest.raises(expected_error, match=reason):
        controller.submit_result(WORKER_A, result_for(offer, output={"labels": ["late"]}))

    assert controller.dispatcher.get_execution_snapshot(offer.task_id) == terminal


def test_authenticated_worker_failure_is_terminal(controller):
    controller.register_worker(WORKER_A)
    offer = controller.schedule_offer(WORKER_A)
    controller.start(offer)
    running = controller.tasks.get_task(offer.task_id)
    response = result_for(
        offer,
        success=False,
        output=None,
        error_code="simulated_failure",
        error_message="Synthetic Worker diagnostic",
    )

    receipt = controller.submit_result(WORKER_A, response)
    failure = controller.dispatcher.get_execution_snapshot(offer.task_id)
    assert failure.task.status is TaskStatus.FAILED
    assert failure.task.task_version == running.task_version + 1 == receipt.task_version
    assert failure.task.result.success is False
    assert failure.task.error_code == failure.task.result.error_code == "worker_execution_failed"
    assert failure.task.result.error_message is None
    assert failure.attempt.status is AttemptStatus.FAILED
    assert failure.receipt == receipt
    assert receipt.status is TaskStatus.FAILED
    assert receipt.result_digest == response.result_digest()

    with pytest.raises(InvalidTaskTransition):
        controller.dispatcher.cancel(offer.task_id, receipt.task_version)
    with pytest.raises(TaskExecutionOwned):
        controller.tasks.transition_task(offer.task_id, receipt.task_version, TaskStatus.COMPLETED)

    assert controller.dispatcher.get_execution_snapshot(offer.task_id) == failure


def test_lifespan_runner_recovers_schedules_and_expires_offers(controller_app, monkeypatch, caplog):
    app, secrets, clock = controller_app
    waits = Queue()
    real_wait = ExecutionRunner._wait_for_next_tick
    timeout = 10

    async def controlled_wait(runner, delay):
        release = anyio.Event()
        waits.put_nowait((runner, release))

        async def wait_for_stop():
            await real_wait(runner, delay)
            group.cancel_scope.cancel()

        # A test pulse starts one real tick. Lifespan shutdown can still wake the wait.
        with anyio.fail_after(timeout):
            async with anyio.create_task_group() as group:
                group.start_soon(wait_for_stop)
                await release.wait()
                group.cancel_scope.cancel()

    def next_wait():
        runner, release = waits.get(timeout=timeout)
        assert runner is app.state.execution_runner
        return release

    def advance_tick(client, release):
        assert client.portal is not None
        client.portal.call(release.set)
        # The runner only enters another wait after finishing this tick.
        return next_wait()

    monkeypatch.setattr(ExecutionRunner, "_wait_for_next_tick", controlled_wait)
    logger = "backend.services.execution_runner"
    with caplog.at_level("WARNING", logger=logger), TestClient(app) as client:
        controller = Controller(app, client, secrets, clock)
        release = advance_tick(client, next_wait())
        assert controller.tasks.list_tasks() == []
        assert client.get("/health").status_code == 200

        controller.register_worker(WORKER_A)
        failed = controller.submit(priority=10)
        pending = controller.submit()
        scheduler = controller.dispatcher._scheduler
        evaluate = scheduler.evaluate

        def evaluate_or_fail(nodes, task, *, now=None):
            if task.task_id == failed.task_id:
                raise RuntimeError("scheduler integration test failure")
            return evaluate(nodes, task, now=now)

        monkeypatch.setattr(scheduler, "evaluate", evaluate_or_fail)
        release = advance_tick(client, release)
        failed_snapshot = controller.dispatcher.get_execution_snapshot(failed.task_id)
        assert failed_snapshot.task.status is TaskStatus.FAILED
        assert failed_snapshot.task.error_code == "scheduler_failure"
        assert failed_snapshot.attempt is None
        assert controller.tasks.get_task(pending.task_id).status is TaskStatus.QUEUED
        assert any(
            record.name == logger
            and getattr(record, "execution_operation", None) == "schedule_next"
            and getattr(record, "error_type", None) == "RuntimeError"
            for record in caplog.records
        )
        assert any(
            record.name == logger and getattr(record, "consecutive_failed_ticks", None) == 1
            for record in caplog.records
        )

        release = advance_tick(client, release)
        offer = controller.poll(WORKER_A)
        assert offer is not None
        assert offer.task_id == pending.task_id
        assert controller.tasks.get_task(pending.task_id).status is TaskStatus.SCHEDULED
        first_runner = app.state.execution_runner

        clock.now = offer.expires_at
        advance_tick(client, release)
        expired = controller.dispatcher.get_execution_snapshot(pending.task_id)
        assert expired.task.status is TaskStatus.FAILED
        assert expired.task.error_code == "execution_timeout"
        assert expired.attempt.status is AttemptStatus.EXPIRED
        assert expired.receipt is None
        assert controller.poll(WORKER_A) is None
        assert controller.dispatcher.get_execution_snapshot(failed.task_id) == failed_snapshot

    assert not hasattr(app.state, "execution_runner")
    with TestClient(app) as client:
        restarted = Controller(app, client, secrets, clock)
        release = next_wait()
        assert app.state.execution_runner is not first_runner
        assert restarted.poll(WORKER_A) is None
        with pytest.raises(TaskNotFound):
            restarted.tasks.get_task(pending.task_id)

        new_task = restarted.submit()
        advance_tick(client, release)
        new_offer = restarted.poll(WORKER_A)
        assert new_offer is not None
        assert new_offer.task_id == new_task.task_id
        assert new_offer.controller_epoch != offer.controller_epoch
