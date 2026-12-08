"""Full HTTP end-to-end integration and security verification.

Stage 4.2.8.3.4.5. These tests drive the real FastAPI application through its
lifespan-created Controller stack: Worker registration, heartbeat, admin trust
management, in-process task submission, and the four HMAC-authenticated Worker
HTTP APIs (challenge, poll, start, result).

Task submission intentionally stays on the trusted in-process TaskService; this
stage does not add a public submission endpoint.
"""

import json
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from threading import Barrier, Event
from types import SimpleNamespace
from uuid import UUID, uuid4

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from backend.audit.audit_logger import JSONLAuditLogger
from backend.main import create_app
from backend.models.execution import (
    AttemptStatus,
    ExecutionOffer,
    ExecutionRequest,
    ExecutionResponse,
    ResultReceipt,
)
from backend.models.identity import NodeIdentity, NodeType
from backend.models.runtime_state import ResourceSnapshot, RuntimeStatus
from backend.models.task import TaskRequest, TaskStatus, TaskType
from backend.models.task_record import TaskRecord
from backend.models.trust_state import DataClassification, TrustStatus
from backend.monitoring.heartbeat import create_heartbeat
from backend.security.execution_body import execution_body_digest
from backend.security.identity import (
    create_signature,
    generate_node_secret,
    registration_digest,
)
from backend.services.execution import ExecutionDispatcher, ExecutionSnapshot
from backend.services.execution_runner import ExecutionRunner
from backend.tasks.registry import TaskNotFound, TaskVersionConflict
from tests.test_execution import (
    CONCURRENCY_TIMEOUT,
    ObservedLock,
    ordered_execution_race,
    pause_after_task_commit,
)


WORKER_A = "e2e-worker-01"
WORKER_B = "e2e-worker-02"
WORKER_C = "e2e-worker-03"
WORKER_CAPABILITIES = {
    WORKER_A: "classification",
    WORKER_B: "embedding",
    WORKER_C: "gpu_compute",
}

ADMIN_ID = "e2e-verified-admin"
ADMIN_TOKEN = "e2e-admin-token-for-http-workflow-0123456789"

REGISTRATION_CHALLENGE_PATH = "/api/v1/nodes/challenge"
REGISTRATION_PATH = "/api/v1/nodes"
RUNTIME_CHALLENGE_PATH = "/api/v1/runtime/challenge"
HEARTBEAT_PATH = "/api/v1/runtime/heartbeat"
TRUST_NODE_PATH = "/api/trust/nodes/{node_id}"
TRUST_APPROVE_PATH = TRUST_NODE_PATH + "/approve"
TRUST_REVOKE_PATH = TRUST_NODE_PATH + "/revoke"
CHALLENGE_PATH = "/api/v1/worker/challenge"
POLL_PATH = "/api/v1/worker/poll"
START_PATH = "/api/v1/worker/start"
RESULT_PATH = "/api/v1/worker/result"

PRIVATE_PAYLOAD = {
    "items": ["private-http-e2e-input", {"labels": ["one", "two"]}],
    "private_note": "do-not-echo",
}
PRIVATE_MARKER = "private-http-e2e-input"
ASSIGNMENT_FIELDS = {"task_id", "attempt_id", "controller_epoch", "expires_at"}
GRANT_FIELDS = {"offer", "request"}
RECEIPT_FIELDS = {
    "task_id", "attempt_id", "worker_id", "controller_epoch", "status",
    "task_version", "result_digest", "accepted_at",
}


@dataclass
class E2EClock:
    """One controllable clock for the dispatcher, heartbeat and nonce windows."""

    wall: datetime
    heartbeat: float = 0.0
    nonce: float = 0.0


class E2EController:
    """Real Controller stack with helpers for authenticated Worker HTTP calls."""

    def __init__(
        self,
        app: FastAPI,
        client: TestClient,
        secrets: dict[str, str],
        clock: E2EClock,
    ):
        self.app = app
        self.client = client
        self.secrets = secrets
        self.clock = clock
        self.bind_clock()

    # ------------------------------------------------------------------
    # Controller access
    # ------------------------------------------------------------------

    @property
    def dispatcher(self):
        return self.app.state.execution_dispatcher

    @property
    def tasks(self):
        return self.app.state.task_service

    @property
    def nodes(self):
        return self.app.state.node_registry

    @property
    def authenticator(self):
        return self.app.state.identity_authenticator

    @property
    def runner(self):
        return self.app.state.execution_runner

    @property
    def attempt_registry(self):
        return self.dispatcher._attempts

    @property
    def admin_headers(self) -> dict[str, str]:
        return {"Authorization": f"Bearer {ADMIN_TOKEN}"}

    def bind_clock(self) -> None:
        """Point the lifespan-created dispatcher and shared services at E2EClock."""
        self.dispatcher._clock = lambda: self.clock.wall
        self.nodes._clock = lambda: self.clock.heartbeat
        self.authenticator._clock = lambda: self.clock.nonce

    def tick(self) -> bool:
        assert self.client.portal is not None
        return self.client.portal.call(self.runner.tick)

    def snapshot(self, task_id: str) -> ExecutionSnapshot:
        return self.dispatcher.get_execution_snapshot(task_id)

    def all_nodes(self):
        return self.nodes.list_nodes(refresh_runtime=False)

    # ------------------------------------------------------------------
    # Registration, heartbeat, and admin trust management over HTTP
    # ------------------------------------------------------------------

    def register_worker(self, worker_id: str, *, capability: str | None = None):
        capability = capability or WORKER_CAPABILITIES[worker_id]
        challenge = self.client.post(
            REGISTRATION_CHALLENGE_PATH, json={"node_id": worker_id},
        )
        assert challenge.status_code == 200, challenge.text
        nonce = challenge.json()["nonce"]
        identity = NodeIdentity(
            node_id=worker_id,
            name=f"E2E Worker {worker_id}",
            node_type=NodeType.EDGE_WORKER,
            endpoint="http://127.0.0.1:9401",
            capabilities=[capability],
        )
        signature = create_signature(
            worker_id, nonce, self.secrets[worker_id],
            purpose="register", payload_digest=registration_digest(identity),
        )
        return self.client.post(REGISTRATION_PATH, json={
            "identity": identity.model_dump(mode="json", exclude={"created_at"}),
            "nonce": nonce,
            "signature": signature,
        })

    def heartbeat(self, worker_id: str, *, latency_ms: float = 5.0):
        challenge = self.client.post(
            RUNTIME_CHALLENGE_PATH, json={"node_id": worker_id},
        )
        assert challenge.status_code == 200, challenge.text
        nonce = challenge.json()["nonce"]
        metrics = ResourceSnapshot(
            gpu_metrics_available=False,
            cpu_usage=10,
            memory_usage=20,
            latency_ms=latency_ms,
            collected_at=self.clock.wall,
        )
        heartbeat = create_heartbeat(worker_id, nonce, self.secrets[worker_id], metrics)
        return self.client.post(
            HEARTBEAT_PATH, json=heartbeat.model_dump(mode="json"),
        )

    def approve(
        self,
        worker_id: str,
        *,
        expected_version: int = 0,
        trust_minutes: float = 60,
        data_classes: tuple[DataClassification, ...] = (
            DataClassification.PUBLIC, DataClassification.INTERNAL,
        ),
    ):
        expires_at = self.clock.wall + timedelta(minutes=trust_minutes)
        return self.client.post(
            TRUST_APPROVE_PATH.format(node_id=worker_id),
            json={
                "expected_version": expected_version,
                "allowed_data_classes": [item.value for item in data_classes],
                "expires_at": expires_at.isoformat(),
                "reason": "E2E workflow approval",
            },
            headers=self.admin_headers,
        )

    def revoke(
        self,
        worker_id: str,
        *,
        expected_version: int,
        reason: str = "E2E workflow revocation",
    ):
        return self.client.post(
            TRUST_REVOKE_PATH.format(node_id=worker_id),
            json={"expected_version": expected_version, "reason": reason},
            headers=self.admin_headers,
        )

    def trust_view(self, worker_id: str):
        return self.client.get(
            TRUST_NODE_PATH.format(node_id=worker_id), headers=self.admin_headers,
        )

    def activate(
        self,
        worker_id: str,
        *,
        capability: str | None = None,
        trust_minutes: float = 60,
        data_classes: tuple[DataClassification, ...] = (
            DataClassification.PUBLIC, DataClassification.INTERNAL,
        ),
    ):
        """Register, heartbeat, and approve one Worker over the real HTTP APIs."""
        registered = self.register_worker(worker_id, capability=capability)
        assert registered.status_code == 201, registered.text
        heartbeat = self.heartbeat(worker_id)
        assert heartbeat.status_code == 200, heartbeat.text
        approved = self.approve(
            worker_id, trust_minutes=trust_minutes, data_classes=data_classes,
        )
        assert approved.status_code == 200, approved.text
        assert approved.json()["trust_status"] == TrustStatus.TRUSTED.value
        return SimpleNamespace(
            registered=registered, heartbeat=heartbeat, approved=approved,
        )

    # ------------------------------------------------------------------
    # Trusted in-process task submission and lifecycle helpers
    # ------------------------------------------------------------------

    def submit(self, **changes: object) -> TaskRecord:
        fields: dict[str, object] = {
            "task_type": TaskType.CLASSIFICATION,
            "data_class": DataClassification.INTERNAL,
            "required_capabilities": ["classification"],
            "payload": deepcopy(PRIVATE_PAYLOAD),
        }
        fields.update(changes)
        return self.tasks.submit_task(TaskRequest(**fields))

    def schedule(self) -> None:
        assert self.tick() is True

    def prepare_running(self, worker_id: str, **task_fields: object):
        """Submit a task, tick it into an offer, and start it through Worker HTTP."""
        task = self.submit(**task_fields)
        self.schedule()
        assignment = self.poll_offer(worker_id)
        assert assignment["task_id"] == task.task_id
        started = self.start_request(assignment, worker_id)
        assert started.status_code == 200, started.text
        return assignment, task

    # ------------------------------------------------------------------
    # Authenticated Worker HTTP calls
    # ------------------------------------------------------------------

    def challenge(self, worker_id: str, purpose: str) -> str:
        response = self.client.post(
            CHALLENGE_PATH, json={"node_id": worker_id, "purpose": purpose},
        )
        assert response.status_code == 200, response.text
        body = response.json()
        assert set(body) == {"node_id", "nonce", "purpose"}
        assert body["purpose"] == purpose
        return body["nonce"]

    def proof(self, worker_id: str, purpose: str, fields: dict[str, object]) -> dict:
        nonce = self.challenge(worker_id, purpose)
        body = {"node_id": worker_id, "nonce": nonce, **fields}
        body["signature"] = create_signature(
            worker_id, nonce, self.secrets[worker_id],
            purpose=purpose, payload_digest=execution_body_digest(body),
        )
        return body

    def poll_proof(self, worker_id: str) -> dict:
        return self.proof(worker_id, "worker_poll", {})

    def poll_offer(self, worker_id: str) -> dict:
        response = self.client.post(POLL_PATH, json=self.poll_proof(worker_id))
        assert response.status_code == 200, response.text
        return response.json()

    def poll_empty(self, worker_id: str):
        response = self.client.post(POLL_PATH, json=self.poll_proof(worker_id))
        assert response.status_code == 204, response.text
        assert response.content == b""
        return response

    @staticmethod
    def assignment_fields(assignment: dict) -> dict:
        return {
            name: assignment[name]
            for name in ("task_id", "attempt_id", "controller_epoch")
        }

    def start_request(
        self,
        assignment: dict,
        worker_id: str,
        *,
        changes: dict[str, object] | None = None,
    ):
        fields = self.assignment_fields(assignment)
        if changes is not None:
            fields.update(changes)
        return self.client.post(
            START_PATH, json=self.proof(worker_id, "worker_start", fields),
        )

    def result_fields(
        self,
        assignment: dict,
        *,
        success: bool = True,
        output: object = None,
        latency_ms: float | None = None,
        error_code: str | None = None,
        error_message: str | None = None,
        changes: dict[str, object] | None = None,
    ) -> dict[str, object]:
        fields = self.assignment_fields(assignment)
        fields["success"] = success
        if output is not None:
            fields["output"] = output
        if latency_ms is not None:
            fields["latency_ms"] = latency_ms
        if error_code is not None:
            fields["error_code"] = error_code
        if error_message is not None:
            fields["error_message"] = error_message
        if changes is not None:
            fields.update(changes)
        return fields

    def result_request(self, assignment: dict, worker_id: str, **result: object):
        fields = self.result_fields(assignment, **result)
        return self.client.post(
            RESULT_PATH, json=self.proof(worker_id, "worker_result", fields),
        )

    def accept_result(self, assignment: dict, worker_id: str, **result: object):
        response = self.result_request(assignment, worker_id, **result)
        return parse_receipt(response), response

    # ------------------------------------------------------------------
    # Race harness adapters
    # ------------------------------------------------------------------

    def race_harness(self) -> SimpleNamespace:
        return SimpleNamespace(tasks=self.tasks, attempts=self.attempt_registry)


def parse_receipt(response) -> ResultReceipt:
    assert response.status_code == 200, response.text
    assert response.headers["Cache-Control"] == "no-store"
    body = response.json()
    assert set(body) == RECEIPT_FIELDS
    return ResultReceipt.model_validate(body)


def assert_denied(response, status: int, *redacted: str) -> None:
    """Assert one Worker call failed without releasing or echoing protected data."""
    assert response.status_code == status, response.text
    body = response.json()
    assert set(body) == {"detail"}
    text = response.text
    assert PRIVATE_MARKER not in text
    assert "offer" not in body and "request" not in body and "payload" not in body
    assert all(value not in text for value in redacted)


def simulated_computation(payload: dict) -> dict:
    """Deterministic stand-in for a Worker computing on the released payload."""
    items = payload["items"]
    return {
        "item_count": len(items),
        "first_item": items[0],
        "labels": sorted(items[1]["labels"]),
    }


# ======================================================================
# Fixtures
# ======================================================================


@pytest.fixture
def worker_secrets() -> dict[str, str]:
    return {
        worker: generate_node_secret()
        for worker in (WORKER_A, WORKER_B, WORKER_C)
    }


@pytest.fixture
def admin_credentials(monkeypatch) -> dict[str, str]:
    for name in (
        "TRUSTROUTE_NODE_SECRETS", "WORKER_NODE_SECRET", "LLM_API_KEY", "OPENAI_API_KEY",
    ):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("TRUSTROUTE_ADMIN_ID", ADMIN_ID)
    monkeypatch.setenv("TRUSTROUTE_ADMIN_TOKEN", ADMIN_TOKEN)
    return {"Authorization": f"Bearer {ADMIN_TOKEN}"}


@pytest.fixture
def audit_logger(tmp_path) -> JSONLAuditLogger:
    return JSONLAuditLogger(
        tmp_path / "security-audit.jsonl", fsync=False,
        env_file=tmp_path / ".env", sensitive_values=(),
    )


@pytest.fixture
def controller_app(worker_secrets, admin_credentials, audit_logger):
    app = create_app(
        node_secrets=worker_secrets,
        audit_logger=audit_logger,
        execution_tick_interval=3600.0,
    )
    return app, worker_secrets, E2EClock(datetime.now(timezone.utc))


@pytest.fixture
def idle_runner(monkeypatch):
    """Replace the lifespan timer with an idle wait; tests drive ticks by hand."""

    async def wait_for_shutdown(runner):
        await runner._wake.wait()

    monkeypatch.setattr(ExecutionRunner, "run", wait_for_shutdown)


@pytest.fixture
def controller(controller_app, idle_runner):
    app, secrets, clock = controller_app
    with TestClient(app) as client:
        yield E2EController(app, client, secrets, clock)


# ======================================================================
# Task 1: complete HTTP workflow
# ======================================================================


def test_full_http_workflow_registration_heartbeat_task_start_result_receipt(controller):
    c = controller

    # Worker Registration over HTTP (HMAC-bound to the registration digest).
    registration = c.register_worker(WORKER_A)
    assert registration.status_code == 201
    registered = registration.json()
    assert registered["identity"]["node_id"] == WORKER_A
    assert registered["trust"]["status"] == TrustStatus.PENDING.value
    assert registered["runtime"]["status"] == RuntimeStatus.OFFLINE.value
    assert c.secrets[WORKER_A] not in registration.text

    # Heartbeat over HTTP (one-time challenge, signed metrics digest).
    heartbeat = c.heartbeat(WORKER_A)
    assert heartbeat.status_code == 200
    assert heartbeat.json()["runtime"]["status"] == RuntimeStatus.ONLINE.value
    assert heartbeat.json()["identity"]["node_id"] == WORKER_A
    assert c.secrets[WORKER_A] not in heartbeat.text

    # Admin trust approval over HTTP (audited Trust API).
    approval = c.approve(WORKER_A)
    assert approval.status_code == 200
    approved = approval.json()
    assert approved["trust_status"] == TrustStatus.TRUSTED.value
    assert approved["version"] == 1
    trust_view = c.trust_view(WORKER_A)
    assert trust_view.status_code == 200
    assert trust_view.json()["trust_status"] == TrustStatus.TRUSTED.value

    # Task submission stays on the trusted in-process service.
    task = c.submit()
    assert task.status is TaskStatus.QUEUED
    assert c.snapshot(task.task_id).attempt is None
    assert c.tick() is True

    scheduled = c.snapshot(task.task_id)
    assert scheduled.task.status is TaskStatus.SCHEDULED
    assert scheduled.task.selected_node_id == WORKER_A
    assert scheduled.attempt is not None
    assert scheduled.attempt.status is AttemptStatus.OFFERED

    # Challenge -> Poll returns only public assignment metadata.
    assignment = c.poll_offer(WORKER_A)
    assert set(assignment) == ASSIGNMENT_FIELDS
    assert assignment["task_id"] == task.task_id
    assert assignment["attempt_id"] == str(scheduled.attempt.attempt_id)
    assert assignment["controller_epoch"] == str(c.attempt_registry.controller_epoch)
    assert PRIVATE_MARKER not in json.dumps(assignment)

    # Challenge -> Start releases the payload exactly once.
    started = c.start_request(assignment, WORKER_A)
    assert started.status_code == 200
    assert started.headers["Cache-Control"] == "no-store"
    grant = ExecutionRequest.model_validate(started.json())
    assert set(started.json()) == GRANT_FIELDS
    assert grant.offer == ExecutionOffer.from_attempt(scheduled.attempt)
    assert grant.request.payload == PRIVATE_PAYLOAD
    running = c.snapshot(task.task_id)
    assert running.task.status is TaskStatus.RUNNING
    assert running.attempt.status is AttemptStatus.RUNNING
    assert running.task.task_version == scheduled.task.task_version + 1

    # Simulated computation on the released input.
    computed = simulated_computation(grant.request.payload)
    receipt, response = c.accept_result(
        assignment, WORKER_A, output=computed, latency_ms=12.5,
    )
    assert PRIVATE_MARKER not in response.text

    completed = c.snapshot(task.task_id)
    assert completed.task.status is TaskStatus.COMPLETED
    assert completed.task.result is not None
    assert completed.task.result.output == computed
    assert completed.task.result.latency_ms == 12.5
    assert completed.task.result.node_id == WORKER_A
    assert completed.attempt.status is AttemptStatus.COMPLETED
    assert completed.receipt == receipt
    assert receipt.worker_id == WORKER_A
    assert receipt.task_id == task.task_id
    assert str(receipt.attempt_id) == assignment["attempt_id"]
    assert receipt.controller_epoch == c.attempt_registry.controller_epoch
    assert receipt.status is TaskStatus.COMPLETED
    assert receipt.task_version == completed.task.task_version
    assert receipt.accepted_at == c.clock.wall
    assert receipt.result_digest == completed.attempt.result_digest
    assert c.poll_empty(WORKER_A).content == b""
    assert all(secret not in response.text for secret in c.secrets.values())

    # The Controller-owned task metadata may not be forged through Worker input.
    assert "request" not in response.json()
    assert "result" not in response.json()


def test_real_lifespan_runner_drives_the_offer_served_by_http_poll(
    worker_secrets, admin_credentials, audit_logger, monkeypatch,
):
    app = create_app(
        node_secrets=worker_secrets,
        audit_logger=audit_logger,
        execution_tick_interval=0.01,
    )
    clock = E2EClock(datetime.now(timezone.utc))
    scheduled = Event()
    original_schedule = ExecutionDispatcher.schedule_next

    def observe_schedule(dispatcher):
        task = original_schedule(dispatcher)
        if task is not None:
            scheduled.set()
        return task

    # Replace the class method before the lifespan starts so no in-flight tick
    # can hold the original bound method while the task is submitted.
    monkeypatch.setattr(ExecutionDispatcher, "schedule_next", observe_schedule)

    with TestClient(app) as client:
        controller = E2EController(app, client, worker_secrets, clock)
        controller.activate(WORKER_A)

        task = controller.submit()
        assert scheduled.wait(CONCURRENCY_TIMEOUT)
        assert controller.snapshot(task.task_id).task.status is TaskStatus.SCHEDULED

        assignment = controller.poll_offer(WORKER_A)
        assert assignment["task_id"] == task.task_id
        started = controller.start_request(assignment, WORKER_A)
        assert started.status_code == 200
        receipt, _ = controller.accept_result(
            assignment, WORKER_A, output={"served_by": "lifespan-runner"},
        )

        completed = controller.snapshot(task.task_id)
        assert completed.task.status is TaskStatus.COMPLETED
        assert completed.receipt == receipt
        assert completed.task.result.output == {"served_by": "lifespan-runner"}

    assert not hasattr(app.state, "execution_runner")
    assert not hasattr(app.state, "execution_dispatcher")


# ======================================================================
# Task 2: multi-Worker isolation
# ======================================================================


def test_poll_returns_only_the_authenticated_workers_own_assignment(controller):
    c = controller
    c.activate(WORKER_A)
    c.activate(WORKER_B)

    # Only Worker B has work: Worker A must stay empty.
    task_b = c.submit(
        task_type=TaskType.EMBEDDING, required_capabilities=["embedding"],
    )
    c.schedule()
    assert c.poll_empty(WORKER_A).content == b""
    offer_b = c.poll_offer(WORKER_B)
    assert offer_b["task_id"] == task_b.task_id
    assert PRIVATE_MARKER not in json.dumps(offer_b)

    # Each Worker sees exactly its own publication, never the other's binding.
    task_a = c.submit()
    c.schedule()
    offer_a = c.poll_offer(WORKER_A)
    assert offer_a["task_id"] == task_a.task_id
    assert offer_a["attempt_id"] != offer_b["attempt_id"]
    repeated_b = c.poll_offer(WORKER_B)
    assert repeated_b == offer_b
    assert task_a.task_id not in repeated_b.values()
    assert c.snapshot(task_a.task_id).task.selected_node_id == WORKER_A
    assert c.snapshot(task_b.task_id).task.selected_node_id == WORKER_B


def test_worker_cannot_start_another_workers_attempt(controller):
    c = controller
    c.activate(WORKER_A)
    c.activate(WORKER_B)
    task_b = c.submit(
        task_type=TaskType.EMBEDDING, required_capabilities=["embedding"],
    )
    c.schedule()
    offer_b = c.poll_offer(WORKER_B)
    before_b = c.snapshot(task_b.task_id)

    # Worker A is authenticated but may not consume Worker B's attempt.
    response = c.start_request(offer_b, WORKER_A)
    assert_denied(response, 404)
    assert c.snapshot(task_b.task_id) == before_b
    assert c.snapshot(task_b.task_id).attempt.status is AttemptStatus.OFFERED

    # Worker B may still start its own attempt afterwards.
    started = c.start_request(offer_b, WORKER_B)
    assert started.status_code == 200
    assert c.snapshot(task_b.task_id).task.status is TaskStatus.RUNNING


def test_worker_cannot_submit_another_workers_result(controller):
    c = controller
    c.activate(WORKER_A)
    c.activate(WORKER_B)
    task_b = c.submit(
        task_type=TaskType.EMBEDDING, required_capabilities=["embedding"],
    )
    c.schedule()
    offer_b = c.poll_offer(WORKER_B)
    assert c.start_request(offer_b, WORKER_B).status_code == 200
    running = c.snapshot(task_b.task_id)

    forged = c.result_request(offer_b, WORKER_A, output={"private_forged": True})
    assert_denied(forged, 404)
    assert c.snapshot(task_b.task_id) == running
    assert c.attempt_registry.get_receipt(offer_b["attempt_id"]) is None

    receipt, _ = c.accept_result(offer_b, WORKER_B, output={"labels": ["ok"]})
    assert receipt.worker_id == WORKER_B
    assert c.snapshot(task_b.task_id).task.status is TaskStatus.COMPLETED


@pytest.mark.parametrize("change", ["challenge-owner", "signing-key", "nonce-owner"])
def test_forged_node_id_cannot_change_the_authenticated_identity(controller, change):
    c = controller
    c.activate(WORKER_A)
    c.activate(WORKER_B)
    task_b = c.submit(
        task_type=TaskType.EMBEDDING, required_capabilities=["embedding"],
    )
    c.schedule()
    offer_b = c.poll_offer(WORKER_B)
    before_b = c.snapshot(task_b.task_id)

    if change == "challenge-owner":
        # A's one-time nonce cannot authenticate B's identity.
        nonce = c.challenge(WORKER_A, "worker_poll")
        body = {"node_id": WORKER_B, "nonce": nonce}
        signature = create_signature(
            WORKER_B, nonce, c.secrets[WORKER_B],
            purpose="worker_poll", payload_digest=execution_body_digest(body),
        )
    elif change == "signing-key":
        # A's body cannot carry a proof made with B's secret.
        nonce = c.challenge(WORKER_A, "worker_poll")
        body = {"node_id": WORKER_A, "nonce": nonce}
        signature = create_signature(
            WORKER_B, nonce, c.secrets[WORKER_B],
            purpose="worker_poll", payload_digest=execution_body_digest(body),
        )
    else:
        # B's nonce presented as A's identity.
        nonce = c.challenge(WORKER_B, "worker_poll")
        body = {"node_id": WORKER_A, "nonce": nonce}
        signature = create_signature(
            WORKER_A, nonce, c.secrets[WORKER_A],
            purpose="worker_poll", payload_digest=execution_body_digest(body),
        )

    forged = {**body, "signature": signature}
    denied = c.client.post(POLL_PATH, json=forged)
    assert_denied(denied, 401)

    # Authentication identity never follows the claimed body field.
    assert c.snapshot(task_b.task_id) == before_b
    assert c.poll_offer(WORKER_B) == offer_b
    assert c.poll_empty(WORKER_A).content == b""


def test_multi_worker_task_lifecycles_are_independent(controller):
    c = controller
    c.activate(WORKER_A)
    c.activate(WORKER_B)
    task_a = c.submit()
    task_b = c.submit(
        task_type=TaskType.EMBEDDING, required_capabilities=["embedding"],
    )
    c.schedule()
    offer_a = c.poll_offer(WORKER_A)
    offer_b = c.poll_offer(WORKER_B)
    assert offer_a["task_id"] == task_a.task_id
    assert offer_b["task_id"] == task_b.task_id
    assert c.start_request(offer_a, WORKER_A).status_code == 200
    completed_a, _ = c.accept_result(offer_a, WORKER_A, output={"labels": ["a"]})

    # Worker B's lifecycle is untouched by Worker A completing.
    between = c.snapshot(task_b.task_id)
    assert between.task.status is TaskStatus.SCHEDULED
    assert between.attempt.status is AttemptStatus.OFFERED
    assert between.receipt is None
    assert between.task.task_version != c.snapshot(task_a.task_id).task.task_version

    started_b = c.start_request(offer_b, WORKER_B)
    assert started_b.status_code == 200
    receipt_b, _ = c.accept_result(offer_b, WORKER_B, output={"labels": ["b"]})

    final_a = c.snapshot(task_a.task_id)
    final_b = c.snapshot(task_b.task_id)
    assert final_a.task.status is TaskStatus.COMPLETED
    assert final_b.task.status is TaskStatus.COMPLETED
    assert final_a.receipt == completed_a
    assert final_b.receipt == receipt_b
    assert receipt_b.worker_id == WORKER_B
    assert completed_a.attempt_id != receipt_b.attempt_id
    assert completed_a.controller_epoch == receipt_b.controller_epoch == (
        c.attempt_registry.controller_epoch
    )
    assert final_a.task.result.output == {"labels": ["a"]}
    assert final_b.task.result.output == {"labels": ["b"]}


# ======================================================================
# Task 3: trust revocation before and after the start grant
# ======================================================================


def test_trust_revocation_before_start_hides_payload_and_preserves_state(controller):
    c = controller
    c.activate(WORKER_A)
    task = c.submit()
    c.schedule()
    offer = c.poll_offer(WORKER_A)
    before = c.snapshot(task.task_id)
    before_node = c.nodes.get(WORKER_A, refresh_runtime=False)
    assert before.attempt.status is AttemptStatus.OFFERED

    revocation = c.revoke(WORKER_A, expected_version=1)
    assert revocation.status_code == 200
    revoked = revocation.json()
    assert revoked["trust_status"] == TrustStatus.REVOKED.value
    assert revoked["version"] == 2
    assert c.trust_view(WORKER_A).json()["trust_status"] == TrustStatus.REVOKED.value

    # Payload authorization is withdrawn before the grant: no payload may escape.
    denied = c.start_request(offer, WORKER_A)
    assert_denied(denied, 403)
    assert c.snapshot(task.task_id) == before
    assert c.poll_empty(WORKER_A).content == b""

    # A revoked Worker cannot report a result for an attempt it could not start.
    assert_denied(c.result_request(offer, WORKER_A, output={"forged": True}), 409)
    assert c.snapshot(task.task_id) == before

    # Only trust changed; the runtime state of the revoked node is untouched.
    after_node = c.nodes.get(WORKER_A, refresh_runtime=False)
    assert after_node.trust.status is TrustStatus.REVOKED
    assert after_node.runtime == before_node.runtime
    assert c.attempt_registry.get_receipt(UUID(offer["attempt_id"])) is None


def test_trust_revocation_after_start_allows_the_bound_result(controller):
    c = controller
    c.activate(WORKER_A)
    assignment, task = c.prepare_running(WORKER_A)
    running = c.snapshot(task.task_id)
    assert running.task.status is TaskStatus.RUNNING

    revocation = c.revoke(WORKER_A, expected_version=1)
    assert revocation.status_code == 200
    assert c.nodes.get(WORKER_A, refresh_runtime=False).trust.status is TrustStatus.REVOKED
    assert c.snapshot(task.task_id) == running

    # The grant was issued before revocation, so its bound result remains valid.
    receipt, _ = c.accept_result(
        assignment, WORKER_A, output={"labels": ["authorized-before-revocation"]},
    )
    final = c.snapshot(task.task_id)
    assert final.task.status is TaskStatus.COMPLETED
    assert final.attempt.status is AttemptStatus.COMPLETED
    assert final.receipt == receipt
    assert final.task.result.output == {"labels": ["authorized-before-revocation"]}
    assert c.nodes.get(WORKER_A, refresh_runtime=False).trust.status is TrustStatus.REVOKED
    assert c.poll_empty(WORKER_A).content == b""


def test_trust_revocation_does_not_affect_another_workers_in_flight_task(controller):
    c = controller
    c.activate(WORKER_A)
    c.activate(WORKER_B)
    assignment_a, task_a = c.prepare_running(WORKER_A)
    task_b = c.submit(
        task_type=TaskType.EMBEDDING, required_capabilities=["embedding"],
    )
    c.schedule()
    assignment_b = c.poll_offer(WORKER_B)
    assert c.start_request(assignment_b, WORKER_B).status_code == 200
    running_a = c.snapshot(task_a.task_id)
    running_b = c.snapshot(task_b.task_id)

    assert c.revoke(WORKER_A, expected_version=1).status_code == 200

    assert c.snapshot(task_a.task_id) == running_a
    assert c.snapshot(task_b.task_id) == running_b
    receipt_b, _ = c.accept_result(assignment_b, WORKER_B, output={"labels": ["b"]})
    assert c.snapshot(task_b.task_id).receipt == receipt_b
    # Worker A's already-granted attempt is still result-eligible.
    receipt_a, _ = c.accept_result(assignment_a, WORKER_A, output={"labels": ["a"]})
    assert c.snapshot(task_a.task_id).receipt == receipt_a


# ======================================================================
# Task 4: Controller restart over the existing lifespan mechanism
# ======================================================================


def test_controller_restart_rotates_epoch_and_rejects_the_old_live_attempt(
    controller_app, idle_runner,
):
    app, secrets, clock = controller_app
    with TestClient(app) as client:
        first = E2EController(app, client, secrets, clock)
        first_dispatcher = first.dispatcher
        first.activate(WORKER_A)
        assignment, task = first.prepare_running(WORKER_A)
        old_epoch = first.attempt_registry.controller_epoch
        assert first.snapshot(task.task_id).task.status is TaskStatus.RUNNING
        # Proofs issued before shutdown stay cryptographically valid, but must
        # not authorize anything on the restarted Controller.
        pending_start = first.proof(
            WORKER_A, "worker_start", first.assignment_fields(assignment),
        )
        pending_poll = first.proof(WORKER_A, "worker_poll", {})
        old_attempt = UUID(assignment["attempt_id"])

    assert not hasattr(app.state, "execution_runner")
    assert not hasattr(app.state, "execution_dispatcher")

    with TestClient(app) as client:
        restarted = E2EController(app, client, secrets, clock)
        new_epoch = restarted.attempt_registry.controller_epoch
        assert new_epoch != old_epoch
        assert restarted.dispatcher is not first_dispatcher

        # Old task state belongs to the previous Controller instance.
        with pytest.raises(TaskNotFound):
            restarted.snapshot(task.task_id)
        assert restarted.attempt_registry.get_receipt(old_attempt) is None

        # Old proofs were issued by the previous lifecycle and their nonces are
        # invalidated, so they fail authentication before execution lookup.
        old_start = restarted.client.post(START_PATH, json=pending_start)
        assert_denied(old_start, 401)
        old_poll = restarted.client.post(POLL_PATH, json=pending_poll)
        assert_denied(old_poll, 401)

        # A fresh, valid proof for the old Attempt still cannot authorize it.
        fresh_start = restarted.proof(
            WORKER_A, "worker_start", first.assignment_fields(assignment),
        )
        assert_denied(restarted.client.post(START_PATH, json=fresh_start), 404)
        fresh_poll = restarted.proof(WORKER_A, "worker_poll", {})
        fresh_poll_response = restarted.client.post(POLL_PATH, json=fresh_poll)
        assert fresh_poll_response.status_code == 204
        assert fresh_poll_response.content == b""

        # The restarted Controller serves new work under its own epoch.
        new_assignment, new_task = restarted.prepare_running(WORKER_A)
        assert new_assignment["controller_epoch"] == str(new_epoch)
        assert new_epoch != old_epoch
        receipt, _ = restarted.accept_result(
            new_assignment, WORKER_A, output={"labels": ["new-epoch"]},
        )
        final = restarted.snapshot(new_task.task_id)
        assert final.task.status is TaskStatus.COMPLETED
        assert final.receipt == receipt
        assert receipt.controller_epoch == new_epoch


def test_restart_does_not_reuse_an_accepted_receipt_or_overwrite_new_state(
    controller_app, idle_runner,
):
    app, secrets, clock = controller_app
    with TestClient(app) as client:
        first = E2EController(app, client, secrets, clock)
        first.activate(WORKER_A)
        assignment, task = first.prepare_running(WORKER_A)
        old_receipt, _ = first.accept_result(
            assignment, WORKER_A, output={"labels": ["old-epoch"]},
        )
        old_epoch = first.attempt_registry.controller_epoch
        old_task_id = task.task_id
        old_attempt = UUID(assignment["attempt_id"])

    with TestClient(app) as client:
        restarted = E2EController(app, client, secrets, clock)
        assert restarted.attempt_registry.controller_epoch != old_epoch
        assert restarted.attempt_registry.get_receipt(old_attempt) is None
        with pytest.raises(TaskNotFound):
            restarted.snapshot(old_task_id)

        # Replaying the old accepted Result content cannot reach any new state.
        stale = restarted.proof(
            WORKER_A, "worker_result",
            restarted.result_fields(assignment, output={"labels": ["old-epoch"]}),
        )
        assert_denied(restarted.client.post(RESULT_PATH, json=stale), 404)
        old_receipt_text = json.dumps(old_receipt.model_dump(mode="json"))
        assert old_receipt_text not in restarted.client.post(RESULT_PATH, json=stale).text

        # New epoch work is independent of the old receipt.
        new_assignment, new_task = restarted.prepare_running(WORKER_A)
        assert new_assignment["controller_epoch"] != str(old_epoch)
        new_receipt, _ = restarted.accept_result(
            new_assignment, WORKER_A, output={"labels": ["new-epoch"]},
        )
        assert new_receipt.attempt_id != old_receipt.attempt_id
        assert new_receipt.task_id != old_receipt.task_id
        assert new_receipt.controller_epoch != old_receipt.controller_epoch
        assert new_receipt.controller_epoch == restarted.attempt_registry.controller_epoch

        before_replay = restarted.snapshot(new_task.task_id)
        stale_again = restarted.proof(
            WORKER_A, "worker_result",
            restarted.result_fields(assignment, output={"labels": ["old-epoch"]}),
        )
        assert_denied(restarted.client.post(RESULT_PATH, json=stale_again), 404)
        assert restarted.snapshot(new_task.task_id) == before_replay


# ======================================================================
# Task 5: lifecycle anomalies and terminal-state preservation
# ======================================================================


def test_empty_poll_returns_204_without_mutating_controller_state(controller):
    c = controller
    c.activate(WORKER_A)
    before_nodes = c.all_nodes()

    first = c.client.post(POLL_PATH, json=c.poll_proof(WORKER_A))
    second = c.client.post(POLL_PATH, json=c.poll_proof(WORKER_A))
    for response in (first, second):
        assert response.status_code == 204
        assert response.content == b""
    assert c.tasks.list_tasks() == []
    assert c.all_nodes() == before_nodes


def test_cancel_before_start_cannot_release_the_payload(controller):
    c = controller
    c.activate(WORKER_A)
    task = c.submit()
    c.schedule()
    offer = c.poll_offer(WORKER_A)
    before = c.snapshot(task.task_id)

    cancelled = c.dispatcher.cancel(task.task_id, before.task.task_version)
    assert cancelled.status is TaskStatus.CANCELLED
    after = c.snapshot(task.task_id)
    assert after.task.status is TaskStatus.CANCELLED
    assert after.attempt.status is AttemptStatus.CANCELLED
    assert after.task.task_version == before.task.task_version + 1
    assert after.receipt is None

    assert_denied(c.start_request(offer, WORKER_A), 409)
    assert_denied(c.result_request(offer, WORKER_A, output={"forged": True}), 409)
    assert c.snapshot(task.task_id) == after
    assert PRIVATE_MARKER not in repr(after.task)


@pytest.mark.parametrize("observed_by", ["start", "runner"])
def test_expired_offer_cannot_release_payload(controller, observed_by):
    c = controller
    c.activate(WORKER_A)
    task = c.submit()
    c.schedule()
    offer = c.poll_offer(WORKER_A)
    before = c.snapshot(task.task_id)

    c.clock.wall = datetime.fromisoformat(offer["expires_at"])
    assert c.poll_empty(WORKER_A).content == b""
    if observed_by == "runner":
        assert c.tick() is True

    assert_denied(c.start_request(offer, WORKER_A), 410)
    expired = c.snapshot(task.task_id)
    assert expired.task.status is TaskStatus.FAILED
    assert expired.task.error_code == "execution_timeout"
    assert expired.task.task_version == before.task.task_version + 1
    assert expired.attempt.status is AttemptStatus.EXPIRED
    assert expired.attempt.started_at is None
    assert expired.receipt is None

    # Terminal state cannot be reopened by a fresh proof in either direction.
    assert_denied(c.start_request(offer, WORKER_A), 410)
    assert_denied(c.result_request(offer, WORKER_A, output={"late": True}), 410)
    assert c.snapshot(task.task_id) == expired
    assert PRIVATE_MARKER not in repr(expired.task)


def test_expiration_during_execution_rejects_a_late_result(controller):
    c = controller
    c.activate(WORKER_A)
    assignment, task = c.prepare_running(WORKER_A)
    running = c.snapshot(task.task_id)
    c.clock.wall = datetime.fromisoformat(assignment["expires_at"])

    assert_denied(
        c.result_request(assignment, WORKER_A, output={"late": True}), 410,
    )
    expired = c.snapshot(task.task_id)
    assert expired.task.status is TaskStatus.FAILED
    assert expired.task.error_code == "execution_timeout"
    assert expired.task.task_version == running.task.task_version + 1
    assert expired.attempt.status is AttemptStatus.EXPIRED
    # The attempt was already running, so its start timestamp is preserved.
    assert expired.attempt.started_at == running.attempt.started_at
    assert expired.attempt.finished_at == datetime.fromisoformat(assignment["expires_at"])
    assert expired.receipt is None

    assert_denied(
        c.result_request(assignment, WORKER_A, output={"late": True}), 410,
    )
    assert c.snapshot(task.task_id) == expired


def test_worker_failure_result_is_terminal_and_redacted(controller):
    c = controller
    c.activate(WORKER_A)
    assignment, task = c.prepare_running(WORKER_A)
    running = c.snapshot(task.task_id)

    receipt, response = c.accept_result(
        assignment, WORKER_A, success=False,
        error_code="private_worker_error_code",
        error_message="private worker diagnostic",
    )
    failure = c.snapshot(task.task_id)
    assert failure.task.status is TaskStatus.FAILED
    assert failure.attempt.status is AttemptStatus.FAILED
    assert failure.task.task_version == running.task.task_version + 1
    assert failure.task.error_code == "worker_execution_failed"
    assert failure.task.result.success is False
    assert failure.task.result.output is None
    assert failure.task.result.error_message is None
    assert failure.task.result.error_code == "worker_execution_failed"
    assert failure.receipt == receipt
    assert receipt.status is TaskStatus.FAILED
    for private in (
        "private_worker_error_code", "private worker diagnostic", PRIVATE_MARKER,
    ):
        assert private not in response.text
        assert private not in repr(failure.task)


def test_duplicate_identical_result_returns_the_original_receipt(controller):
    c = controller
    c.activate(WORKER_A)
    assignment, task = c.prepare_running(WORKER_A)

    first_receipt, first_response = c.accept_result(
        assignment, WORKER_A, output={"labels": ["idempotent"]},
    )
    accepted = c.snapshot(task.task_id)

    retry = c.result_request(assignment, WORKER_A, output={"labels": ["idempotent"]})
    retry_receipt = parse_receipt(retry)
    assert retry_receipt == first_receipt
    assert retry.json() == first_response.json()
    assert c.snapshot(task.task_id) == accepted
    assert c.snapshot(task.task_id).task.task_version == accepted.task.task_version


def test_conflicting_result_cannot_replace_the_accepted_receipt(controller):
    c = controller
    c.activate(WORKER_A)
    assignment, task = c.prepare_running(WORKER_A)
    accepted_receipt, _ = c.accept_result(assignment, WORKER_A, output={"labels": ["first"]})
    accepted = c.snapshot(task.task_id)

    conflict = c.result_request(
        assignment, WORKER_A, output={"labels": ["private-conflicting-output"]},
    )
    assert_denied(conflict, 409, "private-conflicting-output")
    assert c.snapshot(task.task_id) == accepted
    assert c.snapshot(task.task_id).receipt == accepted_receipt
    assert c.snapshot(task.task_id).task.result.output == {"labels": ["first"]}


def test_worker_proofs_are_single_use_on_every_endpoint(controller):
    c = controller
    c.activate(WORKER_A)
    task = c.submit()
    c.schedule()

    poll_request = c.poll_proof(WORKER_A)
    polled = c.client.post(POLL_PATH, json=poll_request)
    assert polled.status_code == 200
    offer = polled.json()
    assert_denied(c.client.post(POLL_PATH, json=poll_request), 401)

    start_request = c.proof(WORKER_A, "worker_start", c.assignment_fields(offer))
    started = c.client.post(START_PATH, json=start_request)
    assert started.status_code == 200
    running = c.snapshot(task.task_id)
    assert_denied(c.client.post(START_PATH, json=start_request), 401)
    assert c.snapshot(task.task_id) == running

    result_request = c.proof(
        WORKER_A, "worker_result", c.result_fields(offer, output={"labels": ["once"]}),
    )
    accepted = c.client.post(RESULT_PATH, json=result_request)
    completed = c.snapshot(task.task_id)
    parse_receipt(accepted)
    assert_denied(c.client.post(RESULT_PATH, json=result_request), 401)
    assert c.snapshot(task.task_id) == completed


def test_duplicate_start_cannot_release_payload_twice(controller):
    c = controller
    c.activate(WORKER_A)
    task = c.submit()
    c.schedule()
    offer = c.poll_offer(WORKER_A)
    assert c.start_request(offer, WORKER_A).status_code == 200
    running = c.snapshot(task.task_id)

    duplicate = c.start_request(offer, WORKER_A)
    assert_denied(duplicate, 409)
    assert PRIVATE_MARKER not in duplicate.text
    assert c.snapshot(task.task_id) == running
    assert len(c.attempt_registry.list_offers_for_worker(WORKER_A)) == 0


def test_stale_controller_epoch_is_rejected_for_start_and_result(controller):
    c = controller
    c.activate(WORKER_A)
    task = c.submit()
    c.schedule()
    offer = c.poll_offer(WORKER_A)
    stale_epoch = str(uuid4())
    before = c.snapshot(task.task_id)

    stale_start = c.start_request(
        offer, WORKER_A, changes={"controller_epoch": stale_epoch},
    )
    assert_denied(stale_start, 409, stale_epoch)
    assert c.snapshot(task.task_id) == before

    assert c.start_request(offer, WORKER_A).status_code == 200
    running = c.snapshot(task.task_id)
    stale_result = c.result_request(
        offer, WORKER_A, output={"forged": True},
        changes={"controller_epoch": stale_epoch},
    )
    assert_denied(stale_result, 409, stale_epoch)
    assert c.snapshot(task.task_id) == running

    receipt, _ = c.accept_result(offer, WORKER_A, output={"labels": ["fresh"]})
    assert c.snapshot(task.task_id).receipt == receipt


@pytest.mark.parametrize("observed_by", ["poll", "start"])
def test_runtime_offline_denies_new_payload_grants(controller, observed_by):
    c = controller
    c.activate(WORKER_A)
    task = c.submit()
    c.schedule()
    offer = c.poll_offer(WORKER_A)
    before = c.snapshot(task.task_id)
    before_node = c.nodes.get(WORKER_A, refresh_runtime=False)
    assert before_node.runtime.status is RuntimeStatus.ONLINE

    c.clock.heartbeat = 15.0
    live = c.nodes.get_live_snapshot(WORKER_A)
    assert live.runtime.status is RuntimeStatus.OFFLINE
    if observed_by == "poll":
        assert c.poll_empty(WORKER_A).content == b""

    assert_denied(c.start_request(offer, WORKER_A), 403)
    assert c.snapshot(task.task_id) == before
    # A denied Start must not rewrite the stored runtime state.
    assert c.nodes.get(WORKER_A, refresh_runtime=False) == before_node


def test_trust_expiry_denies_new_payload_grants(controller):
    c = controller
    c.activate(WORKER_A, trust_minutes=2)
    task = c.submit()
    c.schedule()
    offer = c.poll_offer(WORKER_A)
    before = c.snapshot(task.task_id)
    trust = c.nodes.get(WORKER_A, refresh_runtime=False).trust
    assert trust.expires_at is not None

    c.clock.wall = trust.expires_at
    assert c.clock.wall < datetime.fromisoformat(offer["expires_at"])
    assert c.poll_empty(WORKER_A).content == b""

    assert_denied(c.start_request(offer, WORKER_A), 403)
    assert c.snapshot(task.task_id) == before
    assert c.attempt_registry.get_receipt(UUID(offer["attempt_id"])) is None


# ======================================================================
# Task 6: concurrency safety using Events and Barriers
# ======================================================================


def test_concurrent_poll_requests_return_one_unchanged_assignment(controller):
    c = controller
    c.activate(WORKER_A)
    task = c.submit()
    c.schedule()
    before = c.snapshot(task.task_id)
    before_nodes = c.all_nodes()
    proofs = [c.poll_proof(WORKER_A) for _ in range(3)]
    barrier = Barrier(3)

    def poll(proof):
        barrier.wait(CONCURRENCY_TIMEOUT)
        return c.client.post(POLL_PATH, json=proof)

    with ThreadPoolExecutor(max_workers=3) as workers:
        futures = [workers.submit(poll, proof) for proof in proofs]
        responses = [future.result(timeout=CONCURRENCY_TIMEOUT) for future in futures]

    assert all(response.status_code == 200 for response in responses)
    bodies = [response.json() for response in responses]
    assert bodies[0] == bodies[1] == bodies[2]
    assert set(bodies[0]) == ASSIGNMENT_FIELDS
    assert c.snapshot(task.task_id) == before
    assert c.all_nodes() == before_nodes
    assert len(c.attempt_registry.list_offers_for_worker(WORKER_A)) == 1


def test_concurrent_start_requests_publish_exactly_one_grant(controller, monkeypatch):
    c = controller
    c.activate(WORKER_A)
    task = c.submit()
    c.schedule()
    offer = c.poll_offer(WORKER_A)
    before = c.snapshot(task.task_id)
    first_proof = c.proof(WORKER_A, "worker_start", c.assignment_fields(offer))
    second_proof = c.proof(WORKER_A, "worker_start", c.assignment_fields(offer))
    assert first_proof["nonce"] != second_proof["nonce"]

    first, second = ordered_execution_race(
        c.race_harness(), monkeypatch, TaskStatus.RUNNING,
        lambda: c.client.post(START_PATH, json=first_proof),
        lambda: c.client.post(START_PATH, json=second_proof),
    )
    granted = first.result(timeout=CONCURRENCY_TIMEOUT)
    denied = second.result(timeout=CONCURRENCY_TIMEOUT)
    assert granted.status_code == 200
    assert granted.json()["request"]["payload"] == PRIVATE_PAYLOAD
    assert_denied(denied, 409)

    after = c.snapshot(task.task_id)
    assert after.task.status is TaskStatus.RUNNING
    assert after.attempt.status is AttemptStatus.RUNNING
    assert after.task.task_version == before.task.task_version + 1
    assert c.poll_empty(WORKER_A).content == b""


@pytest.mark.parametrize("start_wins", [True, False], ids=["start-first", "revocation-first"])
def test_concurrent_start_and_trust_revocation_respect_authorization_order(
    controller, monkeypatch, start_wins,
):
    c = controller
    c.activate(WORKER_A)
    task = c.submit()
    c.schedule()
    offer = c.poll_offer(WORKER_A)
    before = c.snapshot(task.task_id)
    start_proof = c.proof(WORKER_A, "worker_start", c.assignment_fields(offer))

    def post_start():
        return c.client.post(START_PATH, json=start_proof)

    def revoke():
        response = c.revoke(WORKER_A, expected_version=1)
        assert response.status_code == 200
        return response

    if start_wins:
        committing, resume = pause_after_task_commit(
            c.race_harness(), monkeypatch, TaskStatus.RUNNING,
        )
        observed_lock = ObservedLock(c.nodes._trust_locks[WORKER_A])
        monkeypatch.setitem(c.nodes._trust_locks, WORKER_A, observed_lock)
        with ThreadPoolExecutor(max_workers=2) as workers:
            start_future = workers.submit(post_start)
            try:
                assert committing.wait(CONCURRENCY_TIMEOUT)
                revoke_future = workers.submit(revoke)
                assert observed_lock.waiting.wait(CONCURRENCY_TIMEOUT)
            finally:
                resume.set()
            start_response = start_future.result(timeout=CONCURRENCY_TIMEOUT)
            revoke_response = revoke_future.result(timeout=CONCURRENCY_TIMEOUT)
        assert start_response.status_code == 200
        assert start_response.json()["request"]["payload"] == PRIVATE_PAYLOAD
        expected_task, expected_attempt = TaskStatus.RUNNING, AttemptStatus.RUNNING
    else:
        entering_gate = Event()
        resume_gate = Event()
        authorize = c.nodes.authorize_execution

        def paused_authorization(*args, **kwargs):
            entering_gate.set()
            assert resume_gate.wait(CONCURRENCY_TIMEOUT)
            return authorize(*args, **kwargs)

        monkeypatch.setattr(c.nodes, "authorize_execution", paused_authorization)
        with ThreadPoolExecutor(max_workers=2) as workers:
            start_future = workers.submit(post_start)
            try:
                assert entering_gate.wait(CONCURRENCY_TIMEOUT)
                revoke_response = workers.submit(revoke).result(
                    timeout=CONCURRENCY_TIMEOUT,
                )
            finally:
                resume_gate.set()
            start_response = start_future.result(timeout=CONCURRENCY_TIMEOUT)
        assert_denied(start_response, 403)
        expected_task, expected_attempt = TaskStatus.SCHEDULED, AttemptStatus.OFFERED

    assert revoke_response.json()["trust_status"] == TrustStatus.REVOKED.value
    after = c.snapshot(task.task_id)
    assert after.task.status is expected_task
    assert after.attempt.status is expected_attempt
    assert after.task.task_version == before.task.task_version + int(start_wins)
    assert after.receipt is None


@pytest.mark.parametrize("start_wins", [True, False], ids=["start-first", "cancellation-first"])
def test_concurrent_start_and_cancellation_preserve_one_transition(
    controller, monkeypatch, start_wins,
):
    c = controller
    c.activate(WORKER_A)
    task = c.submit()
    c.schedule()
    offer = c.poll_offer(WORKER_A)
    before = c.snapshot(task.task_id)
    start_proof = c.proof(WORKER_A, "worker_start", c.assignment_fields(offer))

    def post_start():
        return c.client.post(START_PATH, json=start_proof)

    def cancel():
        return c.dispatcher.cancel(task.task_id, before.task.task_version)

    if start_wins:
        started, cancelled = ordered_execution_race(
            c.race_harness(), monkeypatch, TaskStatus.RUNNING, post_start, cancel,
        )
        assert started.result(timeout=CONCURRENCY_TIMEOUT).status_code == 200
        with pytest.raises(TaskVersionConflict):
            cancelled.result(timeout=CONCURRENCY_TIMEOUT)
        expected_task, expected_attempt = TaskStatus.RUNNING, AttemptStatus.RUNNING
    else:
        cancelled, started = ordered_execution_race(
            c.race_harness(), monkeypatch, TaskStatus.CANCELLED, cancel, post_start,
        )
        assert cancelled.result(timeout=CONCURRENCY_TIMEOUT).status is TaskStatus.CANCELLED
        assert_denied(started.result(timeout=CONCURRENCY_TIMEOUT), 409)
        expected_task, expected_attempt = TaskStatus.CANCELLED, AttemptStatus.CANCELLED

    after = c.snapshot(task.task_id)
    assert after.task.status is expected_task
    assert after.attempt.status is expected_attempt
    assert after.task.task_version == before.task.task_version + 1
    assert after.receipt is None


@pytest.mark.parametrize("result_wins", [True, False], ids=["result-first", "expiration-first"])
def test_concurrent_result_and_expiration_preserve_terminal_state(
    controller, monkeypatch, result_wins,
):
    c = controller
    c.activate(WORKER_A)
    assignment, task = c.prepare_running(WORKER_A)
    running = c.snapshot(task.task_id)
    expires_at = datetime.fromisoformat(assignment["expires_at"])
    proof = c.proof(
        WORKER_A, "worker_result", c.result_fields(assignment, output={"labels": ["race"]}),
    )

    def submit():
        return c.client.post(RESULT_PATH, json=proof)

    def expire():
        c.clock.wall = expires_at
        return c.dispatcher.expire_attempts()

    if result_wins:
        result_future, expire_future = ordered_execution_race(
            c.race_harness(), monkeypatch, TaskStatus.COMPLETED, submit, expire,
        )
        response = result_future.result(timeout=CONCURRENCY_TIMEOUT)
        receipt = parse_receipt(response)
        assert expire_future.result(timeout=CONCURRENCY_TIMEOUT) == []
        expected_task, expected_attempt = TaskStatus.COMPLETED, AttemptStatus.COMPLETED
        expected_receipt = receipt
    else:
        expire_future, result_future = ordered_execution_race(
            c.race_harness(), monkeypatch, TaskStatus.FAILED, expire, submit,
        )
        expired = expire_future.result(timeout=CONCURRENCY_TIMEOUT)
        assert [attempt.attempt_id for attempt in expired] == [
            UUID(assignment["attempt_id"]),
        ]
        assert_denied(result_future.result(timeout=CONCURRENCY_TIMEOUT), 410)
        expected_task, expected_attempt = TaskStatus.FAILED, AttemptStatus.EXPIRED
        expected_receipt = None

    after = c.snapshot(task.task_id)
    assert after.task.status is expected_task
    assert after.attempt.status is expected_attempt
    assert after.task.task_version == running.task.task_version + 1
    assert after.receipt == expected_receipt
    if expected_receipt is None:
        assert after.task.result is None
    else:
        assert after.task.result is not None
        assert after.task.result.output == {"labels": ["race"]}


def test_concurrent_identical_results_share_one_receipt(controller, monkeypatch):
    c = controller
    c.activate(WORKER_A)
    assignment, task = c.prepare_running(WORKER_A)
    running = c.snapshot(task.task_id)
    output = {"labels": ["identical"]}
    first_proof = c.proof(
        WORKER_A, "worker_result", c.result_fields(assignment, output=output),
    )
    second_proof = c.proof(
        WORKER_A, "worker_result", c.result_fields(assignment, output=output),
    )
    assert first_proof["nonce"] != second_proof["nonce"]

    first, second = ordered_execution_race(
        c.race_harness(), monkeypatch, TaskStatus.COMPLETED,
        lambda: c.client.post(RESULT_PATH, json=first_proof),
        lambda: c.client.post(RESULT_PATH, json=second_proof),
    )
    winner = first.result(timeout=CONCURRENCY_TIMEOUT)
    contender = second.result(timeout=CONCURRENCY_TIMEOUT)
    assert winner.status_code == 200
    assert parse_receipt(winner) == parse_receipt(contender)
    assert contender.json() == winner.json()

    after = c.snapshot(task.task_id)
    assert after.task.status is TaskStatus.COMPLETED
    assert after.attempt.status is AttemptStatus.COMPLETED
    assert after.task.task_version == running.task.task_version + 1
    assert after.task.result.output == output


def test_concurrent_conflicting_results_accept_exactly_one_digest(controller, monkeypatch):
    c = controller
    c.activate(WORKER_A)
    assignment, task = c.prepare_running(WORKER_A)
    running = c.snapshot(task.task_id)
    winning_output = {"labels": ["winner"]}
    losing_output = {"labels": ["private-losing-output"]}
    first_proof = c.proof(
        WORKER_A, "worker_result", c.result_fields(assignment, output=winning_output),
    )
    second_proof = c.proof(
        WORKER_A, "worker_result", c.result_fields(assignment, output=losing_output),
    )

    first, second = ordered_execution_race(
        c.race_harness(), monkeypatch, TaskStatus.COMPLETED,
        lambda: c.client.post(RESULT_PATH, json=first_proof),
        lambda: c.client.post(RESULT_PATH, json=second_proof),
    )
    winner = first.result(timeout=CONCURRENCY_TIMEOUT)
    loser = second.result(timeout=CONCURRENCY_TIMEOUT)
    receipt = parse_receipt(winner)
    assert_denied(loser, 409, "private-losing-output")

    after = c.snapshot(task.task_id)
    assert after.task.status is TaskStatus.COMPLETED
    assert after.task.result.output == winning_output
    assert after.task.task_version == running.task.task_version + 1
    assert after.receipt == receipt
    assert receipt.result_digest == ExecutionResponse.model_validate(
        c.result_fields(assignment, output=winning_output),
    ).result_digest()


def test_concurrent_poll_and_start_observe_one_publication_order(controller, monkeypatch):
    c = controller
    c.activate(WORKER_A)
    task = c.submit()
    c.schedule()
    offer = c.poll_offer(WORKER_A)
    start_proof = c.proof(WORKER_A, "worker_start", c.assignment_fields(offer))
    poll_proof = c.poll_proof(WORKER_A)

    started, polled = ordered_execution_race(
        c.race_harness(), monkeypatch, TaskStatus.RUNNING,
        lambda: c.client.post(START_PATH, json=start_proof),
        lambda: c.client.post(POLL_PATH, json=poll_proof),
    )
    assert started.result(timeout=CONCURRENCY_TIMEOUT).status_code == 200
    polled_response = polled.result(timeout=CONCURRENCY_TIMEOUT)
    assert polled_response.status_code == 204
    assert polled_response.content == b""

    running = c.snapshot(task.task_id)
    assert running.task.status is TaskStatus.RUNNING
    assert running.attempt.status is AttemptStatus.RUNNING
    assert c.snapshot(task.task_id) == running


def test_shutdown_joins_in_flight_scheduling_without_leaking_the_old_epoch(
    worker_secrets, admin_credentials, audit_logger, monkeypatch,
):
    app = create_app(
        node_secrets=worker_secrets,
        audit_logger=audit_logger,
        execution_tick_interval=0.01,
    )
    clock = E2EClock(datetime.now(timezone.utc))
    schedule_started = Event()
    release_schedule = Event()
    schedule_finished = Event()
    schedule_calls: list[int] = []
    original_schedule = ExecutionDispatcher.schedule_next

    def gated_schedule(dispatcher):
        schedule_calls.append(1)
        if len(schedule_calls) == 1:
            schedule_started.set()
            assert release_schedule.wait(CONCURRENCY_TIMEOUT)
            task = original_schedule(dispatcher)
            schedule_finished.set()
            return task
        return original_schedule(dispatcher)

    # Gate the very first scheduling entry before the lifespan starts ticking.
    monkeypatch.setattr(ExecutionDispatcher, "schedule_next", gated_schedule)

    with TestClient(app) as client:
        controller = E2EController(app, client, worker_secrets, clock)
        controller.activate(WORKER_A)
        task = controller.submit()
        assert schedule_started.wait(CONCURRENCY_TIMEOUT)
        try:
            # Scheduling is still in flight, so the offer is not published yet.
            assert controller.poll_empty(WORKER_A).content == b""
            # Begin Controller shutdown while the scheduling call is in flight.
            assert client.portal is not None
            client.portal.call(controller.runner.request_stop)
        finally:
            release_schedule.set()

        assert schedule_finished.wait(CONCURRENCY_TIMEOUT)
        assignment = controller.poll_offer(WORKER_A)
        assert assignment["task_id"] == task.task_id
        scheduled = controller.snapshot(task.task_id)
        assert scheduled.task.status is TaskStatus.SCHEDULED
        assert scheduled.attempt.status is AttemptStatus.OFFERED
        old_epoch = controller.attempt_registry.controller_epoch
        task_id = task.task_id

    # The Controller stopped admitting scheduling calls after the joined tick.
    assert schedule_calls == [1]
    assert not hasattr(app.state, "execution_runner")
    assert not hasattr(app.state, "execution_dispatcher")

    # Restore the real scheduler before the restarted lifespan starts ticking.
    monkeypatch.setattr(ExecutionDispatcher, "schedule_next", original_schedule)

    with TestClient(app) as client:
        restarted = E2EController(app, client, worker_secrets, clock)
        assert restarted.attempt_registry.controller_epoch != old_epoch
        # The in-flight publication never leaks into the restarted epoch.
        restarted.poll_empty(WORKER_A)
        with pytest.raises(TaskNotFound):
            restarted.snapshot(task_id)


# ======================================================================
# Task 7: security and state isolation for failed requests
# ======================================================================


def test_failed_worker_requests_do_not_release_payload_or_mutate_state(
    controller, monkeypatch,
):
    c = controller
    c.activate(WORKER_A)
    c.activate(WORKER_B)
    task = c.submit()
    c.schedule()
    offer = c.poll_offer(WORKER_A)
    # A second unrelated task stays queued for the whole failure sequence.
    unrelated = c.submit()
    before = c.snapshot(task.task_id)
    before_unrelated = c.snapshot(unrelated.task_id)
    before_nodes = c.all_nodes()
    before_queue = c.tasks._queue.snapshot()
    before_offers = c.attempt_registry.list_offers_for_worker(WORKER_A)
    assert before_offers and len(before_offers) == 1

    def unexpected_activity(*args, **kwargs):
        pytest.fail("A failed Worker request reached scheduling or redispatch")

    monkeypatch.setattr(c.dispatcher, "schedule_next", unexpected_activity)
    monkeypatch.setattr(c.tasks, "claim_next_task", unexpected_activity)
    monkeypatch.setattr(c.attempt_registry, "create_attempt", unexpected_activity)

    valid_start = c.proof(WORKER_A, "worker_start", c.assignment_fields(offer))
    tampered = dict(valid_start)
    tampered["signature"] = (
        ("0" if valid_start["signature"][0] != "0" else "1")
        + valid_start["signature"][1:]
    )
    failures = [
        c.client.post(START_PATH, json=tampered),
        c.start_request(offer, WORKER_B),
        c.result_request(offer, WORKER_B, output={"forged": True}),
        c.result_request(offer, WORKER_A, output={"before": "start"}),
        c.start_request(offer, WORKER_A, changes={"controller_epoch": str(uuid4())}),
    ]

    for response in failures:
        assert response.status_code in {401, 404, 409}
        assert PRIVATE_MARKER not in response.text
        assert "offer" not in response.json()
    assert c.snapshot(task.task_id) == before
    assert c.snapshot(unrelated.task_id) == before_unrelated
    assert c.all_nodes() == before_nodes
    assert c.tasks._queue.snapshot() == before_queue
    assert c.attempt_registry.list_offers_for_worker(WORKER_A) == before_offers
    assert c.attempt_registry.get_receipt(UUID(offer["attempt_id"])) is None


def test_failed_result_requests_cannot_overwrite_the_accepted_receipt(controller):
    c = controller
    c.activate(WORKER_A)
    c.activate(WORKER_B)
    assignment, task = c.prepare_running(WORKER_A)
    accepted_receipt, _ = c.accept_result(assignment, WORKER_A, output={"labels": ["accepted"]})
    accepted = c.snapshot(task.task_id)
    before_nodes = c.all_nodes()

    tampered_proof = c.proof(
        WORKER_A, "worker_result", c.result_fields(assignment, output={"forged": True}),
    )
    tampered_proof["signature"] = (
        ("0" if tampered_proof["signature"][0] != "0" else "1")
        + tampered_proof["signature"][1:]
    )
    failures = [
        c.client.post(RESULT_PATH, json=tampered_proof),
        c.result_request(assignment, WORKER_B, output={"forged": True}),
        c.result_request(
            assignment, WORKER_A, output={"labels": ["private-conflicting"]},
        ),
        c.result_request(
            assignment, WORKER_A, output={"labels": ["stale"]},
            changes={"controller_epoch": str(uuid4())},
        ),
    ]

    for response in failures:
        assert response.status_code in {401, 404, 409}
        assert PRIVATE_MARKER not in response.text
    assert c.snapshot(task.task_id) == accepted
    assert c.snapshot(task.task_id).receipt == accepted_receipt
    assert c.snapshot(task.task_id).task.result.output == {"labels": ["accepted"]}
    assert c.all_nodes() == before_nodes


def test_denied_start_does_not_create_an_attempt_or_redispatch(controller, monkeypatch):
    c = controller
    c.activate(WORKER_A)
    c.activate(WORKER_B)
    task = c.submit()
    c.schedule()
    offer = c.poll_offer(WORKER_A)
    before = c.snapshot(task.task_id)

    def unexpected_schedule(*args, **kwargs):
        pytest.fail("A denied Start triggered Controller redispatch")

    monkeypatch.setattr(c.dispatcher, "schedule_next", unexpected_schedule)
    monkeypatch.setattr(c.tasks, "claim_next_task", unexpected_schedule)

    denied = [
        c.start_request(offer, WORKER_B),
        c.start_request(offer, WORKER_A, changes={"controller_epoch": str(uuid4())}),
        c.result_request(offer, WORKER_A, output={"forged": True}),
    ]
    for response in denied:
        assert response.status_code in {404, 409}
        assert PRIVATE_MARKER not in response.text

    after = c.snapshot(task.task_id)
    assert after == before
    assert after.task.status is TaskStatus.SCHEDULED
    assert after.attempt.status is AttemptStatus.OFFERED
    assert after.receipt is None
    assert len(c.attempt_registry.list_offers_for_worker(WORKER_A)) == 1
    assert len(c.attempt_registry.list_offers_for_worker(WORKER_B)) == 0
    assert PRIVATE_MARKER not in repr(after.task)


# ======================================================================
# Task 8: Worker API OpenAPI contract
# ======================================================================

WORKER_PATHS = {CHALLENGE_PATH, POLL_PATH, START_PATH, RESULT_PATH}
WORKER_STATUS_CODES = {
    CHALLENGE_PATH: {"200", "401", "413", "422", "429", "503"},
    POLL_PATH: {"200", "204", "401", "413", "422", "500", "503"},
    START_PATH: {"200", "401", "403", "404", "409", "410", "413", "422", "500", "503"},
    RESULT_PATH: {"200", "401", "404", "409", "410", "413", "422", "500", "503"},
}


def _inline_request_schema(operation: dict) -> dict:
    return operation["requestBody"]["content"]["application/json"]["schema"]


def _component_schema(schema: dict, operation: dict, status: str = "200") -> dict:
    reference = operation["responses"][status]["content"]["application/json"]["schema"]
    assert "$ref" in reference
    name = reference["$ref"].rsplit("/", 1)[-1]
    return schema["components"]["schemas"][name]


def test_worker_http_openapi_documents_all_four_operations(controller):
    c = controller
    document = c.client.get("/openapi.json")
    assert document.status_code == 200
    schema = document.json()
    paths = schema["paths"]
    assert {path for path in paths if path.startswith("/api/v1/worker/")} == WORKER_PATHS

    for path in WORKER_PATHS:
        operation = paths[path]["post"]
        assert operation["tags"] == ["Worker"]
        assert operation["requestBody"]["required"] is True
        assert _inline_request_schema(operation)["additionalProperties"] is False
        assert set(operation["responses"]) == WORKER_STATUS_CODES[path]
        assert operation.get("security") is None

    challenge = paths[CHALLENGE_PATH]["post"]
    challenge_schema = _inline_request_schema(challenge)
    assert set(challenge_schema["required"]) == {"node_id", "purpose"}
    assert set(challenge_schema["properties"]["purpose"]["enum"]) == {
        "worker_poll", "worker_start", "worker_result",
    }
    challenge_response = _component_schema(schema, challenge)
    assert set(challenge_response["properties"]) == {"node_id", "nonce", "purpose"}

    poll = paths[POLL_PATH]["post"]
    poll_schema = _inline_request_schema(poll)
    assert set(poll_schema["required"]) == {"node_id", "nonce", "signature"}
    assert set(poll_schema["properties"]) == {"node_id", "nonce", "signature"}
    poll_response = _component_schema(schema, poll)
    assert set(poll_response["properties"]) == ASSIGNMENT_FIELDS
    assert "content" not in poll["responses"]["204"]

    start = paths[START_PATH]["post"]
    start_schema = _inline_request_schema(start)
    assert set(start_schema["required"]) == {
        "node_id", "nonce", "signature", "task_id", "attempt_id", "controller_epoch",
    }
    assert start_schema["properties"]["attempt_id"]["format"] == "uuid"
    assert start_schema["properties"]["controller_epoch"]["format"] == "uuid"
    start_response = _component_schema(schema, start)
    assert set(start_response["required"]) == GRANT_FIELDS
    assert set(start_response["properties"]) == GRANT_FIELDS

    result = paths[RESULT_PATH]["post"]
    result_schema = _inline_request_schema(result)
    assert set(result_schema["required"]) == {
        "node_id", "nonce", "signature", "task_id", "attempt_id",
        "controller_epoch", "success",
    }
    assert set(result_schema["properties"]) == set(result_schema["required"]) | {
        "output", "latency_ms", "error_code", "error_message",
    }
    result_response = _component_schema(schema, result)
    assert set(result_response["properties"]) == RECEIPT_FIELDS

    for path in (START_PATH, RESULT_PATH):
        headers = paths[path]["post"]["responses"]["200"]["headers"]
        assert headers["Cache-Control"]["schema"]["enum"] == ["no-store"]

    docs = c.client.get("/docs")
    assert docs.status_code == 200
    assert docs.headers["content-type"].startswith("text/html")
    assert "openapi.json" in docs.text

