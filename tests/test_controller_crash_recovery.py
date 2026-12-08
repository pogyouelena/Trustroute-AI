"""Stage 4.6.5.6 real-process Controller crash-recovery integration tests.

Independent Controller children run the real FastAPI lifespan under Uvicorn and
a temporary file-backed SQLite database. Test-only child wrappers terminate the
process with ``os._exit`` at existing persistence and publication boundaries;
the parent never relies on graceful shutdown for crash cases.
"""

from __future__ import annotations

import json
import os
import shutil
import sqlite3
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Callable
from uuid import UUID, uuid4

import httpx2 as httpx
import pytest

from backend.database.repository import (
    CONTROLLER_RESTART_EXECUTION_STATE_UNKNOWN,
    SQLiteRepository,
)
from backend.models.execution import AttemptStatus
from backend.models.identity import NodeIdentity, NodeType
from backend.models.runtime_state import ResourceSnapshot, RuntimeStatus
from backend.models.task import TaskRequest, TaskStatus, TaskType
from backend.models.trust_state import DataClassification
from backend.monitoring.heartbeat import create_heartbeat
from backend.nodes.registry import NodeRegistry
from backend.scheduler.engine import SchedulerEngine
from backend.scheduler.router import SchedulerRouter
from backend.scheduler.scorer import SchedulerScorer
from backend.security.execution_body import execution_body_digest
from backend.security.identity import (
    create_signature,
    generate_node_secret,
    registration_digest,
)
from backend.security.task_encryption import (
    TASK_ENCRYPTION_KEY_ENV,
    TaskCipher,
    generate_task_encryption_key,
)
from backend.services.attempt_registry import AttemptRegistry
from backend.services.execution import ExecutionDispatcher
from backend.tasks.registry import TaskRegistry
from backend.tasks.service import TaskService
from backend.tasks.task_queue import TaskQueue
from tests.test_controller_recovery import (
    ATTEMPT_TTL,
    NOW,
    Clock,
    RecoveryHarness,
    build_rich_recovery_state,
    persisted_state,
)


REPO_ROOT = Path(__file__).resolve().parents[1]
CHILD_SCRIPT = Path(__file__).with_name("crash_recovery_child.py")
ADMIN_ID = "crash-recovery-admin"
ADMIN_TOKEN = "crash-recovery-admin-token-0123456789abcdef"
INTERNAL = DataClassification.INTERNAL

HEALTH = "/health"
TASKS = "/api/v1/tasks"
TASK_PATH = TASKS + "/{task_id}"
TASK_RESULT_PATH = TASK_PATH + "/result"
TASK_ATTEMPT_PATH = TASK_PATH + "/attempt"
NODES = "/api/v1/nodes"
NODE_PATH = NODES + "/{node_id}"
TRUST_APPROVE_PATH = "/api/trust/nodes/{node_id}/approve"
RUNTIME_CHALLENGE = "/api/v1/runtime/challenge"
HEARTBEAT = "/api/v1/runtime/heartbeat"
WORKER_CHALLENGE = "/api/v1/worker/challenge"
WORKER_POLL = "/api/v1/worker/poll"
WORKER_START = "/api/v1/worker/start"
WORKER_RESULT = "/api/v1/worker/result"
RECOVERY_STATUS = "/api/v1/recovery/status"
CONFIRM_DRAINED = "/api/v1/recovery/workers/{worker_id}/confirm-drained"

# Exit codes are also asserted by child tests so a scenario cannot silently
# finish through normal shutdown instead of the intended crash boundary.
EXIT_RECOVERY_CHECKPOINT = 90
EXIT_AFTER_RECOVERY_COMMIT = 91
EXIT_CLAIM_FILTERING = 92
EXIT_SCHEDULE_COMMIT = 93
EXIT_START_COMMIT = 94
EXIT_RESULT_BEFORE_COMMIT = 95
EXIT_RESULT_AFTER_COMMIT = 96


@dataclass
class CrashCase:
    tmp_path: Path
    database_path: Path
    database_url: str
    task_key: str
    launch_counter: int = 0

    def next_tag(self, label: str) -> str:
        self.launch_counter += 1
        return f"{label}-{self.launch_counter}"


def make_case(tmp_path: Path, name: str = "crash.db") -> CrashCase:
    database_path = tmp_path / name
    return CrashCase(
        tmp_path=tmp_path,
        database_path=database_path,
        database_url=f"sqlite:///{database_path.as_posix()}",
        task_key=generate_task_encryption_key(),
    )


def admin_headers() -> dict[str, str]:
    return {"Authorization": f"Bearer {ADMIN_TOKEN}"}


def _wait_for(
    predicate: Callable[[], object],
    *,
    timeout: float,
    description: str,
    interval: float = 0.01,
) -> object:
    deadline = time.monotonic() + timeout
    last_error: BaseException | None = None
    while time.monotonic() < deadline:
        try:
            result = predicate()
            if result:
                return result
        except BaseException as error:  # noqa: BLE001 - surfaced below
            last_error = error
        time.sleep(interval)
    message = f"Timed out waiting for {description}"
    if last_error is not None:
        raise AssertionError(message) from last_error
    raise AssertionError(message)


class ChildController:
    def __init__(
        self,
        process: subprocess.Popen,
        *,
        ready: dict | None,
        log_path: Path,
        error_path: Path,
        diagnostics_path: Path | None,
    ):
        self.process = process
        self.ready = ready
        self.log_path = log_path
        self.error_path = error_path
        self.diagnostics_path = diagnostics_path
        self.client: httpx.Client | None = None
        if ready is not None:
            self.client = httpx.Client(
                base_url=f"http://127.0.0.1:{ready['port']}",
                timeout=10.0,
                trust_env=False,
            )

    @property
    def pid(self) -> int:
        return int(self.process.pid)

    @property
    def base_url(self) -> str:
        if self.ready is None:
            raise AssertionError("Child has no readiness record")
        return f"http://127.0.0.1:{self.ready['port']}"

    @property
    def controller_epoch(self) -> UUID:
        return UUID(self.ready["controller_epoch"])

    def output(self) -> str:
        chunks = []
        for path in (self.error_path, self.log_path):
            if path.exists():
                try:
                    chunks.append(path.read_text(encoding="utf-8", errors="replace"))
                except OSError:
                    pass
        return "\n".join(chunks)

    def wait_for_exit(self, timeout: float = 20.0) -> int:
        try:
            return self.process.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            raise AssertionError(
                f"Child {self.pid} did not exit within {timeout}s"
            ) from None

    def kill_abruptly(self, timeout: float = 20.0) -> int:
        if self.process.poll() is None:
            self.process.kill()
        return self.wait_for_exit(timeout=timeout)

    def close(self) -> None:
        if self.client is not None:
            self.client.close()
            self.client = None
        if self.process.poll() is None:
            self.process.kill()
            try:
                self.process.wait(timeout=10.0)
            except subprocess.TimeoutExpired:
                pass

    def wait_ready_health(self, timeout: float = 10.0) -> dict:
        assert self.client is not None
        def check():
            response = self.client.get(HEALTH)
            if response.status_code == 200:
                return response.json()
            return None
        return _wait_for(
            check, timeout=timeout, description="Controller readiness health",
        )

    def read_diagnostics(self) -> dict | None:
        if self.diagnostics_path is None or not self.diagnostics_path.exists():
            return None
        try:
            return json.loads(self.diagnostics_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None

    def wait_diagnostics(
        self,
        predicate: Callable[[dict], bool],
        *,
        timeout: float = 10.0,
        description: str = "Controller diagnostics",
    ) -> dict:
        return _wait_for(
            lambda: (
                data if (data := self.read_diagnostics()) is not None
                and predicate(data) else None
            ),
            timeout=timeout,
            description=description,
        )


def launch_child(
    case: CrashCase,
    *,
    mode: str = "normal",
    tick_interval: float = 0.02,
    max_tasks_per_tick: int | None = None,
    node_secrets: dict[str, str] | None = None,
    wait_ready: bool = True,
    diagnostics: bool = False,
    extra: dict | None = None,
    tag: str = "controller",
    database_url: str | None = None,
) -> ChildController:
    tag = case.next_tag(tag)
    config_path = case.tmp_path / f"{tag}.config.json"
    ready_path = case.tmp_path / f"{tag}.ready.json"
    error_path = case.tmp_path / f"{tag}.error.json"
    log_path = case.tmp_path / f"{tag}.log"
    audit_path = case.tmp_path / f"{tag}.audit.jsonl"
    diagnostics_path = case.tmp_path / f"{tag}.diagnostics.json" if diagnostics else None
    config = {
        "mode": mode,
        "database_url": database_url or case.database_url,
        "task_key": case.task_key,
        "admin_id": ADMIN_ID,
        "admin_token": ADMIN_TOKEN,
        "node_secrets": node_secrets or {},
        "tick_interval": tick_interval,
        **(
            {"max_tasks_per_tick": max_tasks_per_tick}
            if max_tasks_per_tick is not None else {}
        ),
        "ready_file": str(ready_path),
        "error_file": str(error_path),
        "audit_file": str(audit_path),
        "audit_env_file": str(case.tmp_path / f"{tag}.env"),
        **({"diagnostics_file": str(diagnostics_path)} if diagnostics_path else {}),
        **(extra or {}),
    }
    config_path.write_text(json.dumps(config), encoding="utf-8")
    environment = os.environ.copy()
    environment["PYTHONPATH"] = (
        str(REPO_ROOT)
        + (os.pathsep + environment["PYTHONPATH"] if environment.get("PYTHONPATH") else "")
    )
    log_handle = log_path.open("wb")
    try:
        process = subprocess.Popen(
            [sys.executable, str(CHILD_SCRIPT), str(config_path)],
            cwd=str(REPO_ROOT),
            env=environment,
            stdout=log_handle,
            stderr=subprocess.STDOUT,
        )
    finally:
        log_handle.close()
    child = ChildController(
        process,
        ready=None,
        log_path=log_path,
        error_path=error_path,
        diagnostics_path=diagnostics_path,
    )
    if not wait_ready:
        return child
    try:
        def ready():
            if ready_path.exists():
                return json.loads(ready_path.read_text(encoding="utf-8"))
            if process.poll() is not None:
                raise AssertionError(
                    f"Child {process.pid} exited before readiness:\n"
                    + child.output()
                )
            return None

        ready_payload = _wait_for(
            ready, timeout=25.0, description=f"child {tag} readiness",
        )
    except BaseException:
        child.close()
        raise
    child.ready = ready_payload
    child.client = httpx.Client(
        base_url=f"http://127.0.0.1:{ready_payload['port']}",
        timeout=10.0,
        trust_env=False,
    )
    child.wait_ready_health(timeout=10.0)
    return child


def wait_for_path(path: Path, *, timeout: float = 20.0, description: str = "path") -> None:
    _wait_for(path.exists, timeout=timeout, description=description)


def launch_barrier_child(
    case: CrashCase,
    *,
    mode: str,
    node_secrets: dict[str, str],
    tag: str,
) -> tuple[ChildController, Path, Path]:
    marker = case.tmp_path / f"{tag}.marker"
    release = case.tmp_path / f"{tag}.release"
    child = launch_child(
        case,
        mode=mode,
        node_secrets=node_secrets,
        wait_ready=True,
        extra={
            "crash_marker_file": str(marker),
            "crash_release_file": str(release),
        },
        tag=tag,
    )
    return child, marker, release


def crash_child(
    case: CrashCase,
    *,
    mode: str,
    expected_exit_code: int,
    tick_interval: float = 0.02,
    node_secrets: dict[str, str] | None = None,
    extra: dict | None = None,
    tag: str = "crash",
) -> ChildController:
    child = launch_child(
        case,
        mode=mode,
        tick_interval=tick_interval,
        node_secrets=node_secrets,
        wait_ready=False,
        extra=extra,
        tag=tag,
    )
    try:
        exit_code = child.wait_for_exit(timeout=30.0)
    finally:
        child.close()
    assert exit_code == expected_exit_code, (
        f"Expected child exit {expected_exit_code}, got {exit_code}:\n"
        + child.output()
    )
    return child


def recovery_startup_child(
    case: CrashCase,
    *,
    mode: str,
    expected_exit_code: int,
    node_secrets: dict[str, str] | None = None,
    extra: dict | None = None,
    tag: str = "recovery-crash",
) -> ChildController:
    """Launch a child expected to crash during recovery startup."""
    return crash_child(
        case,
        mode=mode,
        expected_exit_code=expected_exit_code,
        tick_interval=3600.0,
        node_secrets=node_secrets,
        extra=extra,
        tag=tag,
    )


def read_repository(case: CrashCase) -> SQLiteRepository:
    cipher = TaskCipher.from_env({TASK_ENCRYPTION_KEY_ENV: case.task_key})

    def open_repository():
        repository = SQLiteRepository.from_url(
            case.database_url, task_cipher=cipher,
        )
        try:
            repository.database.connect()
        except Exception:
            try:
                repository.close()
            except Exception:
                pass
            return None
        return repository

    repository = _wait_for(
        open_repository,
        timeout=10.0,
        description="SQLite repository reopen after process termination",
    )
    return repository


def database_snapshot(case: CrashCase):
    repository = read_repository(case)
    try:
        return {
            "controller": repository.get_controller_state(),
            "nodes": tuple(repository.load_nodes()),
            "tasks": tuple(repository.load_tasks()),
            "queue": tuple(repository.load_pending_queue()),
            "attempts": tuple(repository.load_attempts()),
            "receipts": tuple(repository.list_receipts()),
        }
    finally:
        repository.close()


def seed_rich_recovery_database(case: CrashCase):
    """Create a mixed active/queued/terminal state with production services."""
    cipher = TaskCipher.from_env({TASK_ENCRYPTION_KEY_ENV: case.task_key})
    repository = SQLiteRepository.from_url(
        case.database_url, task_cipher=cipher,
    )
    repository.initialize()
    clock = Clock(NOW)
    nodes = NodeRegistry(repository=repository, clock=lambda: 0.0)
    tasks = TaskService(
        TaskRegistry(repository=repository),
        TaskQueue(),
        repository=repository,
    )
    attempts = AttemptRegistry(repository=repository)
    dispatcher = ExecutionDispatcher(
        task_service=tasks,
        node_registry=nodes,
        scheduler_engine=SchedulerEngine(),
        scheduler_scorer=SchedulerScorer(),
        scheduler_router=SchedulerRouter(),
        attempt_registry=attempts,
        clock=clock,
        attempt_ttl=ATTEMPT_TTL,
        repository=repository,
    )
    harness = RecoveryHarness(
        repository, tasks, nodes, attempts, dispatcher, clock, cipher,
        case.task_key,
    )
    harness.register_worker()
    build_rich_recovery_state(harness)
    before = persisted_state(repository)
    repository.close()
    return before


def repository_persisted_state(case: CrashCase):
    repository = read_repository(case)
    try:
        return persisted_state(repository)
    finally:
        repository.close()


def task_row(case: CrashCase, task_id: str):
    repository = read_repository(case)
    try:
        task = repository.get_task(task_id)
        attempts = [
            attempt for attempt in repository.load_attempts()
            if attempt.task_id == task_id
        ]
        attempt = (
            max(attempts, key=lambda item: item.created_at)
            if attempts else None
        )
        receipt = (
            repository.get_receipt(attempt.attempt_id)
            if attempt is not None else None
        )
        queue = [
            entry for entry in repository.load_pending_queue()
            if entry.task_id == task_id
        ]
        return task, attempt, receipt, queue
    finally:
        repository.close()


def task_status(case: CrashCase, task_id: str) -> TaskStatus:
    task, _, _, _ = task_row(case, task_id)
    assert task is not None
    return task.status


def submit_task(
    child: ChildController,
    *,
    task_type: str = TaskType.CLASSIFICATION.value,
    payload: dict | None = None,
    priority: int = 5,
    required_capabilities: list[str] | None = None,
    data_class: str = "internal",
    marker: str = "crash-recovery-payload",
) -> dict:
    assert child.client is not None
    body = {
        "task_type": task_type,
        "payload": payload if payload is not None else {"text": marker},
        "data_class": data_class,
        "priority": priority,
    }
    if required_capabilities is not None:
        body["required_capabilities"] = required_capabilities
    response = child.client.post(
        TASKS, json=body, headers=admin_headers(),
    )
    assert response.status_code == 201, response.text
    return response.json()


def get_task(child: ChildController, task_id: str) -> dict:
    assert child.client is not None
    response = child.client.get(
        TASK_PATH.format(task_id=task_id), headers=admin_headers(),
    )
    assert response.status_code == 200, response.text
    return response.json()


def get_task_attempt(child: ChildController, task_id: str) -> dict:
    assert child.client is not None
    response = child.client.get(
        TASK_ATTEMPT_PATH.format(task_id=task_id), headers=admin_headers(),
    )
    assert response.status_code == 200, response.text
    return response.json()


def get_task_result(child: ChildController, task_id: str) -> dict:
    assert child.client is not None
    response = child.client.get(
        TASK_RESULT_PATH.format(task_id=task_id), headers=admin_headers(),
    )
    assert response.status_code == 200, response.text
    return response.json()


def get_recovery_status(child: ChildController) -> dict:
    assert child.client is not None
    response = child.client.get(RECOVERY_STATUS, headers=admin_headers())
    assert response.status_code == 200, response.text
    return response.json()


def wait_for_task_status(
    child: ChildController,
    task_id: str,
    statuses: set[TaskStatus],
    *,
    timeout: float = 15.0,
):
    def check():
        task = get_task(child, task_id)
        return task if TaskStatus(task["status"]) in statuses else None
    return _wait_for(
        check,
        timeout=timeout,
        description=f"task {task_id} status in {[s.value for s in statuses]}",
    )


class WorkerHttp:
    """Minimal real-HTTP Worker client using the production request models."""

    def __init__(
        self,
        child: ChildController,
        worker_id: str,
        secret: str,
        capability: str = "classification",
    ):
        assert child.client is not None
        self.child = child
        self.client = child.client
        self.worker_id = worker_id
        self.secret = secret
        self.capability = capability
        self.client = httpx.Client(
            base_url=child.base_url, timeout=10.0, trust_env=False,
        )

    def close(self) -> None:
        self.client.close()

    def _challenge(self, path: str, purpose: str) -> str:
        response = self.client.post(
            path, json={"node_id": self.worker_id, "purpose": purpose}
            if path == WORKER_CHALLENGE
            else {"node_id": self.worker_id},
        )
        assert response.status_code == 200, response.text
        return response.json()["nonce"]

    def register(
        self,
        capability: str | None = None,
        capabilities: list[str] | None = None,
    ):
        registered_capabilities = (
            list(capabilities)
            if capabilities is not None
            else [capability or self.capability]
        )
        nonce = self._challenge(NODES + "/challenge", "register")
        identity = NodeIdentity(
            node_id=self.worker_id,
            name=f"Crash Worker {self.worker_id}",
            node_type=NodeType.EDGE_WORKER,
            endpoint="http://127.0.0.1:9401",
            capabilities=registered_capabilities,
            created_at=datetime.now(timezone.utc),
        )
        signature = create_signature(
            self.worker_id,
            nonce,
            self.secret,
            purpose="register",
            payload_digest=registration_digest(identity),
        )
        response = self.client.post(NODES, json={
            "identity": identity.model_dump(mode="json", exclude={"created_at"}),
            "nonce": nonce,
            "signature": signature,
        })
        assert response.status_code == 201, response.text
        return response.json()

    def heartbeat(
        self,
        *,
        gpu_metrics_available: bool = False,
        gpu_memory_total_mib: float | None = None,
        gpu_memory_used_mib: float | None = None,
        gpu_usage: float | None = None,
        latency_ms: float = 5.0,
    ):
        nonce = self._challenge(RUNTIME_CHALLENGE, "heartbeat")
        metrics = ResourceSnapshot(
            gpu_metrics_available=gpu_metrics_available,
            gpu_memory_total_mib=gpu_memory_total_mib,
            gpu_memory_used_mib=gpu_memory_used_mib,
            gpu_usage=gpu_usage,
            cpu_usage=8,
            memory_usage=12,
            latency_ms=latency_ms,
            collected_at=datetime.now(timezone.utc),
        )
        heartbeat = create_heartbeat(
            self.worker_id, nonce, self.secret, metrics,
        )
        return self.client.post(
            HEARTBEAT, json=heartbeat.model_dump(mode="json"),
        )

    def process_challenge(self, purpose: str) -> str:
        return self._challenge(WORKER_CHALLENGE, purpose)

    def proof(self, purpose: str, fields: dict[str, object]) -> dict:
        nonce = self.process_challenge(purpose)
        body = {"node_id": self.worker_id, "nonce": nonce, **fields}
        body["signature"] = create_signature(
            self.worker_id,
            nonce,
            self.secret,
            purpose=purpose,
            payload_digest=execution_body_digest(body),
        )
        return body

    def poll(self):
        return self.client.post(WORKER_POLL, json=self.proof("worker_poll", {}))

    def poll_offer(self) -> dict:
        response = self.poll()
        assert response.status_code == 200, response.text
        return response.json()

    def start(self, assignment: dict):
        fields = assignment_fields(assignment)
        return self.client.post(
            WORKER_START, json=self.proof("worker_start", fields),
        )

    def result(
        self,
        assignment: dict,
        *,
        success: bool = True,
        output: dict | None = None,
        error_code: str | None = None,
    ):
        fields = assignment_fields(assignment)
        fields["success"] = success
        if output is not None:
            fields["output"] = output
        if not success:
            fields["error_code"] = error_code or "worker_execution_failed"
        return self.client.post(
            WORKER_RESULT, json=self.proof("worker_result", fields),
        )

    def advance_trust(self, expected_version: int = 0):
        response = self.client.post(
            TRUST_APPROVE_PATH.format(node_id=self.worker_id),
            json={
                "expected_version": expected_version,
                "allowed_data_classes": [
                    DataClassification.PUBLIC.value,
                    DataClassification.INTERNAL.value,
                ],
                "expires_at": (
                    datetime.now(timezone.utc) + timedelta(hours=1)
                ).isoformat(),
                "reason": "Crash recovery test approval",
            },
            headers=admin_headers(),
        )
        assert response.status_code == 200, response.text
        return response.json()

    def activate(
        self,
        capability: str | None = None,
        capabilities: list[str] | None = None,
    ):
        node = self.register(
            capability=capability, capabilities=capabilities,
        )
        heartbeat = self.heartbeat()
        assert heartbeat.status_code == 200, heartbeat.text
        self.advance_trust(expected_version=node["trust"]["version"])
        return node


def assignment_fields(assignment: dict) -> dict[str, str]:
    return {
        "task_id": assignment["task_id"],
        "attempt_id": assignment["attempt_id"],
        "controller_epoch": assignment["controller_epoch"],
    }


def wait_for_offer(
    worker: WorkerHttp, *, timeout: float = 15.0,
) -> dict:
    def poll():
        response = worker.poll()
        if response.status_code == 200:
            return response.json()
        assert response.status_code == 204, response.text
        return None
    return _wait_for(
        poll, timeout=timeout, description=f"offer for {worker.worker_id}",
    )


def wait_until_empty_poll(
    worker: WorkerHttp, *, timeout: float = 15.0,
) -> None:
    def poll():
        response = worker.poll()
        return response.status_code == 204
    _wait_for(
        poll, timeout=timeout,
        description=f"empty poll for {worker.worker_id}",
    )


def start_running_task(
    child: ChildController,
    worker: WorkerHttp,
    *,
    priority: int = 5,
    required_capabilities: list[str] | None = None,
    marker: str = "crash-recovery-payload",
) -> tuple[dict, dict, object]:
    submitted = submit_task(
        child,
        priority=priority,
        required_capabilities=required_capabilities,
        marker=marker,
    )
    task_id = submitted["task_id"]
    wait_for_task_status(
        child, task_id, {TaskStatus.SCHEDULED, TaskStatus.RUNNING},
    )
    assignment = wait_for_offer(worker)
    assert assignment["task_id"] == task_id
    start_response = worker.start(assignment)
    assert start_response.status_code == 200, start_response.text
    return submitted, assignment, start_response


def assert_no_worker_payload(response, marker: str) -> None:
    text = response.text
    assert marker not in text
    body = response.json()
    assert set(body) == {"detail"}
    assert "payload" not in text


# ======================================
# C. Task and queue crash recovery
# ======================================


def test_c1_safe_queued_task_survives_abrupt_controller_termination(
    tmp_path, monkeypatch,
):
    case = make_case(tmp_path)
    controller_a = launch_child(case, tick_interval=3600.0, tag="c1-a")
    try:
        submitted = submit_task(controller_a)
        task_id = submitted["task_id"]
        assert TaskStatus(submitted["status"]) is TaskStatus.QUEUED
        epoch_a = controller_a.controller_epoch
        before_crash = database_snapshot(case)
        assert len(before_crash["tasks"]) == 1
        assert len(before_crash["queue"]) == 1
        assert before_crash["attempts"] == ()

        exit_code = controller_a.kill_abruptly()
        assert exit_code != 0
    finally:
        controller_a.close()

    after_crash = database_snapshot(case)
    assert after_crash == before_crash

    controller_b = launch_child(case, tick_interval=3600.0, tag="c1-b")
    try:
        assert controller_b.controller_epoch != epoch_a
        task = get_task(controller_b, task_id)
        assert task["task_id"] == task_id
        assert task["status"] == TaskStatus.QUEUED.value
        assert task["task_version"] == submitted["task_version"]
        assert task["priority"] == submitted["priority"]
        assert task["created_at"] == submitted["created_at"]
        command = get_recovery_status(controller_b)
        assert command["recovered_queued_task_count"] == 1
        assert command["active"] is True
        assert command["recovery_admission"]["awaiting_heartbeat"] == 0
        assert command["recovery_admission"]["awaiting_drain_confirmation"] == 0
        assert database_snapshot(case)["queue"] == after_crash["queue"]
        assert database_snapshot(case)["attempts"] == ()
    finally:
        controller_b.close()


def test_c2_filtering_task_fails_after_crash_at_durable_claim(
    tmp_path, monkeypatch,
):
    case = make_case(tmp_path)
    secret = generate_node_secret()
    worker_id = "crash-filtering-worker"
    controller_a, marker, release = launch_barrier_child(
        case,
        mode="claim_filtering",
        node_secrets={worker_id: secret},
        tag="c2-a",
    )
    try:
        worker = WorkerHttp(controller_a, worker_id, secret)
        try:
            worker.activate()
            submitted = submit_task(controller_a)
            task_id = submitted["task_id"]
            wait_for_path(marker, description="FILTERING commit marker")
            release.write_text("release", encoding="utf-8")
            assert controller_a.wait_for_exit(timeout=30.0) == EXIT_CLAIM_FILTERING
        finally:
            worker.close()
    finally:
        controller_a.close()

    task, attempt, receipt, queue = task_row(case, task_id)
    assert task is not None and task.status is TaskStatus.FILTERING
    assert attempt is None
    assert receipt is None
    assert queue == []

    controller_b = launch_child(case, tick_interval=3600.0, tag="c2-b")
    try:
        recovered = get_task(controller_b, task_id)
        assert recovered["status"] == TaskStatus.FAILED.value
        assert recovered["error_code"] == CONTROLLER_RESTART_EXECUTION_STATE_UNKNOWN
        assert recovered["task_version"] == task.task_version + 1
        assert database_snapshot(case)["attempts"] == ()
        assert database_snapshot(case)["receipts"] == ()
        assert database_snapshot(case)["queue"] == ()
    finally:
        controller_b.close()

    # The interrupted Task is never automatically requeued or retried.
    controller_c = launch_child(case, tick_interval=0.02, tag="c2-c")
    try:
        assert get_task(controller_c, task_id)["status"] == TaskStatus.FAILED.value
        assert database_snapshot(case)["queue"] == ()
        assert database_snapshot(case)["attempts"] == ()
    finally:
        controller_c.close()


def test_c3_scheduled_attempt_is_cancelled_and_never_offered_again(
    tmp_path, monkeypatch,
):
    case = make_case(tmp_path)
    secret = generate_node_secret()
    worker_id = "crash-scheduled-worker"
    controller_a, marker, release = launch_barrier_child(
        case,
        mode="schedule_commit",
        node_secrets={worker_id: secret},
        tag="c3-a",
    )
    try:
        worker = WorkerHttp(controller_a, worker_id, secret)
        try:
            worker.activate()
            submitted = submit_task(controller_a)
            task_id = submitted["task_id"]
            wait_for_path(marker, description="schedule commit marker")
            release.write_text("release", encoding="utf-8")
            assert controller_a.wait_for_exit(timeout=30.0) == EXIT_SCHEDULE_COMMIT
        finally:
            worker.close()
    finally:
        controller_a.close()

    task, attempt, receipt, queue = task_row(case, task_id)
    assert task is not None and task.status is TaskStatus.SCHEDULED
    assert attempt is not None and attempt.status is AttemptStatus.OFFERED
    assert receipt is None
    assert queue == []
    scheduled_attempt_id = attempt.attempt_id
    scheduled_epoch = attempt.controller_epoch
    scheduled_worker = attempt.worker_id

    controller_b = launch_child(
        case,
        tick_interval=3600.0,
        node_secrets={worker_id: secret},
        diagnostics=True,
        tag="c3-b",
    )
    try:
        recovered = get_task(controller_b, task_id)
        assert recovered["status"] == TaskStatus.FAILED.value
        assert recovered["error_code"] == CONTROLLER_RESTART_EXECUTION_STATE_UNKNOWN
        assert recovered["task_version"] == task.task_version + 1
        attempt_view = get_task_attempt(controller_b, task_id)
        historical = attempt_view["attempt"]
        assert historical["attempt_id"] == str(scheduled_attempt_id)
        assert historical["worker_id"] == scheduled_worker
        assert historical["status"] == AttemptStatus.CANCELLED.value
        assert historical["controller_epoch"] == str(scheduled_epoch)
        assert attempt_view["receipt"] is None
        diagnostics = controller_b.wait_diagnostics(
            lambda data: data["active_attempt_count"] == 0,
            description="empty current attempt/reservation index",
        )
        assert diagnostics["reservations"] == []
        assert diagnostics["queue_size"] == 0
        assert database_snapshot(case)["queue"] == ()
        command = get_recovery_status(controller_b)
        assert command["recovery_admission"]["awaiting_drain_confirmation"] == 1

        # No current Offer or Start grant exists for the historical Attempt.
        worker_b = WorkerHttp(controller_b, worker_id, secret)
        try:
            wait_until_empty_poll(worker_b)
            assignment = {
                "task_id": task_id,
                "attempt_id": str(scheduled_attempt_id),
                "controller_epoch": str(scheduled_epoch),
            }
            stale_start = worker_b.start(assignment)
            assert stale_start.status_code in {403, 404, 409, 422}
            assert_no_worker_payload(stale_start, "NOT_PRESENT")
        finally:
            worker_b.close()
    finally:
        controller_b.close()


def test_c4_running_attempt_is_cancelled_and_worker_isolated(
    tmp_path, monkeypatch,
):
    case = make_case(tmp_path)
    secret = generate_node_secret()
    worker_id = "crash-running-worker"
    controller_a = launch_child(
        case,
        mode="start_commit",
        node_secrets={worker_id: secret},
        tag="c4-a",
    )
    try:
        worker = WorkerHttp(controller_a, worker_id, secret)
        try:
            worker.activate()
            submitted = submit_task(controller_a)
            task_id = submitted["task_id"]
            wait_for_task_status(controller_a, task_id, {TaskStatus.SCHEDULED})
            assignment = wait_for_offer(worker)
            start_response = worker.start(assignment)
            # The child exits after the Start transaction commits, so the HTTP
            # connection may fail before a response is delivered.
            assert start_response.status_code in {200, 500}
        except httpx.HTTPError:
            pass
        finally:
            worker.close()
        assert controller_a.wait_for_exit(timeout=30.0) == EXIT_START_COMMIT
    finally:
        controller_a.close()

    task, attempt, receipt, queue = task_row(case, task_id)
    assert task is not None and task.status is TaskStatus.RUNNING
    assert attempt is not None and attempt.status is AttemptStatus.RUNNING
    assert receipt is None
    assert queue == []
    historical_attempt_id = attempt.attempt_id
    historical_epoch = attempt.controller_epoch
    historical_created = attempt.created_at
    historical_expires = attempt.expires_at
    historical_trust = attempt.selected_trust_version
    task_selected_node = task.selected_node_id
    task_selected_trust = task.selected_trust_version

    controller_b = launch_child(
        case,
        tick_interval=3600.0,
        node_secrets={worker_id: secret},
        diagnostics=True,
        tag="c4-b",
    )
    try:
        node_response = controller_b.client.get(
            NODE_PATH.format(node_id=worker_id),
        ) if controller_b.client else None
        assert node_response is not None and node_response.status_code == 200
        assert node_response.json()["runtime"]["status"] == RuntimeStatus.OFFLINE.value

        recovered = get_task(controller_b, task_id)
        assert recovered["status"] == TaskStatus.FAILED.value
        assert recovered["error_code"] == CONTROLLER_RESTART_EXECUTION_STATE_UNKNOWN
        assert recovered["task_version"] == task.task_version + 1
        assert recovered["selected_node_id"] == task_selected_node
        assert recovered["selected_trust_version"] == task_selected_trust
        attempt_view = get_task_attempt(controller_b, task_id)
        historical = attempt_view["attempt"]
        assert historical["attempt_id"] == str(historical_attempt_id)
        assert historical["worker_id"] == worker_id
        assert historical["status"] == AttemptStatus.CANCELLED.value
        assert historical["controller_epoch"] == str(historical_epoch)
        assert historical["created_at"] == historical_created.isoformat().replace(
            "+00:00", "Z",
        )
        assert historical["selected_trust_version"] == historical_trust
        assert attempt_view["receipt"] is None
        diagnostics = controller_b.wait_diagnostics(
            lambda data: data["active_attempt_count"] == 0,
            description="no current execution after RUNNING recovery",
        )
        assert diagnostics["reservations"] == []
        command = get_recovery_status(controller_b)
        assert command["recovery_admission"]["awaiting_drain_confirmation"] == 1
        assert command["recovery_admission"]["isolated"] == 1

        worker_b = WorkerHttp(controller_b, worker_id, secret)
        try:
            wait_until_empty_poll(worker_b)
            stale = worker_b.start({
                "task_id": task_id,
                "attempt_id": str(historical_attempt_id),
                "controller_epoch": str(historical_epoch),
            })
            assert stale.status_code in {403, 404, 409, 422}
            assert_no_worker_payload(stale, "NOT_PRESENT")
        finally:
            worker_b.close()
        assert database_snapshot(case)["queue"] == ()
        assert database_snapshot(case)["receipts"] == ()
    finally:
        controller_b.close()


# ======================================
# D. Result acceptance crash boundaries
# ======================================


def _raw_task_result_json(case: CrashCase, task_id: str) -> str | None:
    def read():
        try:
            connection = sqlite3.connect(
                str(case.database_path), timeout=10.0, isolation_level=None,
            )
            try:
                row = connection.execute(
                    "SELECT result_json FROM tasks WHERE task_id = ?",
                    (task_id,),
                ).fetchone()
                return (True, row[0] if row is not None else None)
            finally:
                connection.close()
        except sqlite3.Error:
            return None

    result = _wait_for(
        lambda: (value if (value := read()) is not None else None),
        timeout=10.0,
        description="raw task result read",
    )
    return result[1]


def _drive_result_crash(
    case: CrashCase,
    *,
    mode: str,
    expected_exit_code: int,
    success: bool,
    tag: str,
) -> tuple[str, str, dict]:
    secret = generate_node_secret()
    worker_id = f"{tag}-worker"
    controller_a = launch_child(
        case,
        mode=mode,
        node_secrets={worker_id: secret},
        tag=f"{tag}-a",
    )
    try:
        worker = WorkerHttp(controller_a, worker_id, secret)
        try:
            worker.activate()
            submitted, assignment, _start = start_running_task(
                controller_a, worker, marker=f"result-marker-{tag}",
            )
            result_response = None
            try:
                result_response = worker.result(
                    assignment,
                    success=success,
                    output={"answer": f"committed-{tag}"} if success else None,
                )
                assert result_response.status_code in {200, 500}, (
                    result_response.text
                    + "\n"
                    + (
                        result_response.request.content.decode("utf-8")
                        if result_response.request else ""
                    )
                )
            except httpx.HTTPError:
                pass
        finally:
            worker.close()
        try:
            exit_code = controller_a.wait_for_exit(timeout=30.0)
        except AssertionError as error:
            raise AssertionError(
                f"{error}; result_response="
                f"{None if result_response is None else result_response.status_code}"
                f" {None if result_response is None else result_response.text}"
                f"\nCHILD OUTPUT:\n{controller_a.output()}"
            ) from None
        assert exit_code == expected_exit_code, controller_a.output()
    finally:
        controller_a.close()
    return worker_id, secret, submitted


@pytest.mark.parametrize("success", [True, False])
def test_d1_result_transaction_rolls_back_before_commit(
    tmp_path, monkeypatch, success,
):
    case = make_case(tmp_path)
    worker_id, secret, submitted = _drive_result_crash(
        case,
        mode="result_before_commit",
        expected_exit_code=EXIT_RESULT_BEFORE_COMMIT,
        success=success,
        tag="d1-success" if success else "d1-failure",
    )
    task_id = submitted["task_id"]
    task, attempt, receipt, queue = task_row(case, task_id)
    assert task is not None and task.status is TaskStatus.RUNNING
    assert task.result is None
    assert _raw_task_result_json(case, task_id) is None
    assert attempt is not None and attempt.status is AttemptStatus.RUNNING
    assert receipt is None
    assert queue == []

    controller_b = launch_child(
        case,
        tick_interval=3600.0,
        node_secrets={worker_id: secret},
        diagnostics=True,
        tag="d1-b",
    )
    try:
        recovered = get_task(controller_b, task_id)
        assert recovered["status"] == TaskStatus.FAILED.value
        assert recovered["error_code"] == CONTROLLER_RESTART_EXECUTION_STATE_UNKNOWN
        assert get_task_result(controller_b, task_id)["receipt"] is None
        assert get_task_result(controller_b, task_id)["result"] is None
        attempt_view = get_task_attempt(controller_b, task_id)
        assert attempt_view["receipt"] is None
        assert attempt_view["attempt"]["status"] == AttemptStatus.CANCELLED.value
        diagnostics = controller_b.wait_diagnostics(
            lambda data: data["active_attempt_count"] == 0,
        )
        assert diagnostics["reservations"] == []
        assert database_snapshot(case)["queue"] == ()
        assert database_snapshot(case)["receipts"] == ()

        worker_b = WorkerHttp(controller_b, worker_id, secret)
        try:
            retry = worker_b.result({
                "task_id": task_id,
                "attempt_id": attempt_view["attempt"]["attempt_id"],
                "controller_epoch": attempt_view["attempt"]["controller_epoch"],
            }, success=success)
            assert retry.status_code in {403, 404, 409, 422}
            assert_no_worker_payload(retry, f"result-marker-d1-{'success' if success else 'failure'}")
        finally:
            worker_b.close()
        assert database_snapshot(case)["receipts"] == ()
    finally:
        controller_b.close()


@pytest.mark.parametrize("success", [True, False])
def test_d2_committed_result_survives_lost_response_and_recovery(
    tmp_path, monkeypatch, success,
):
    case = make_case(tmp_path)
    worker_id, secret, submitted = _drive_result_crash(
        case,
        mode="result_after_commit",
        expected_exit_code=EXIT_RESULT_AFTER_COMMIT,
        success=success,
        tag="d2-success" if success else "d2-failure",
    )
    task_id = submitted["task_id"]
    task, attempt, receipt, queue = task_row(case, task_id)
    assert task is not None
    assert task.status is (
        TaskStatus.COMPLETED if success else TaskStatus.FAILED
    )
    assert task.result is not None
    assert task.result.success is success
    assert attempt is not None and attempt.status is (
        AttemptStatus.COMPLETED if success else AttemptStatus.FAILED
    )
    assert receipt is not None
    assert receipt.status is task.status
    assert queue == []
    committed_task_dump = task.model_dump(mode="json")
    committed_attempt_dump = attempt.model_dump(mode="json")
    committed_receipt_dump = receipt.model_dump(mode="json")
    committed_result = task.result.model_copy(deep=True)
    committed_result_json = _raw_task_result_json(case, task_id)
    assert committed_result_json is not None
    assert committed_result.success is success
    if success:
        assert committed_result.output not in (None, "")

    controller_b = launch_child(
        case,
        tick_interval=3600.0,
        node_secrets={worker_id: secret},
        diagnostics=True,
        tag="d2-b",
    )
    try:
        recovered_task = get_task(controller_b, task_id)
        assert recovered_task["status"] == task.status.value
        assert recovered_task["task_version"] == task.task_version
        assert recovered_task["error_code"] == task.error_code
        result_view = get_task_result(controller_b, task_id)
        assert result_view["result"]["success"] is success
        assert result_view["receipt"]["attempt_id"] == str(receipt.attempt_id)
        assert result_view["receipt"]["result_digest"] == receipt.result_digest
        assert result_view["receipt"]["accepted_at"] == (
            receipt.accepted_at.isoformat().replace("+00:00", "Z")
        )
        attempt_view = get_task_attempt(controller_b, task_id)
        assert attempt_view["attempt"] == committed_attempt_dump
        assert attempt_view["receipt"] == committed_receipt_dump
        assert database_snapshot(case)["receipts"] == (receipt,)
        assert _raw_task_result_json(case, task_id) == committed_result_json
        assert database_snapshot(case)["queue"] == ()
        diagnostics = controller_b.wait_diagnostics(
            lambda data: data["active_attempt_count"] == 0,
        )
        assert diagnostics["reservations"] == []

        # The old Worker retry is still rejected under current-epoch isolation
        # and cannot create a second Receipt or overwrite the committed result.
        worker_b = WorkerHttp(controller_b, worker_id, secret)
        try:
            retry = worker_b.result({
                "task_id": task_id,
                "attempt_id": str(receipt.attempt_id),
                "controller_epoch": str(receipt.controller_epoch),
            }, success=True, output={"answer": "must-not-overwrite"})
            assert retry.status_code in {403, 404, 409, 422}
            assert_no_worker_payload(retry, f"result-marker-d2-{'success' if success else 'failure'}")
        finally:
            worker_b.close()
        final_task, final_attempt, final_receipt, _ = task_row(case, task_id)
        assert final_task.result == committed_result
        assert final_attempt == attempt
        assert final_receipt == receipt
        assert len(database_snapshot(case)["receipts"]) == 1
    finally:
        controller_b.close()


# ======================================
# E. Recovery transaction crash boundaries
# ======================================


RECOVERY_CHECKPOINT_STAGES = [
    "after_read",
    "after_first_attempt_close",
    "after_first_task_update",
    "after_queue_removal",
    "before_epoch_rotation",
    "after_epoch_rotation",
]


@pytest.mark.parametrize("stage", RECOVERY_CHECKPOINT_STAGES)
def test_e_pre_commit_recovery_process_death_rolls_back(
    tmp_path, monkeypatch, stage,
):
    case = make_case(tmp_path)
    before = seed_rich_recovery_database(case)

    child = recovery_startup_child(
        case,
        mode="recovery_checkpoint",
        expected_exit_code=EXIT_RECOVERY_CHECKPOINT,
        extra={"stage": stage},
        tag=f"e-{stage}",
    )
    assert child.process.poll() is not None
    assert repository_persisted_state(case) == before

    controller = launch_child(
        case, tick_interval=3600.0, tag=f"e-{stage}-recover",
    )
    try:
        assert controller.controller_epoch != before[4].epoch
        assert database_snapshot(case)["controller"].previous_epoch == before[4].epoch
        snapshot = database_snapshot(case)
        tasks = {task.task_id: task for task in snapshot["tasks"]}
        assert tasks["rollback-filtering"].status is TaskStatus.FAILED
        assert tasks["rollback-filtering"].error_code == (
            CONTROLLER_RESTART_EXECUTION_STATE_UNKNOWN
        )
        assert tasks["rollback-running"].status is TaskStatus.FAILED
        assert tasks["rollback-running"].error_code == (
            CONTROLLER_RESTART_EXECUTION_STATE_UNKNOWN
        )
        assert tasks["rollback-safe"].status is TaskStatus.QUEUED
        assert [entry.task_id for entry in snapshot["queue"]] == ["rollback-safe"]
        assert [attempt.status for attempt in snapshot["attempts"]] == [
            AttemptStatus.CANCELLED,
        ]
        assert snapshot["receipts"] == ()
    finally:
        controller.close()


def test_e_after_recovery_commit_death_keeps_durable_history(
    tmp_path, monkeypatch,
):
    case = make_case(tmp_path)
    before = seed_rich_recovery_database(case)
    committed_child = recovery_startup_child(
        case,
        mode="after_recovery_commit",
        expected_exit_code=EXIT_AFTER_RECOVERY_COMMIT,
        tag="e-after-commit",
    )
    assert committed_child.process.poll() is not None
    committed = repository_persisted_state(case)
    committed_controller = committed[4]
    assert committed_controller.epoch != before[4].epoch
    assert committed_controller.previous_epoch == before[4].epoch
    committed_tasks = {
        task["request"]["task_id"]: task for task in committed[0]
    }
    assert committed_tasks["rollback-filtering"]["status"] == TaskStatus.FAILED.value
    assert committed_tasks["rollback-running"]["status"] == TaskStatus.FAILED.value
    assert committed_tasks["rollback-safe"]["status"] == TaskStatus.QUEUED.value
    assert [entry[0] for entry in committed[1]] == ["rollback-safe"]
    assert [attempt["status"] for attempt in committed[2]] == [
        AttemptStatus.CANCELLED.value,
    ]
    assert committed[3] == ()

    controller = launch_child(
        case, tick_interval=3600.0, tag="e-after-commit-recover",
    )
    try:
        snapshot = database_snapshot(case)
        assert snapshot["controller"].epoch != committed_controller.epoch
        assert snapshot["controller"].previous_epoch == committed_controller.epoch
        tasks = {
            task.task_id: task.model_dump(mode="json")
            for task in snapshot["tasks"]
        }
        for task_id in ("rollback-filtering", "rollback-running"):
            assert tasks[task_id] == committed_tasks[task_id]
        assert tasks["rollback-safe"] == committed_tasks["rollback-safe"]
        assert [entry.task_id for entry in snapshot["queue"]] == ["rollback-safe"]
        assert tuple(
            attempt.model_dump(mode="json")
            for attempt in snapshot["attempts"]
        ) == tuple(committed[2])
        assert snapshot["receipts"] == ()
        assert all(
            task.task_id != "rollback-running"
            for task in snapshot["tasks"]
            if task.status is TaskStatus.QUEUED
        )
    finally:
        controller.close()


# ======================================
# F. Cross-process Controller ownership
# ======================================


def test_f1_concurrent_controller_is_rejected_before_recovery_mutations(
    tmp_path, monkeypatch,
):
    case = make_case(tmp_path)
    secret = generate_node_secret()
    worker_id = "ownership-worker"
    controller_a = launch_child(
        case,
        node_secrets={worker_id: secret},
        tag="f1-a",
    )
    try:
        worker = WorkerHttp(controller_a, worker_id, secret)
        try:
            worker.activate()
        finally:
            worker.close()
        epoch = controller_a.controller_epoch
        before = database_snapshot(case)
        node_count = len(before["nodes"])
        assert node_count == 1

        controller_b = launch_child(
            case,
            node_secrets={worker_id: secret},
            wait_ready=False,
            tag="f1-b",
        )
        try:
            exit_code = controller_b.wait_for_exit(timeout=30.0)
            assert exit_code != 0
            assert controller_b.ready is None
        finally:
            controller_b.close()

        assert controller_a.process.poll() is None
        assert controller_a.controller_epoch == epoch
        assert controller_a.client is not None
        health = controller_a.client.get(HEALTH)
        assert health.status_code == 200
        after = database_snapshot(case)
        assert after == before
        assert len(after["nodes"]) == node_count
        assert after["controller"].epoch == epoch
    finally:
        controller_a.close()


def test_f2_abrupt_termination_releases_ownership_for_replacement(
    tmp_path, monkeypatch,
):
    case = make_case(tmp_path)
    controller_a = launch_child(case, tag="f2-a")
    try:
        epoch_a = controller_a.controller_epoch
        lock_path = case.database_path.with_name(
            case.database_path.name + ".controller.lock",
        )
        assert lock_path.exists()
        exit_code = controller_a.kill_abruptly()
        assert exit_code != 0
    finally:
        controller_a.close()
    assert lock_path.exists()

    controller_c = launch_child(case, tag="f2-c")
    try:
        assert controller_c.controller_epoch != epoch_a
        assert controller_c.client is not None
        assert controller_c.client.get(HEALTH).status_code == 200
        assert lock_path.exists()
    finally:
        controller_c.close()


def test_f_alternate_database_path_representation_uses_same_ownership(
    tmp_path, monkeypatch,
):
    case = make_case(tmp_path)
    controller_a = launch_child(case, tag="f-alt-a")
    try:
        epoch = controller_a.controller_epoch
        alternate = case.database_path.parent / "nested" / ".." / case.database_path.name
        alternate_url = f"sqlite:///{alternate.as_posix()}"
        controller_b = launch_child(
            case,
            wait_ready=False,
            database_url=alternate_url,
            tag="f-alt-b",
        )
        try:
            exit_code = controller_b.wait_for_exit(timeout=30.0)
            assert exit_code != 0
        finally:
            controller_b.close()
        assert controller_a.controller_epoch == epoch
        assert controller_a.client is not None
        assert controller_a.client.get(HEALTH).status_code == 200
        assert database_snapshot(case)["controller"].epoch == epoch
    finally:
        controller_a.close()


# ======================================
# G. Worker epoch isolation across processes
# ======================================


def test_g_old_authentication_and_historical_execution_rejected(
    tmp_path, monkeypatch,
):
    case = make_case(tmp_path)
    secret = generate_node_secret()
    wrong_secret = generate_node_secret()
    worker_id = "epoch-isolation-worker"
    wrong_worker_id = "epoch-isolation-wrong-worker"
    controller_a = launch_child(
        case,
        node_secrets={worker_id: secret, wrong_worker_id: wrong_secret},
        tag="g-a",
    )
    try:
        worker = WorkerHttp(controller_a, worker_id, secret)
        try:
            worker.activate()
            submitted, assignment, _start = start_running_task(
                controller_a, worker, marker="epoch-isolation-payload",
            )
            old_epoch = UUID(assignment["controller_epoch"])
            old_attempt = UUID(assignment["attempt_id"])
            old_nonce = worker.process_challenge("worker_poll")
            old_body = {"node_id": worker_id, "nonce": old_nonce}
            old_body["signature"] = create_signature(
                worker_id,
                old_nonce,
                secret,
                purpose="worker_poll",
                payload_digest=execution_body_digest(old_body),
            )
        finally:
            worker.close()
        assert controller_a.kill_abruptly() != 0
    finally:
        controller_a.close()

    controller_b = launch_child(
        case,
        tick_interval=3600.0,
        node_secrets={worker_id: secret, wrong_worker_id: wrong_secret},
        diagnostics=True,
        tag="g-b",
    )
    try:
        assert controller_b.controller_epoch != old_epoch
        recovered = get_task(controller_b, assignment["task_id"])
        assert recovered["status"] == TaskStatus.FAILED.value
        assert recovered["error_code"] == CONTROLLER_RESTART_EXECUTION_STATE_UNKNOWN
        attempt_view = get_task_attempt(controller_b, assignment["task_id"])
        assert attempt_view["attempt"]["status"] == AttemptStatus.CANCELLED.value
        assert attempt_view["attempt"]["attempt_id"] == str(old_attempt)
        assert attempt_view["attempt"]["controller_epoch"] == str(old_epoch)
        diagnostics = controller_b.wait_diagnostics(
            lambda data: data["active_attempt_count"] == 0,
        )
        assert diagnostics["active_attempts"] == []
        assert diagnostics["reservations"] == []

        # Old challenge/nonce from the terminated Controller lifecycle fails.
        stale_auth = controller_b.client.post(WORKER_POLL, json=old_body)
        assert stale_auth.status_code in {401, 409}
        assert_no_worker_payload(stale_auth, "epoch-isolation-payload")

        worker_b = WorkerHttp(controller_b, worker_id, secret)
        wrong_worker = WorkerHttp(controller_b, wrong_worker_id, wrong_secret)
        try:
            # Fresh authentication succeeds but historical execution does not.
            wait_until_empty_poll(worker_b)
            stale_start = worker_b.start({
                "task_id": assignment["task_id"],
                "attempt_id": assignment["attempt_id"],
                "controller_epoch": assignment["controller_epoch"],
            })
            assert stale_start.status_code in {403, 404, 409, 422}
            assert_no_worker_payload(stale_start, "epoch-isolation-payload")
            stale_result = worker_b.result({
                "task_id": assignment["task_id"],
                "attempt_id": assignment["attempt_id"],
                "controller_epoch": assignment["controller_epoch"],
            }, success=True, output={"answer": "must-not-write"})
            assert stale_result.status_code in {403, 404, 409, 422}
            assert_no_worker_payload(stale_result, "epoch-isolation-payload")

            wrong_worker.activate()
            wrong_start = wrong_worker.start({
                "task_id": assignment["task_id"],
                "attempt_id": assignment["attempt_id"],
                "controller_epoch": assignment["controller_epoch"],
            })
            assert wrong_start.status_code in {403, 404, 409, 422}
            assert_no_worker_payload(wrong_start, "epoch-isolation-payload")
        finally:
            worker_b.close()
            wrong_worker.close()

        # Administrator history remains available and unchanged by retries.
        history = get_task_result(controller_b, assignment["task_id"])
        assert history["status"] == TaskStatus.FAILED.value
        assert history["receipt"] is None
        assert database_snapshot(case)["receipts"] == ()
        assert database_snapshot(case)["queue"] == ()
    finally:
        controller_b.close()


# ======================================
# H. Reconnection, recovery admission and heartbeat ordering
# ======================================


def _recovery_worker_state(status: dict, worker_id: str) -> dict:
    for worker in status["workers"]:
        if worker["worker_id"] == worker_id:
            return worker
    raise AssertionError(f"Worker {worker_id} missing from recovery status")


def test_h_reconnection_admission_and_heartbeat_confirmation_race(
    tmp_path, monkeypatch,
):
    case = make_case(tmp_path)
    secret_a = generate_node_secret()
    secret_b = generate_node_secret()
    worker_a_id = "admission-worker-a"
    worker_b_id = "admission-worker-b"
    node_secrets = {worker_a_id: secret_a, worker_b_id: secret_b}
    controller_a = launch_child(
        case, node_secrets=node_secrets, tag="h-a",
    )
    try:
        worker_a = WorkerHttp(controller_a, worker_a_id, secret_a)
        worker_b = WorkerHttp(controller_a, worker_b_id, secret_b)
        try:
            worker_a.activate(capabilities=["classification"])
            worker_b.activate(
                capabilities=["classification", "special"],
            )
            interrupted = submit_task(
                controller_a,
                priority=10,
                required_capabilities=["classification", "special"],
                marker="interrupted-admission-payload",
            )
            interrupted_id = interrupted["task_id"]
            wait_for_task_status(
                controller_a, interrupted_id, {TaskStatus.SCHEDULED},
            )
            interrupted_assignment = wait_for_offer(worker_b)
            started = worker_b.start(interrupted_assignment)
            assert started.status_code == 200, started.text
        finally:
            worker_a.close()
            worker_b.close()
        assert controller_a.kill_abruptly() != 0
    finally:
        controller_a.close()

    arm = case.tmp_path / "h-heartbeat.arm"
    marker = case.tmp_path / "h-heartbeat.marker"
    release = case.tmp_path / "h-heartbeat.release"
    controller_b = launch_child(
        case,
        mode="heartbeat_delay",
        tick_interval=0.02,
        node_secrets=node_secrets,
        diagnostics=True,
        extra={
            "delay_worker": worker_b_id,
            "heartbeat_arm_file": str(arm),
            "heartbeat_marker_file": str(marker),
            "heartbeat_release_file": str(release),
        },
        tag="h-b",
    )
    workers = []
    try:
        assert controller_b.client is not None
        nodes = {
            node["identity"]["node_id"]: node
            for node in controller_b.client.get(NODES).json()
        }
        assert nodes[worker_a_id]["runtime"]["status"] == RuntimeStatus.OFFLINE.value
        assert nodes[worker_b_id]["runtime"]["status"] == RuntimeStatus.OFFLINE.value
        recovered = get_task(controller_b, interrupted_id)
        assert recovered["status"] == TaskStatus.FAILED.value
        assert recovered["error_code"] == CONTROLLER_RESTART_EXECUTION_STATE_UNKNOWN
        initial_status = get_recovery_status(controller_b)
        assert initial_status["recovery_admission"]["awaiting_heartbeat"] == 1
        assert initial_status["recovery_admission"]["awaiting_drain_confirmation"] == 1

        worker_a = WorkerHttp(controller_b, worker_a_id, secret_a)
        worker_b = WorkerHttp(controller_b, worker_b_id, secret_b)
        workers = [worker_a, worker_b]
        assert worker_a.heartbeat().status_code == 200
        status_with_a = get_recovery_status(controller_b)
        assert _recovery_worker_state(status_with_a, worker_a_id)[
            "admission_state"
        ] == "eligible"
        assert _recovery_worker_state(status_with_a, worker_b_id)[
            "admission_state"
        ] == "waiting_for_drain_confirmation"

        gpu_heartbeat = worker_b.heartbeat(
            gpu_metrics_available=True,
            gpu_memory_total_mib=48 * 1024,
            gpu_memory_used_mib=0,
            gpu_usage=0,
        )
        assert gpu_heartbeat.status_code == 200
        assert _recovery_worker_state(
            get_recovery_status(controller_b), worker_b_id,
        )["admission_state"] == "waiting_for_drain_confirmation"

        epoch = controller_b.controller_epoch
        confirmation_payload = {
            "controller_epoch": str(epoch),
            "confirmed": True,
        }
        self_confirm = worker_b.client.post(
            CONFIRM_DRAINED.format(worker_id=worker_b_id),
            json=confirmation_payload,
            headers={"Authorization": f"Bearer {secret_b}"},
        )
        assert self_confirm.status_code == 401
        wrong_epoch = controller_b.client.post(
            CONFIRM_DRAINED.format(worker_id=worker_b_id),
            json={"controller_epoch": str(uuid4()), "confirmed": True},
            headers=admin_headers(),
        )
        assert wrong_epoch.status_code == 409

        # Worker A can receive a compatible task while Worker B is isolated.
        task_a = submit_task(
            controller_b, priority=10, marker="worker-a-live-task",
        )
        wait_for_task_status(
            controller_b, task_a["task_id"], {TaskStatus.SCHEDULED},
        )
        diagnostics = controller_b.wait_diagnostics(
            lambda data: any(
                attempt["task_id"] == task_a["task_id"]
                for attempt in data["active_attempts"]
            ),
        )
        assert any(
            attempt["worker_id"] == worker_a_id
            for attempt in diagnostics["active_attempts"]
        )

        task_b = submit_task(
            controller_b,
            priority=5,
            required_capabilities=["classification", "special"],
            marker="worker-b-blocked-task",
        )
        blocked_diagnostics = controller_b.wait_diagnostics(
            lambda data: data["queue_size"] >= 1,
        )
        assert not any(
            attempt["task_id"] == task_b["task_id"]
            for attempt in blocked_diagnostics["active_attempts"]
        )
        assert not any(
            reservation["task_id"] == task_b["task_id"]
            for reservation in blocked_diagnostics["reservations"]
        )

        # A heartbeat that reserves its generation before confirmation but
        # completes afterward must not satisfy the post-confirmation rule.
        arm.write_text("armed", encoding="utf-8")
        with ThreadPoolExecutor(max_workers=1) as pool:
            delayed_heartbeat = pool.submit(
                worker_b.heartbeat,
                gpu_metrics_available=True,
                gpu_memory_total_mib=48 * 1024,
                gpu_memory_used_mib=0,
                gpu_usage=0,
            )
            wait_for_path(marker, description="heartbeat completion barrier")
            confirmation = controller_b.client.post(
                CONFIRM_DRAINED.format(worker_id=worker_b_id),
                json=confirmation_payload,
                headers=admin_headers(),
            )
            assert confirmation.status_code == 200, confirmation.text
            assert confirmation.json()["admission_state"] == (
                "waiting_for_heartbeat"
            )
            assert _recovery_worker_state(
                get_recovery_status(controller_b), worker_b_id,
            )["admission_state"] == "waiting_for_heartbeat"
            assert get_task(controller_b, task_b["task_id"])["status"] == (
                TaskStatus.QUEUED.value
            )
            release.write_text("release", encoding="utf-8")
            delayed_response = delayed_heartbeat.result(timeout=20.0)
        assert delayed_response.status_code == 200
        assert _recovery_worker_state(
            get_recovery_status(controller_b), worker_b_id,
        )["admission_state"] == "waiting_for_heartbeat"
        assert get_task(controller_b, task_b["task_id"])["status"] == (
            TaskStatus.QUEUED.value
        )
        not_yet = controller_b.wait_diagnostics(
            lambda data: data["queue_size"] >= 1,
        )
        assert not any(
            attempt["task_id"] == task_b["task_id"]
            for attempt in not_yet["active_attempts"]
        )

        assert worker_b.heartbeat().status_code == 200
        assert _recovery_worker_state(
            get_recovery_status(controller_b), worker_b_id,
        )["admission_state"] == "eligible"
        wait_for_task_status(
            controller_b, task_b["task_id"], {TaskStatus.SCHEDULED},
        )
        task_b_assignment = wait_for_offer(worker_b)
        assert task_b_assignment["task_id"] == task_b["task_id"]
        task_b_started = worker_b.start(task_b_assignment)
        assert task_b_started.status_code == 200, task_b_started.text
        task_b_result = worker_b.result(
            task_b_assignment, success=True,
            output={"answer": "current-epoch-b"},
        )
        assert task_b_result.status_code == 200, task_b_result.text
        wait_for_task_status(
            controller_b, task_b["task_id"], {TaskStatus.COMPLETED},
        )

        task_a_assignment = wait_for_offer(worker_a)
        assert task_a_assignment["task_id"] == task_a["task_id"]
        task_a_started = worker_a.start(task_a_assignment)
        assert task_a_started.status_code == 200, task_a_started.text
        task_a_result = worker_a.result(
            task_a_assignment, success=True,
            output={"answer": "current-epoch-a"},
        )
        assert task_a_result.status_code == 200, task_a_result.text
        wait_for_task_status(
            controller_b, task_a["task_id"], {TaskStatus.COMPLETED},
        )
        final_diagnostics = controller_b.wait_diagnostics(
            lambda data: data["active_attempt_count"] == 0
            and data["reservations"] == [],
        )
        assert final_diagnostics["queue_size"] == 0
        assert database_snapshot(case)["queue"] == ()
        interrupted_row, interrupted_attempt, interrupted_receipt, _ = task_row(
            case, interrupted_id,
        )
        assert interrupted_row.status is TaskStatus.FAILED
        assert interrupted_attempt.status is AttemptStatus.CANCELLED
        assert interrupted_receipt is None
    finally:
        for worker in workers:
            worker.close()
        controller_b.close()


# ======================================
# I. Repeated restart safety
# ======================================


def test_i_three_lifecycles_preserve_history_and_require_new_confirmation(
    tmp_path, monkeypatch,
):
    case = make_case(tmp_path)
    secret_a = generate_node_secret()
    secret_b = generate_node_secret()
    worker_a_id = "repeat-worker-a"
    worker_b_id = "repeat-worker-b"
    node_secrets = {worker_a_id: secret_a, worker_b_id: secret_b}
    controller_a = launch_child(
        case, node_secrets=node_secrets, tag="i-a",
    )
    try:
        worker_a = WorkerHttp(controller_a, worker_a_id, secret_a)
        worker_b = WorkerHttp(controller_a, worker_b_id, secret_b)
        try:
            worker_a.activate(
                capabilities=["classification", "general"],
            )
            worker_b.activate(
                capabilities=["classification", "special"],
            )
            completed_task = submit_task(
                controller_a,
                priority=10,
                required_capabilities=["classification", "general"],
                marker="repeat-completed-payload",
            )
            completed_assignment = wait_for_offer(worker_a)
            assert completed_assignment["task_id"] == completed_task["task_id"]
            assert worker_a.start(completed_assignment).status_code == 200
            assert worker_a.result(
                completed_assignment, success=True,
                output={"answer": "repeat-completed-output"},
            ).status_code == 200
            wait_for_task_status(
                controller_a, completed_task["task_id"], {TaskStatus.COMPLETED},
            )
            completed_epoch = controller_a.controller_epoch
            interrupted = submit_task(
                controller_a,
                priority=5,
                required_capabilities=["classification", "special"],
                marker="repeat-interrupted-payload",
            )
            wait_for_task_status(
                controller_a, interrupted["task_id"], {TaskStatus.SCHEDULED},
            )
            interrupted_assignment = wait_for_offer(worker_b)
            assert worker_b.start(interrupted_assignment).status_code == 200
        finally:
            worker_a.close()
            worker_b.close()
        assert controller_a.kill_abruptly() != 0
    finally:
        controller_a.close()

    completed_id = completed_task["task_id"]
    interrupted_id = interrupted["task_id"]
    completed_before, completed_attempt_before, completed_receipt_before, _ = (
        task_row(case, completed_id)
    )
    assert completed_before.status is TaskStatus.COMPLETED
    assert completed_attempt_before.status is AttemptStatus.COMPLETED
    assert completed_receipt_before is not None
    completed_dump = completed_before.model_dump(mode="json")
    completed_attempt_dump = completed_attempt_before.model_dump(mode="json")
    completed_receipt_dump = completed_receipt_before.model_dump(mode="json")

    controller_b = launch_child(
        case,
        tick_interval=3600.0,
        node_secrets=node_secrets,
        tag="i-b",
    )
    try:
        epoch_b = controller_b.controller_epoch
        assert epoch_b != completed_epoch
        status_b = get_recovery_status(controller_b)
        assert _recovery_worker_state(status_b, worker_a_id)[
            "admission_state"
        ] == "waiting_for_heartbeat"
        assert _recovery_worker_state(status_b, worker_b_id)[
            "admission_state"
        ] == "waiting_for_drain_confirmation"
        completed_task_b, _, completed_receipt_b, _ = task_row(case, completed_id)
        assert completed_task_b.model_dump(mode="json") == completed_dump
        assert completed_receipt_b.model_dump(mode="json") == (
            completed_receipt_dump
        )
        interrupted_task_b, interrupted_attempt_b, _, _ = task_row(
            case, interrupted_id,
        )
        assert interrupted_task_b.status is TaskStatus.FAILED
        assert interrupted_attempt_b.status is AttemptStatus.CANCELLED
        interrupted_task_b_dump = interrupted_task_b.model_dump(mode="json")
        interrupted_attempt_b_dump = interrupted_attempt_b.model_dump(mode="json")
        confirmation = controller_b.client.post(
            CONFIRM_DRAINED.format(worker_id=worker_b_id),
            json={
                "controller_epoch": str(epoch_b),
                "confirmed": True,
            },
            headers=admin_headers(),
        )
        assert confirmation.status_code == 200, confirmation.text
        assert confirmation.json()["admission_state"] == (
            "waiting_for_heartbeat"
        )
        assert controller_b.kill_abruptly() != 0
    finally:
        controller_b.close()

    controller_c = launch_child(
        case,
        tick_interval=3600.0,
        node_secrets=node_secrets,
        tag="i-c",
    )
    try:
        epoch_c = controller_c.controller_epoch
        assert epoch_c not in {completed_epoch, epoch_b}
        completed_task_c, completed_attempt_c, completed_receipt_c, _ = task_row(
            case, completed_id,
        )
        assert completed_task_c.model_dump(mode="json") == completed_dump
        assert completed_attempt_c.model_dump(mode="json") == (
            completed_attempt_dump
        )
        assert completed_receipt_c.model_dump(mode="json") == (
            completed_receipt_dump
        )
        interrupted_task_c, interrupted_attempt_c, interrupted_receipt_c, _ = (
            task_row(case, interrupted_id)
        )
        assert interrupted_task_c.model_dump(mode="json") == (
            interrupted_task_b_dump
        )
        assert interrupted_attempt_c.model_dump(mode="json") == (
            interrupted_attempt_b_dump
        )
        assert interrupted_receipt_c is None
        assert len([
            attempt for attempt in database_snapshot(case)["attempts"]
            if attempt.task_id == interrupted_id
        ]) == 1
        assert database_snapshot(case)["queue"] == ()
        assert len(database_snapshot(case)["receipts"]) == 1

        status_c = get_recovery_status(controller_c)
        assert _recovery_worker_state(status_c, worker_a_id)[
            "admission_state"
        ] == "waiting_for_heartbeat"
        assert _recovery_worker_state(status_c, worker_b_id)[
            "admission_state"
        ] == "waiting_for_drain_confirmation"
        stale_confirmation = controller_c.client.post(
            CONFIRM_DRAINED.format(worker_id=worker_b_id),
            json={
                "controller_epoch": str(epoch_b),
                "confirmed": True,
            },
            headers=admin_headers(),
        )
        assert stale_confirmation.status_code == 409
        current_confirmation = controller_c.client.post(
            CONFIRM_DRAINED.format(worker_id=worker_b_id),
            json={
                "controller_epoch": str(epoch_c),
                "confirmed": True,
            },
            headers=admin_headers(),
        )
        assert current_confirmation.status_code == 200
        assert current_confirmation.json()["admission_state"] == (
            "waiting_for_heartbeat"
        )
        assert controller_c.client.get(
            TASK_PATH.format(task_id=completed_id), headers=admin_headers(),
        ).status_code == 200
        assert get_task_result(controller_c, completed_id)["result"][
            "output"
        ] == {"answer": "repeat-completed-output"}
    finally:
        controller_c.close()


# ======================================
# J. Queue and resource recovery
# ======================================


def test_j_recovered_queue_priority_reservation_and_result_release(
    tmp_path, monkeypatch,
):
    case = make_case(tmp_path)
    secret = generate_node_secret()
    worker_id = "queue-recovery-worker"
    controller_a = launch_child(
        case,
        tick_interval=3600.0,
        node_secrets={worker_id: secret},
        tag="j-a",
    )
    try:
        worker = WorkerHttp(controller_a, worker_id, secret)
        try:
            worker.activate()
            low = submit_task(controller_a, priority=1, marker="queue-low")
            high = submit_task(controller_a, priority=10, marker="queue-high")
        finally:
            worker.close()
        assert controller_a.kill_abruptly() != 0
    finally:
        controller_a.close()

    interrupted_epoch = controller_a.controller_epoch
    after_crash = database_snapshot(case)
    queue_before = after_crash["queue"]
    assert [entry.task_id for entry in queue_before] == [
        high["task_id"], low["task_id"],
    ]
    assert after_crash["attempts"] == ()
    original_sequences = {
        entry.task_id: entry.sequence for entry in queue_before
    }
    original_versions = {
        task.task_id: task.task_version for task in after_crash["tasks"]
    }

    controller_b = launch_child(
        case,
        tick_interval=1.0,
        max_tasks_per_tick=1,
        node_secrets={worker_id: secret},
        diagnostics=True,
        tag="j-b",
    )
    worker_b = WorkerHttp(controller_b, worker_id, secret)
    try:
        assert controller_b.controller_epoch != interrupted_epoch
        # Before any fresh heartbeat the recovered queue is untouched.
        pre_heartbeat = controller_b.wait_diagnostics(
            lambda data: data["queue_size"] == 2,
        )
        assert pre_heartbeat["active_attempts"] == []
        assert pre_heartbeat["reservations"] == []
        assert get_task(controller_b, high["task_id"])["status"] == (
            TaskStatus.QUEUED.value
        )
        assert get_task(controller_b, low["task_id"])["status"] == (
            TaskStatus.QUEUED.value
        )
        assert database_snapshot(case)["attempts"] == ()
        assert [entry.task_id for entry in database_snapshot(case)["queue"]] == [
            high["task_id"], low["task_id"],
        ]

        assert worker_b.heartbeat().status_code == 200
        first_batch = controller_b.wait_diagnostics(
            lambda data: data["active_attempt_count"] == 1,
        )
        active_task_ids = [
            attempt["task_id"] for attempt in first_batch["active_attempts"]
        ]
        assert active_task_ids == [high["task_id"]]
        assert first_batch["queue_size"] == 1
        assert any(
            reservation["task_id"] == high["task_id"]
            for reservation in first_batch["reservations"]
        )
        high_task, high_attempt, _, _ = task_row(case, high["task_id"])
        assert high_task.status in {TaskStatus.SCHEDULED, TaskStatus.RUNNING}
        assert high_attempt is not None
        assert high_attempt.controller_epoch == controller_b.controller_epoch
        assert high_attempt.worker_id == worker_id
        assert get_task(controller_b, low["task_id"])["status"] == (
            TaskStatus.QUEUED.value
        )

        high_assignment = wait_for_offer(worker_b)
        assert high_assignment["task_id"] == high["task_id"]
        assert worker_b.start(high_assignment).status_code == 200
        high_result = worker_b.result(
            high_assignment, success=True,
            output={"answer": "high-current-epoch"},
        )
        assert high_result.status_code == 200, high_result.text
        wait_for_task_status(
            controller_b, high["task_id"], {TaskStatus.COMPLETED},
        )
        released_high = controller_b.wait_diagnostics(
            lambda data: not any(
                reservation["task_id"] == high["task_id"]
                for reservation in data["reservations"]
            )
        )
        assert released_high["queue_size"] in {0, 1}

        wait_for_task_status(
            controller_b, low["task_id"], {TaskStatus.SCHEDULED},
        )
        low_diagnostics = controller_b.wait_diagnostics(
            lambda data: any(
                reservation["task_id"] == low["task_id"]
                for reservation in data["reservations"]
            )
        )
        assert any(
            attempt["task_id"] == low["task_id"]
            for attempt in low_diagnostics["active_attempts"]
        )
        low_assignment = wait_for_offer(worker_b)
        assert low_assignment["task_id"] == low["task_id"]
        assert worker_b.start(low_assignment).status_code == 200
        low_result = worker_b.result(
            low_assignment, success=True,
            output={"answer": "low-current-epoch"},
        )
        assert low_result.status_code == 200, low_result.text
        wait_for_task_status(
            controller_b, low["task_id"], {TaskStatus.COMPLETED},
        )
        final_diagnostics = controller_b.wait_diagnostics(
            lambda data: data["active_attempt_count"] == 0
            and data["reservations"] == []
            and data["queue_size"] == 0,
        )
        assert final_diagnostics["execution_state"] in {
            "available", "waiting_for_workers",
        }
        snapshot = database_snapshot(case)
        assert snapshot["queue"] == ()
        assert len(snapshot["attempts"]) == 2
        assert {
            attempt.task_id for attempt in snapshot["attempts"]
        } == {high["task_id"], low["task_id"]}
        assert {
            attempt.controller_epoch for attempt in snapshot["attempts"]
        } == {controller_b.controller_epoch}
        assert original_sequences == {
            high["task_id"]: 1, low["task_id"]: 0,
        }
        assert original_versions == {
            high["task_id"]: 0, low["task_id"]: 0,
        }
        assert len([
            attempt for attempt in snapshot["attempts"]
            if attempt.task_id == high["task_id"]
        ]) == 1
        assert len([
            attempt for attempt in snapshot["attempts"]
            if attempt.task_id == low["task_id"]
        ]) == 1
    finally:
        worker_b.close()
        controller_b.close()


def test_j2_blocked_recovered_head_is_administrator_cancellable(
    tmp_path, monkeypatch,
):
    case = make_case(tmp_path)
    secret = generate_node_secret()
    worker_id = "blocked-head-worker"
    controller_a = launch_child(
        case,
        tick_interval=3600.0,
        node_secrets={worker_id: secret},
        tag="j2-a",
    )
    try:
        worker = WorkerHttp(controller_a, worker_id, secret)
        try:
            worker.activate()
            blocked = submit_task(
                controller_a,
                priority=10,
                required_capabilities=["classification", "unavailable-capability"],
                marker="blocked-head-payload",
            )
            safe = submit_task(
                controller_a, priority=5, marker="safe-head-payload",
            )
        finally:
            worker.close()
        assert controller_a.kill_abruptly() != 0
    finally:
        controller_a.close()

    assert [entry.task_id for entry in database_snapshot(case)["queue"]] == [
        blocked["task_id"], safe["task_id"],
    ]
    controller_b = launch_child(
        case,
        tick_interval=0.3,
        max_tasks_per_tick=1,
        node_secrets={worker_id: secret},
        diagnostics=True,
        tag="j2-b",
    )
    worker_b = WorkerHttp(controller_b, worker_id, secret)
    try:
        assert worker_b.heartbeat().status_code == 200

        def blocked_head_processed():
            status = get_recovery_status(controller_b)
            return (
                status
                if status["queue_waiting_reason"] == "waiting_for_eligible_worker"
                else None
            )

        _wait_for(
            blocked_head_processed,
            timeout=10.0,
            description="blocked recovered queue head admission",
        )
        before_cancel = controller_b.wait_diagnostics(
            lambda data: data["queue_size"] == 2
            and data["active_attempt_count"] == 0,
        )
        assert before_cancel["reservations"] == []
        blocked_task = get_task(controller_b, blocked["task_id"])
        assert blocked_task["status"] == TaskStatus.QUEUED.value
        assert blocked_task["task_version"] == blocked["task_version"]

        cancel_path = TASK_PATH.format(task_id=blocked["task_id"]) + "/cancel"
        unauthenticated = controller_b.client.post(
            cancel_path, json={"expected_version": blocked_task["task_version"]},
        )
        assert unauthenticated.status_code == 401
        stale_version = controller_b.client.post(
            cancel_path,
            json={"expected_version": blocked_task["task_version"] + 1},
            headers=admin_headers(),
        )
        assert stale_version.status_code == 409
        cancelled = controller_b.client.post(
            cancel_path,
            json={"expected_version": blocked_task["task_version"]},
            headers=admin_headers(),
        )
        assert cancelled.status_code == 200, cancelled.text
        assert cancelled.json()["status"] == TaskStatus.CANCELLED.value
        assert get_task(controller_b, blocked["task_id"])["status"] == (
            TaskStatus.CANCELLED.value
        )
        assert all(
            attempt.task_id != blocked["task_id"]
            for attempt in database_snapshot(case)["attempts"]
        )

        wait_for_task_status(
            controller_b, safe["task_id"], {TaskStatus.SCHEDULED},
        )
        safe_assignment = wait_for_offer(worker_b)
        assert safe_assignment["task_id"] == safe["task_id"]
        assert worker_b.start(safe_assignment).status_code == 200
        assert worker_b.result(
            safe_assignment, success=True,
            output={"answer": "safe-after-cancel"},
        ).status_code == 200
        wait_for_task_status(
            controller_b, safe["task_id"], {TaskStatus.COMPLETED},
        )
        final = controller_b.wait_diagnostics(
            lambda data: data["active_attempt_count"] == 0
            and data["queue_size"] == 0,
        )
        assert final["reservations"] == []
        assert len(database_snapshot(case)["attempts"]) == 1
    finally:
        worker_b.close()
        controller_b.close()


# ======================================
# K. Startup and shutdown failure safety
# ======================================


def test_k_corrupt_encrypted_record_prevents_publication_and_can_be_repaired(
    tmp_path, monkeypatch,
):
    case = make_case(tmp_path)
    cipher = TaskCipher.from_env({TASK_ENCRYPTION_KEY_ENV: case.task_key})
    repository = SQLiteRepository.from_url(
        case.database_url, task_cipher=cipher,
    )
    repository.initialize()
    task_service = TaskService(
        TaskRegistry(repository=repository),
        TaskQueue(),
        repository=repository,
    )
    task = task_service.submit_task(TaskRequest(
        task_id="corrupt-task",
        task_type=TaskType.CLASSIFICATION,
        data_class=INTERNAL,
        required_capabilities=["classification"],
        payload={"text": "corrupt-me"},
    ))
    repository.database.execute("PRAGMA wal_checkpoint(TRUNCATE)")
    repository.close()
    backup_path = case.tmp_path / "good.db"
    shutil.copy2(case.database_path, backup_path)
    connection = sqlite3.connect(str(case.database_path))
    try:
        connection.execute(
            "UPDATE tasks SET request_json = ? WHERE task_id = ?",
            ("not-a-valid-encrypted-envelope", task.task_id),
        )
        connection.commit()
    finally:
        connection.close()

    failed = launch_child(case, wait_ready=False, tag="k-corrupt-fail")
    try:
        assert failed.wait_for_exit(timeout=30.0) != 0
        assert failed.ready is None
    finally:
        failed.close()
    assert failed.error_path.exists()

    shutil.copy2(backup_path, case.database_path)
    for suffix in ("-wal", "-shm"):
        leftover = Path(str(case.database_path) + suffix)
        if leftover.exists():
            leftover.unlink()
    repaired = launch_child(case, tick_interval=3600.0, tag="k-corrupt-repair")
    try:
        assert repaired.ready is not None
        assert get_task(repaired, task.task_id)["status"] == TaskStatus.QUEUED.value
    finally:
        repaired.close()


def test_k_commit_uncertainty_does_not_publish_services_or_mutate_history(
    tmp_path, monkeypatch,
):
    case = make_case(tmp_path)
    before = seed_rich_recovery_database(case)
    connection = sqlite3.connect(str(case.database_path))
    try:
        connection.executescript(
            """
            CREATE TABLE recovery_parent (id INTEGER PRIMARY KEY);
            CREATE TABLE recovery_child (
                parent_id INTEGER REFERENCES recovery_parent(id)
                DEFERRABLE INITIALLY DEFERRED
            );
            CREATE TRIGGER fail_recovery_commit
            AFTER UPDATE ON controller_state
            BEGIN
                INSERT INTO recovery_child VALUES (1);
            END;
            """
        )
        connection.commit()
    finally:
        connection.close()

    failed = launch_child(case, wait_ready=False, tag="k-commit-uncertain")
    try:
        exit_code = failed.wait_for_exit(timeout=30.0)
        assert exit_code != 0
        assert failed.ready is None
    finally:
        failed.close()
    assert repository_persisted_state(case) == before
    assert "ControllerRecoveryCommitUncertain" in failed.output()

    connection = sqlite3.connect(str(case.database_path))
    try:
        connection.execute("DROP TRIGGER fail_recovery_commit")
        connection.commit()
    finally:
        connection.close()
    repaired = launch_child(case, tick_interval=3600.0, tag="k-commit-repair")
    try:
        assert repaired.ready is not None
        assert get_task(
            repaired, "rollback-filtering",
        )["status"] == TaskStatus.FAILED.value
        assert get_task(
            repaired, "rollback-running",
        )["status"] == TaskStatus.FAILED.value
        assert get_task(
            repaired, "rollback-safe",
        )["status"] == TaskStatus.QUEUED.value
        assert len(database_snapshot(case)["receipts"]) == 0
    finally:
        repaired.close()
