"""TrustRoute AI FastAPI application and Controller execution lifespan."""

import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from functools import partial
from threading import Lock

import anyio
from fastapi import FastAPI
from pydantic import TypeAdapter, ValidationError

from backend.api.routes_nodes import router as nodes_router
from backend.api.routes_recovery import router as recovery_router
from backend.api.routes_runtime import router as runtime_router
from backend.api.routes_tasks import router as tasks_router
from backend.api.routes_trust import router as trust_router
from backend.api.routes_worker import router as worker_router
from backend.audit.audit_logger import (
    AuditLogger,
    AuditWriteError,
    JSONLAuditLogger,
    SQLiteAuditLogger,
)
from backend.audit.audit_models import AuditActorID
from backend.audit.audit_service import write_controller_recovery_complete
from backend.core.config import (
    load_admin_credentials,
    load_database_url,
    load_node_secrets,
)
from backend.database.ownership import ControllerOwnershipGuard
from backend.database.repository import (
    ControllerRecoverySnapshot,
    SQLiteRepository,
)
from backend.nodes.registry import NodeRegistry
from backend.scheduler.engine import SchedulerEngine
from backend.scheduler.router import SchedulerRouter
from backend.scheduler.scorer import SchedulerScorer
from backend.security.identity import IdentityAuthenticator
from backend.security.task_encryption import TaskCipher
from backend.services.attempt_registry import AttemptRegistry
from backend.services.execution import ExecutionDispatcher
from backend.services.execution_runner import ExecutionRunner
from backend.services.recovery_admission import (
    RecoveryAdmission,
    derive_interrupted_worker_ids,
    has_recovery_history,
)
from backend.services.resource_reservations import ResourceReservationRegistry
from backend.tasks.registry import TaskRegistry
from backend.tasks.service import TaskService
from backend.tasks.task_queue import QueuedTask, TaskQueue


_audit_actor_id = TypeAdapter(AuditActorID)

_LIFESPAN_IDLE = "idle"
_LIFESPAN_STARTING = "starting"
_LIFESPAN_ACTIVE = "active"
_LIFESPAN_STOPPING = "stopping"

_ALREADY_ACTIVE_ERROR = "Controller execution lifespan is already active"
_SHUTTING_DOWN_ERROR = "Controller execution lifespan is shutting down"
_SHUTDOWN_PAUSE_REASON = "controller_shutdown"
_SHUTDOWN_PAUSE_MESSAGE = "Execution services are shutting down"
_UNAVAILABLE_ADMISSION = {
    "paused": True,
    "reason_code": "execution_services_unavailable",
    "message": "Execution services are unavailable",
}


@dataclass
class _ControllerRuntime:
    repository: SQLiteRepository | None
    ownership: ControllerOwnershipGuard | None
    snapshot: ControllerRecoverySnapshot | None
    node_registry: NodeRegistry
    task_service: TaskService
    attempt_registry: AttemptRegistry
    resource_reservations: ResourceReservationRegistry
    dispatcher: ExecutionDispatcher
    runner: ExecutionRunner
    recovery_admission: RecoveryAdmission | None
    execution_enabled: bool
    execution_started: bool = False


def _suspected_interrupted_worker_ids(
    snapshot: ControllerRecoverySnapshot | None,
) -> tuple[str, ...]:
    """Return conservative durable interruption evidence for diagnostics."""
    return derive_interrupted_worker_ids(snapshot)


def _recovery_admission_summary(
    runtime: _ControllerRuntime,
) -> dict[str, object]:
    admission = runtime.recovery_admission
    if admission is None:
        return {
            "active": False,
            "controller_epoch": None,
            "total_workers": 0,
            "awaiting_heartbeat": 0,
            "awaiting_drain_confirmation": 0,
            "eligible": 0,
            "isolated": 0,
        }
    worker_ids = (
        node.identity.node_id
        for node in runtime.node_registry.list_nodes(
            refresh_runtime=False,
        )
    )
    return admission.status_summary(worker_ids)


def _recovery_status(runtime: _ControllerRuntime) -> dict[str, object]:
    snapshot = runtime.snapshot
    admission = runtime.dispatcher.execution_admission_status()
    health = runtime.dispatcher.execution_health_status()
    queue_wait = runtime.dispatcher.queue_wait_status()
    status: dict[str, object] = {
        "recovered": snapshot is not None,
        "execution_paused": admission["paused"],
        "pause_reason": admission["reason_code"],
        "pause_message": admission["message"],
        "execution_state": health["state"],
        "execution_health": health,
        "recovery_admission": _recovery_admission_summary(runtime),
        "queue_waiting_reason": queue_wait["reason_code"],
        "queue_head_task_id": queue_wait["task_id"],
        "historical_task_count": len(snapshot.tasks) if snapshot else 0,
        "historical_attempt_count": len(snapshot.attempts) if snapshot else 0,
        "historical_receipt_count": len(snapshot.receipts) if snapshot else 0,
        "recovered_queued_task_count": (
            len(snapshot.queue_entries) if snapshot else 0
        ),
        "current_recovery_interrupted_worker_ids": (
            list(snapshot.interrupted_worker_ids) if snapshot else []
        ),
        "suspected_interrupted_worker_ids": list(
            _suspected_interrupted_worker_ids(snapshot)
        ),
    }
    if snapshot is not None:
        status.update({
            "controller_epoch": str(snapshot.controller_epoch),
            "recovered_at": snapshot.recovered_at.isoformat(),
        })
    return status


def _refresh_recovery_status(app: FastAPI) -> dict[str, object]:
    """Recompute published recovery diagnostics after admission changes."""
    current = dict(getattr(app.state, "recovery_status", {}))
    dispatcher = getattr(app.state, "execution_dispatcher", None)
    admission = getattr(app.state, "recovery_admission", None)
    registry = getattr(app.state, "node_registry", None)
    if dispatcher is not None:
        health = dispatcher.execution_health_status()
        queue_wait = dispatcher.queue_wait_status()
        current.update({
            "execution_state": health["state"],
            "execution_health": health,
            "execution_paused": health["execution_admission_paused"],
            "pause_reason": health["execution_admission_reason"],
            "queue_waiting_reason": queue_wait["reason_code"],
            "queue_head_task_id": queue_wait["task_id"],
        })
    if admission is not None and registry is not None:
        worker_ids = (
            node.identity.node_id
            for node in registry.list_nodes(refresh_runtime=False)
        )
        current["recovery_admission"] = admission.status_summary(worker_ids)
    app.state.recovery_status = current
    return current


def _publish_runtime(app: FastAPI, runtime: _ControllerRuntime) -> None:
    """Publish the complete recovered stack in one synchronous step."""
    app.state.task_service = runtime.task_service
    app.state.attempt_registry = runtime.attempt_registry
    app.state.execution_dispatcher = runtime.dispatcher
    app.state.execution_runner = runtime.runner
    app.state.resource_reservations = runtime.resource_reservations
    app.state.recovery_snapshot = runtime.snapshot
    app.state.recovery_admission = runtime.recovery_admission
    app.state.execution_admission = runtime.dispatcher.execution_admission_status()
    app.state.execution_paused = bool(
        app.state.execution_admission["paused"]
    )
    app.state.execution_pause_reason = app.state.execution_admission["reason_code"]
    app.state.execution_started = False
    app.state.execution_enabled = runtime.execution_enabled
    app.state.recovery_status = _recovery_status(runtime)
    app.state.refresh_recovery_status = (
        lambda: _refresh_recovery_status(app)
    )
    runtime.dispatcher.set_status_observer(
        lambda: _refresh_recovery_status(app)
    )
    _activate_audit_lifecycle(app)
    # Authentication becomes available only after all execution dependencies
    # are published in this same synchronous publication step.
    _enable_identity_lifecycle(app)


def _remove_execution_state(app: FastAPI) -> None:
    for name in (
        "task_service",
        "attempt_registry",
        "execution_dispatcher",
        "execution_runner",
        "resource_reservations",
        "recovery_snapshot",
        "recovery_admission",
        "refresh_recovery_status",
        "execution_admission",
        "execution_paused",
        "execution_pause_reason",
        "execution_started",
        "execution_enabled",
        "recovery_status",
    ):
        if hasattr(app.state, name):
            delattr(app.state, name)


def _safe_close_repository(repository: SQLiteRepository | None) -> None:
    if repository is None:
        return
    try:
        repository.close()
    except Exception:
        logging.getLogger(__name__).error(
            "Controller database cleanup failed during lifecycle teardown"
        )


def _safe_release_ownership(ownership: ControllerOwnershipGuard | None) -> None:
    if ownership is None:
        return
    try:
        ownership.release()
    except Exception:
        logging.getLogger(__name__).error(
            "Controller ownership cleanup failed during lifecycle teardown"
        )


def _prepare_identity_lifecycle(app: FastAPI) -> None:
    """Install a fresh, inactive authentication store for this startup.

    The store exists before recovery begins but cannot issue or verify
    challenges until the recovered service stack has been validated and is
    ready to publish.
    """
    node_secrets = getattr(app.state, "_identity_node_secrets", None)
    current = getattr(app.state, "identity_authenticator", None)
    if current is not None and hasattr(current, "invalidate"):
        current.invalidate()
    if node_secrets is not None:
        authenticator = IdentityAuthenticator(
            node_secrets=dict(node_secrets),
            challenge_ttl=30,
        )
        authenticator.invalidate()
        app.state.identity_authenticator = authenticator
        return
    if current is None or not hasattr(current, "activate"):
        raise RuntimeError("Identity authentication service is unavailable")


def _enable_identity_lifecycle(app: FastAPI) -> None:
    authenticator = getattr(app.state, "identity_authenticator", None)
    if authenticator is None or not hasattr(authenticator, "activate"):
        raise RuntimeError("Identity authentication service is unavailable")
    authenticator.activate()


def _invalidate_identity_lifecycle(app: FastAPI) -> None:
    authenticator = getattr(app.state, "identity_authenticator", None)
    if authenticator is not None and hasattr(authenticator, "invalidate"):
        authenticator.invalidate()


def _activate_audit_lifecycle(app: FastAPI) -> None:
    logger = getattr(app.state, "audit_logger", None)
    activate = getattr(logger, "activate", None)
    if callable(activate):
        activate()


def _invalidate_audit_lifecycle(app: FastAPI) -> None:
    logger = getattr(app.state, "audit_logger", None)
    invalidate = getattr(logger, "invalidate", None)
    if callable(invalidate):
        invalidate()


def _record_recovery_complete(
    app: FastAPI,
    runtime: _ControllerRuntime,
) -> None:
    """Best-effort system audit summary after durable recovery publication."""
    if runtime.repository is None or runtime.snapshot is None:
        return
    write_controller_recovery_complete(
        getattr(app.state, "audit_logger", None)
    )


def _startup_sync(
    app: FastAPI,
    *,
    tick_interval: float,
    max_tasks_per_tick: int,
) -> _ControllerRuntime:
    """Perform durable startup synchronously before any await.

    No partially initialized service references are published. Recovery
    mutations occur only after Controller ownership is established and the
    repository has been initialized inside the authorized lifespan.
    """
    lock = app.state._execution_lifespan_lock
    with lock:
        state = app.state._execution_lifespan_state
        if state == _LIFESPAN_STOPPING:
            raise RuntimeError(_SHUTTING_DOWN_ERROR)
        if state != _LIFESPAN_IDLE:
            raise RuntimeError(_ALREADY_ACTIVE_ERROR)
        app.state._execution_lifespan_state = _LIFESPAN_STARTING

    repository = getattr(app.state, "repository", None)
    ownership: ControllerOwnershipGuard | None = None
    try:
        _prepare_identity_lifecycle(app)
        if repository is not None:
            ownership = ControllerOwnershipGuard(
                repository.database
            ).acquire()
            repository.initialize()

        snapshot: ControllerRecoverySnapshot | None = None
        if repository is not None:
            snapshot = repository.recover_controller_state()

        # Node hydration occurs after the recovery transaction commits. Its
        # OFFLINE Runtime writes are deliberate post-commit diagnostics.
        app.state.node_registry.hydrate()

        task_registry = TaskRegistry(repository=repository)
        task_queue = TaskQueue()
        task_service = TaskService(
            task_registry,
            task_queue,
            repository=repository,
        )
        if snapshot is not None:
            task_registry.hydrate(snapshot.tasks)
            task_queue.restore([
                QueuedTask(
                    task_id=entry.task_id,
                    priority=entry.priority,
                    sequence=entry.sequence,
                )
                for entry in snapshot.queue_entries
            ])

        attempt_registry = AttemptRegistry(
            controller_epoch=(
                snapshot.controller_epoch if snapshot is not None else None
            ),
            repository=repository,
        )
        if snapshot is not None:
            attempt_registry.hydrate_historical(
                snapshot.attempts,
                snapshot.receipts,
            )

        reservations = ResourceReservationRegistry()
        recovery_admission: RecoveryAdmission | None = None
        if has_recovery_history(snapshot):
            recovered_worker_ids = (
                node.identity.node_id
                for node in app.state.node_registry.list_nodes(
                    refresh_runtime=False,
                )
            )
            recovery_admission = RecoveryAdmission(
                controller_epoch=snapshot.controller_epoch,
                isolated_worker_ids=derive_interrupted_worker_ids(snapshot),
                recovered_worker_ids=recovered_worker_ids,
            )
        dispatcher = ExecutionDispatcher(
            task_service=task_service,
            node_registry=app.state.node_registry,
            scheduler_engine=SchedulerEngine(),
            scheduler_scorer=SchedulerScorer(),
            scheduler_router=SchedulerRouter(),
            attempt_registry=attempt_registry,
            clock=lambda: datetime.now(timezone.utc),
            repository=repository,
            resource_reservations=reservations,
            recovery_admission=recovery_admission,
        )
        execution_enabled = True

        runner = ExecutionRunner(
            dispatcher,
            tick_interval=tick_interval,
            max_tasks_per_tick=max_tasks_per_tick,
        )
        runtime = _ControllerRuntime(
            repository=repository,
            ownership=ownership,
            snapshot=snapshot,
            node_registry=app.state.node_registry,
            task_service=task_service,
            attempt_registry=attempt_registry,
            resource_reservations=reservations,
            dispatcher=dispatcher,
            runner=runner,
            recovery_admission=recovery_admission,
            execution_enabled=execution_enabled,
        )
        _validate_runtime(runtime, snapshot)
        _publish_runtime(app, runtime)

        with lock:
            app.state._execution_lifespan_state = _LIFESPAN_ACTIVE
        return runtime
    except BaseException:
        _remove_execution_state(app)
        _invalidate_identity_lifecycle(app)
        _invalidate_audit_lifecycle(app)
        _safe_close_repository(repository)
        _safe_release_ownership(ownership)
        with lock:
            app.state._execution_lifespan_state = _LIFESPAN_IDLE
        raise


def _validate_runtime(
    runtime: _ControllerRuntime,
    snapshot: ControllerRecoverySnapshot | None,
) -> None:
    if runtime.attempt_registry.active_attempt_count() != 0:
        raise RuntimeError("Recovered current Attempt index must start empty")
    if len(runtime.resource_reservations) != 0:
        raise RuntimeError("Recovered reservation index must start empty")
    if runtime.dispatcher._attempts is not runtime.attempt_registry:
        raise RuntimeError("Dispatcher and AttemptRegistry are inconsistent")
    if runtime.dispatcher._tasks is not runtime.task_service:
        raise RuntimeError("Dispatcher and TaskService are inconsistent")
    if runtime.dispatcher._nodes is not runtime.node_registry:
        raise RuntimeError("Dispatcher and NodeRegistry are inconsistent")
    if runtime.recovery_admission is not None:
        if not runtime.recovery_admission.active:
            raise RuntimeError("Recovery admission must start active")
        if runtime.recovery_admission.controller_epoch != (
            runtime.attempt_registry.controller_epoch
        ):
            raise RuntimeError("Recovery admission epoch differs from runtime epoch")
        if runtime.dispatcher.recovery_admission is not (
            runtime.recovery_admission
        ):
            raise RuntimeError("Dispatcher and recovery admission differ")
        if runtime.dispatcher.execution_admission_paused:
            raise RuntimeError(
                "Recovered execution must not use the global admission pause"
            )
    elif runtime.dispatcher.recovery_admission is not None:
        raise RuntimeError("Unexpected recovery admission without history")
    if not runtime.execution_enabled:
        raise RuntimeError("Recovered execution must be enabled")
    if snapshot is not None:
        if runtime.dispatcher._attempts.controller_epoch != snapshot.controller_epoch:
            raise RuntimeError("Runtime Controller epoch differs from persisted epoch")
        if runtime.attempt_registry.historical_attempt_count() != len(snapshot.attempts):
            raise RuntimeError("Historical Attempt index is incomplete")
        if runtime.attempt_registry.historical_receipt_count() != len(snapshot.receipts):
            raise RuntimeError("Historical Receipt index is incomplete")
        if len(runtime.task_service.list_tasks()) != len(snapshot.tasks):
            raise RuntimeError("Hydrated Task registry is incomplete")
        if runtime.task_service.queue.qsize() != len(snapshot.queue_entries):
            raise RuntimeError("Hydrated Task queue is incomplete")
    if runtime.repository is not None and not runtime.repository.database.connected:
        raise RuntimeError("Recovered repository connection is not open")


def _shutdown_sync(app: FastAPI, runtime: _ControllerRuntime) -> None:
    lock = app.state._execution_lifespan_lock
    with lock:
        if app.state._execution_lifespan_state == _LIFESPAN_IDLE:
            return
        app.state._execution_lifespan_state = _LIFESPAN_STOPPING
    try:
        _invalidate_identity_lifecycle(app)
        _invalidate_audit_lifecycle(app)
        if runtime.recovery_admission is not None:
            runtime.recovery_admission.invalidate()
        runtime.dispatcher.set_status_observer(None)
        _remove_execution_state(app)
    finally:
        try:
            _safe_close_repository(runtime.repository)
        finally:
            _safe_release_ownership(runtime.ownership)
            with lock:
                app.state._execution_lifespan_state = _LIFESPAN_IDLE


@asynccontextmanager
async def _execution_lifespan(
    app: FastAPI,
    *,
    tick_interval: float,
    max_tasks_per_tick: int,
) -> AsyncIterator[None]:
    runtime: _ControllerRuntime | None = None
    try:
        runtime = _startup_sync(
            app,
            tick_interval=tick_interval,
            max_tasks_per_tick=max_tasks_per_tick,
        )
        async with anyio.create_task_group() as group:
            if runtime.execution_enabled:
                group.start_soon(runtime.runner.run)
                runtime.execution_started = True
                app.state.execution_started = True
                # Surface an immediate runner-startup failure before claiming
                # that the application finished starting. Later failures are
                # handled by the task group and teardown.
                await anyio.sleep(0)
            _record_recovery_complete(app, runtime)
            try:
                yield
            finally:
                runtime.dispatcher.pause_execution_admission(
                    reason_code=_SHUTDOWN_PAUSE_REASON,
                    message=_SHUTDOWN_PAUSE_MESSAGE,
                )
                app.state.execution_admission = (
                    runtime.dispatcher.execution_admission_status()
                )
                # Stop new authentication-dependent operations immediately;
                # already authenticated execution work may still drain.
                _invalidate_identity_lifecycle(app)
                runtime.runner.request_stop()
    finally:
        if runtime is not None:
            runtime.runner.request_stop()
            _shutdown_sync(app, runtime)


def create_app(
    node_secrets: dict[str, str] | None = None,
    *,
    audit_logger: AuditLogger | None = None,
    execution_tick_interval: float = 1.0,
    execution_max_tasks_per_tick: int = 16,
    database_url: str | None = None,
    repository: SQLiteRepository | None = None,
):
    app = FastAPI(
        title="TrustRoute AI",
        description=(
            "Security-Aware Distributed "
            "AI Compute Orchestration Platform"
        ),
        version="0.3.0",
        lifespan=partial(
            _execution_lifespan,
            tick_interval=execution_tick_interval,
            max_tasks_per_tick=execution_max_tasks_per_tick,
        ),
    )
    app.state._execution_lifespan_lock = Lock()
    app.state._execution_lifespan_state = _LIFESPAN_IDLE

    if repository is not None and not isinstance(repository, SQLiteRepository):
        raise TypeError("repository must be a SQLiteRepository")

    active_repository = repository
    if active_repository is None:
        configured_url = (
            database_url
            if database_url is not None
            else load_database_url()
        )
        if configured_url is not None:
            active_repository = SQLiteRepository.from_url(configured_url)

    if active_repository is not None:
        was_connected = active_repository.database.connected
        try:
            # Configuration validation only. Schema creation, recovery and
            # Runtime hydration belong to the authorized lifespan.
            if not active_repository.database.is_memory:
                active_repository.database.connect()
            if active_repository.task_cipher is None:
                active_repository.configure_task_cipher(TaskCipher.from_env())
        except Exception:
            if not was_connected:
                active_repository.close()
            raise
        finally:
            if not was_connected and active_repository.database.connected:
                active_repository.close()

    app.state.repository = active_repository
    app.state.database = (
        active_repository.database
        if active_repository is not None
        else None
    )

    # The registry object is application-scoped, but persisted Nodes are
    # hydrated only inside the lifespan after recovery commits.
    node_registry = NodeRegistry(
        heartbeat_timeout=15,
        repository=active_repository,
    )
    app.state.node_registry = node_registry

    effective_node_secrets = (
        load_node_secrets() if node_secrets is None else dict(node_secrets)
    )
    app.state._identity_node_secrets = dict(effective_node_secrets)
    app.state.identity_authenticator = IdentityAuthenticator(
        node_secrets=effective_node_secrets,
        challenge_ttl=30,
    )
    admin_credentials = load_admin_credentials(effective_node_secrets)
    app.state.admin_credentials = admin_credentials
    if admin_credentials is not None:
        try:
            _audit_actor_id.validate_python(admin_credentials.admin_id)
        except ValidationError:
            app.state.admin_credentials = None
            logging.getLogger(__name__).error(
                "Configured administrator ID is invalid for auditing"
            )

    if audit_logger is None:
        protected_values = list(effective_node_secrets.values())
        if admin_credentials is not None:
            protected_values.append(admin_credentials.token)
        try:
            if active_repository is not None:
                audit_logger = SQLiteAuditLogger(
                    active_repository,
                    sensitive_values=protected_values,
                )
            else:
                audit_logger = JSONLAuditLogger(
                    sensitive_values=protected_values,
                )
        except AuditWriteError:
            logging.getLogger(__name__).error(
                "Security audit writer configuration failed"
            )
    app.state.audit_logger = audit_logger
    # Repository-backed audit may only become writable when the lifespan
    # publishes the complete service stack. JSONL has no activation hook.
    _invalidate_audit_lifecycle(app)

    @app.get("/")
    def root():
        return {
            "project": "TrustRoute AI",
            "version": "0.3.0",
            "status": "running",
        }

    @app.get("/health")
    def health():
        dispatcher = getattr(app.state, "execution_dispatcher", None)
        registry = getattr(app.state, "node_registry", None)
        recovery = getattr(app.state, "recovery_admission", None)
        snapshot = getattr(app.state, "recovery_snapshot", None)
        recovered_queued_task_count = (
            len(snapshot.queue_entries) if snapshot is not None else 0
        )
        if dispatcher is None:
            return {
                "status": "ok",
                "service": "controller",
                "execution_paused": True,
                "execution_admission": _UNAVAILABLE_ADMISSION,
                "execution_state": "unavailable",
                "recovered_queued_task_count": recovered_queued_task_count,
                "recovery_admission": {
                    "active": False,
                    "controller_epoch": None,
                    "total_workers": 0,
                    "awaiting_heartbeat": 0,
                    "awaiting_drain_confirmation": 0,
                    "eligible": 0,
                    "isolated": 0,
                },
                "queue_waiting_reason": None,
            }
        admission = dispatcher.execution_admission_status()
        health_status = dispatcher.execution_health_status()
        if recovery is None:
            recovery_summary = {
                "active": False,
                "controller_epoch": None,
                "total_workers": 0,
                "awaiting_heartbeat": 0,
                "awaiting_drain_confirmation": 0,
                "eligible": 0,
                "isolated": 0,
            }
        else:
            worker_ids = (
                node.identity.node_id
                for node in registry.list_nodes(refresh_runtime=False)
            )
            recovery_summary = recovery.status_summary(worker_ids)
        return {
            "status": "ok",
            "service": "controller",
            "execution_paused": bool(admission["paused"]),
            "execution_admission": admission,
            "execution_state": health_status["state"],
            "recovered_queued_task_count": recovered_queued_task_count,
            "recovery_admission": recovery_summary,
            "queue_waiting_reason": health_status["queue_waiting_reason"],
        }

    app.include_router(nodes_router)
    app.include_router(runtime_router)
    app.include_router(trust_router)
    app.include_router(worker_router)
    app.include_router(tasks_router)
    app.include_router(recovery_router)
    return app


app = create_app()
