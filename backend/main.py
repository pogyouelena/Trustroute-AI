
import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from functools import partial
from threading import Lock

import anyio
from fastapi import FastAPI
from pydantic import TypeAdapter, ValidationError

from backend.api.routes_nodes import (
    router as nodes_router
)

from backend.api.routes_runtime import (
    router as runtime_router
)
from backend.api.routes_tasks import router as tasks_router
from backend.api.routes_trust import router as trust_router
from backend.api.routes_worker import router as worker_router

from backend.audit.audit_logger import AuditLogger, AuditWriteError, JSONLAuditLogger
from backend.audit.audit_models import AuditActorID
from backend.database.repository import SQLiteRepository
from backend.nodes.registry import NodeRegistry
from backend.scheduler.engine import SchedulerEngine
from backend.scheduler.router import SchedulerRouter
from backend.scheduler.scorer import SchedulerScorer
from backend.security.task_encryption import TaskCipher
from backend.services.attempt_registry import AttemptRegistry
from backend.services.execution import ExecutionDispatcher
from backend.services.execution_runner import ExecutionRunner
from backend.tasks.registry import TaskRegistry
from backend.tasks.service import TaskService
from backend.tasks.task_queue import TaskQueue

from backend.core.config import (
    load_admin_credentials,
    load_database_url,
    load_node_secrets,
)

from backend.security.identity import (
    IdentityAuthenticator
)


_audit_actor_id = TypeAdapter(AuditActorID)


@asynccontextmanager
async def _execution_lifespan(
    app: FastAPI, *, tick_interval: float, max_tasks_per_tick: int,
) -> AsyncIterator[None]:
    with app.state._execution_lifespan_lock:
        if hasattr(app.state, "execution_runner"):
            raise RuntimeError("Controller execution lifespan is already active")

        repository = getattr(app.state, "repository", None)
        if repository is not None:
            try:
                repository.initialize()
                app.state.node_registry.hydrate()
            except Exception:
                repository.close()
                raise

        task_service = TaskService(
            TaskRegistry(repository=repository),
            TaskQueue(),
            repository=repository,
        )
        if repository is not None:
            try:
                task_service.recover_from_repository()
            except Exception:
                repository.close()
                raise

        attempt_registry = AttemptRegistry(repository=repository)
        attempt_registry = AttemptRegistry(repository=repository)
        dispatcher = ExecutionDispatcher(
            task_service=task_service,
            node_registry=app.state.node_registry,
            scheduler_engine=SchedulerEngine(),
            scheduler_scorer=SchedulerScorer(),
            scheduler_router=SchedulerRouter(),
            attempt_registry=attempt_registry,
            clock=lambda: datetime.now(timezone.utc),
            repository=repository,
        )
        runner = ExecutionRunner(
            dispatcher, tick_interval=tick_interval, max_tasks_per_tick=max_tasks_per_tick,
        )
        app.state.task_service = task_service
        app.state.attempt_registry = attempt_registry
        app.state.execution_dispatcher = dispatcher
        app.state.execution_runner = runner

    try:
        async with anyio.create_task_group() as group:
            group.start_soon(runner.run)
            try:
                yield
            finally:
                runner.request_stop()
    finally:
        with app.state._execution_lifespan_lock:
            del app.state.execution_runner
            del app.state.execution_dispatcher
            del app.state.task_service

        repository = getattr(app.state, "repository", None)
        if repository is not None:
            repository.close()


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

    # Optional durable node/trust/runtime persistence.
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
        try:
            active_repository.initialize()
            if active_repository.task_cipher is None:
                active_repository.configure_task_cipher(TaskCipher.from_env())
        except Exception:
            active_repository.close()
            raise

    app.state.repository = active_repository
    app.state.database = (
        active_repository.database
        if active_repository is not None
        else None
    )

    # Node registry (hydrated from SQLite when persistence is enabled).
    node_registry = NodeRegistry(
        heartbeat_timeout=15,
        repository=active_repository,
    )
    if active_repository is not None:
        try:
            node_registry.hydrate()
        except Exception:
            active_repository.close()
            raise
    app.state.node_registry = node_registry

    effective_node_secrets = load_node_secrets() if node_secrets is None else dict(node_secrets)

    # Identity authentication
    app.state.identity_authenticator = (
        IdentityAuthenticator(
            node_secrets=effective_node_secrets,
            challenge_ttl=30
        )
    )
    admin_credentials = load_admin_credentials(effective_node_secrets)
    app.state.admin_credentials = admin_credentials
    if admin_credentials is not None:
        try:
            _audit_actor_id.validate_python(admin_credentials.admin_id)
        except ValidationError:
            app.state.admin_credentials = None
            logging.getLogger(__name__).error("Configured administrator ID is invalid for auditing")

    if audit_logger is None:
        protected_values = list(effective_node_secrets.values())
        if admin_credentials is not None:
            protected_values.append(admin_credentials.token)
        try:
            audit_logger = JSONLAuditLogger(sensitive_values=protected_values)
        except AuditWriteError:
            logging.getLogger(__name__).error("Trust audit writer configuration failed")
    app.state.audit_logger = audit_logger

    @app.get("/")
    def root():

        return {
            "project": "TrustRoute AI",
            "version": "0.3.0",
            "status": "running"
        }

    @app.get("/health")
    def health():

        return {
            "status": "ok",
            "service": "controller"
        }

    # API routers
    app.include_router(nodes_router)

    app.include_router(runtime_router)
    app.include_router(trust_router)
    app.include_router(worker_router)
    app.include_router(tasks_router)

    return app


app = create_app()
