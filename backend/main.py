
import logging

from fastapi import FastAPI
from pydantic import TypeAdapter, ValidationError

from backend.api.routes_nodes import (
    router as nodes_router
)

from backend.api.routes_runtime import (
    router as runtime_router
)
from backend.api.routes_trust import router as trust_router

from backend.audit.audit_logger import AuditLogger, AuditWriteError, JSONLAuditLogger
from backend.audit.audit_models import AuditActorID
from backend.nodes.registry import NodeRegistry

from backend.core.config import load_admin_credentials, load_node_secrets

from backend.security.identity import (
    IdentityAuthenticator
)


_audit_actor_id = TypeAdapter(AuditActorID)


def create_app(
    node_secrets: dict[str, str] | None = None,
    *,
    audit_logger: AuditLogger | None = None,
):

    app = FastAPI(
        title="TrustRoute AI",
        description=(
            "Security-Aware Distributed "
            "AI Compute Orchestration Platform"
        ),
        version="0.3.0"
    )

    # Node registry
    app.state.node_registry = NodeRegistry(
        heartbeat_timeout=15
    )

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

    return app


app = create_app()
