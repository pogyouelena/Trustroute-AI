
from fastapi import FastAPI

from backend.api.routes_nodes import (
    router as nodes_router
)

from backend.api.routes_runtime import (
    router as runtime_router
)

from backend.nodes.registry import NodeRegistry

from backend.core.config import load_admin_credentials, load_node_secrets

from backend.security.identity import (
    IdentityAuthenticator
)


def create_app(
    node_secrets: dict[str, str] | None = None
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

    # Node credentials
    if node_secrets is None:
        node_secrets = load_node_secrets()

    # Identity authentication
    app.state.identity_authenticator = (
        IdentityAuthenticator(
            node_secrets=node_secrets,
            challenge_ttl=30
        )
    )
    app.state.admin_credentials = load_admin_credentials(node_secrets)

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

    return app


app = create_app()
