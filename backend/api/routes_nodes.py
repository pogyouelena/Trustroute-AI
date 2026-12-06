
from datetime import datetime, timezone

from fastapi import APIRouter, HTTPException, Request
from fastapi import status

from pydantic import BaseModel, ConfigDict, Field

from backend.models.identity import NodeIdentity
from backend.models.node import ComputeNode

from backend.security.identity import registration_digest


router = APIRouter(
    prefix="/api/v1/nodes",
    tags=["Nodes"]
)


class ChallengeRequest(BaseModel):

    model_config = ConfigDict(extra="forbid")

    node_id: str = Field(
        min_length=3,
        max_length=64
    )


class SecureRegistrationRequest(BaseModel):

    model_config = ConfigDict(extra="forbid")

    identity: NodeIdentity

    nonce: str = Field(
        pattern=r"^[0-9a-f]{64}$"
    )

    signature: str = Field(
        pattern=r"^[0-9a-f]{64}$"
    )


@router.post("/challenge")
def request_challenge(
    payload: ChallengeRequest,
    request: Request
):

    authenticator = (
        request.app.state.identity_authenticator
    )

    try:

        challenge = authenticator.issue_challenge(
            payload.node_id,
            purpose="register"
        )

    except ValueError:

        raise HTTPException(
            status_code=401,
            detail="Authentication failed"
        ) from None

    return {
        "node_id": challenge.node_id,
        "nonce": challenge.nonce,
        "purpose": challenge.purpose
    }


@router.post(
    "",
    response_model=ComputeNode,
    status_code=status.HTTP_201_CREATED
)
def register_node(
    payload: SecureRegistrationRequest,
    request: Request
):

    authenticator = (
        request.app.state.identity_authenticator
    )

    registry = request.app.state.node_registry

    identity = payload.identity

    digest = registration_digest(identity)

    verified = authenticator.verify(
        node_id=identity.node_id,
        nonce=payload.nonce,
        signature=payload.signature,
        purpose="register",
        payload_digest=digest
    )

    if not verified:

        raise HTTPException(
            status_code=401,
            detail="Authentication failed"
        )

    # Controller owns the creation timestamp
    identity = identity.model_copy(
        update={
            "created_at": datetime.now(timezone.utc)
        },
        deep=True
    )

    try:

        node = registry.register(identity)

    except ValueError as exc:

        raise HTTPException(
            status_code=409,
            detail=str(exc)
        ) from None

    return node


@router.get(
    "",
    response_model=list[ComputeNode]
)
def list_nodes(request: Request):

    registry = request.app.state.node_registry

    return registry.list_nodes()


@router.get(
    "/{node_id}",
    response_model=ComputeNode
)
def get_node(
    node_id: str,
    request: Request
):

    registry = request.app.state.node_registry

    node = registry.get(node_id)

    if node is None:

        raise HTTPException(
            status_code=404,
            detail="Node not found"
        )

    return node
