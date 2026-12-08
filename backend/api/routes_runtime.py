
from fastapi import (
    APIRouter,
    HTTPException,
    Request
)

from pydantic import BaseModel, ConfigDict, Field

from backend.models.node import ComputeNode

from backend.monitoring.heartbeat import (
    HeartbeatRequest,
    verify_heartbeat
)
from backend.services.recovery_admission import RecoveryAdmissionInactive


router = APIRouter(
    prefix="/api/v1/runtime",
    tags=["Runtime"]
)


class RuntimeChallengeRequest(BaseModel):

    model_config = ConfigDict(extra="forbid")

    node_id: str = Field(
        min_length=3,
        max_length=64,
        pattern=r"^[A-Za-z0-9][A-Za-z0-9._-]*$"
    )


@router.post("/challenge")
def request_heartbeat_challenge(
    payload: RuntimeChallengeRequest,
    request: Request
):

    registry = request.app.state.node_registry

    authenticator = (
        request.app.state.identity_authenticator
    )

    if registry.get(payload.node_id) is None:

        raise HTTPException(
            status_code=401,
            detail="Authentication failed"
        )

    try:

        challenge = authenticator.issue_challenge(
            node_id=payload.node_id,
            purpose="heartbeat"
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
    "/heartbeat",
    response_model=ComputeNode
)
def receive_heartbeat(
    payload: HeartbeatRequest,
    request: Request
):

    authenticator = (
        request.app.state.identity_authenticator
    )

    registry = request.app.state.node_registry

    # Verify HMAC and one-time challenge
    if not verify_heartbeat(
        payload,
        authenticator
    ):

        raise HTTPException(
            status_code=401,
            detail="Heartbeat authentication failed"
        )

    # Reserve the Controller-observed heartbeat boundary immediately after
    # authentication. Runtime publication and admission completion happen
    # afterward, so a heartbeat accepted before drain confirmation cannot be
    # reordered into a post-confirmation heartbeat by a delayed completion.
    admission = getattr(request.app.state, "recovery_admission", None)
    heartbeat_generation: int | None = None
    if admission is not None:
        try:
            heartbeat_generation = admission.begin_heartbeat(payload.node_id)
        except RecoveryAdmissionInactive:
            raise HTTPException(
                status_code=409,
                detail="Recovery admission is not active",
            ) from None

    # Update runtime only after authentication
    try:

        node = registry.update_runtime(
            node_id=payload.node_id,
            metrics=payload.metrics
        )

    except KeyError:

        raise HTTPException(
            status_code=404,
            detail="Node not found"
        ) from None

    if admission is not None and heartbeat_generation is not None:
        try:
            admission.complete_heartbeat(
                payload.node_id, heartbeat_generation,
            )
        except RecoveryAdmissionInactive:
            raise HTTPException(
                status_code=409,
                detail="Recovery admission is not active",
            ) from None
        refresh = getattr(request.app.state, "refresh_recovery_status", None)
        if callable(refresh):
            refresh()

    return node
