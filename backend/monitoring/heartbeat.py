
import hashlib
import json

from pydantic import BaseModel, ConfigDict, Field

from backend.models.runtime_state import ResourceSnapshot

from backend.security.identity import (
    IdentityAuthenticator,
    create_signature
)


class HeartbeatRequest(BaseModel):
    """Authenticated hardware report."""

    model_config = ConfigDict(extra="forbid")

    node_id: str = Field(
        min_length=3,
        max_length=64,
        pattern=r"^[A-Za-z0-9][A-Za-z0-9._-]*$"
    )

    nonce: str = Field(
        pattern=r"^[0-9a-f]{64}$"
    )

    signature: str = Field(
        pattern=r"^[0-9a-f]{64}$"
    )

    metrics: ResourceSnapshot


def heartbeat_digest(
    metrics: ResourceSnapshot
) -> str:
    """Calculate the canonical resource report hash."""

    canonical_data = json.dumps(
        metrics.model_dump(mode="json"),
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
        allow_nan=False
    )

    return hashlib.sha256(
        canonical_data.encode("utf-8")
    ).hexdigest()


def create_heartbeat(
    node_id: str,
    nonce: str,
    secret: str,
    metrics: ResourceSnapshot
) -> HeartbeatRequest:
    """Create a signed heartbeat message."""

    snapshot = metrics.model_copy(deep=True)

    digest = heartbeat_digest(snapshot)

    signature = create_signature(
        node_id=node_id,
        nonce=nonce,
        secret=secret,
        purpose="heartbeat",
        payload_digest=digest
    )

    return HeartbeatRequest(
        node_id=node_id,
        nonce=nonce,
        signature=signature,
        metrics=snapshot
    )


def verify_heartbeat(
    heartbeat: HeartbeatRequest,
    authenticator: IdentityAuthenticator
) -> bool:
    """Validate identity and metric integrity."""

    digest = heartbeat_digest(
        heartbeat.metrics
    )

    return authenticator.verify(
        node_id=heartbeat.node_id,
        nonce=heartbeat.nonce,
        signature=heartbeat.signature,
        purpose="heartbeat",
        payload_digest=digest
    )
