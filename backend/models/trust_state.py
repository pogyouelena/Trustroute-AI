
from datetime import datetime, timezone
from enum import Enum

from pydantic import (
    BaseModel,
    ConfigDict,
    Field
)


class TrustStatus(str, Enum):
    """Security trust status of a compute node."""

    PENDING = "pending"
    TRUSTED = "trusted"
    UNTRUSTED = "untrusted"
    REVOKED = "revoked"


class DataClassification(str, Enum):
    """Sensitivity classification of task data."""

    PUBLIC = "public"
    INTERNAL = "internal"
    CONFIDENTIAL = "confidential"
    RESTRICTED = "restricted"


class NodeTrust(BaseModel):
    """Security and trust information of a compute node."""

    model_config = ConfigDict(
        extra="forbid",
        validate_assignment=True
    )

    # Current trust status
    status: TrustStatus = TrustStatus.PENDING

    # Explicitly authorized data categories
    allowed_data_classes: list[DataClassification] = Field(
        default_factory=list
    )

    # Original approval information
    verified_at: datetime | None = None

    verified_by: str | None = None

    # Trust expiration
    expires_at: datetime | None = None

    # Latest state update
    updated_at: datetime = Field(
        default_factory=lambda: datetime.now(timezone.utc)
    )

    updated_by: str | None = None

    # Revocation information
    revoked_at: datetime | None = None

    revoked_by: str | None = None

    # Explanation of the current state
    reason: str = "Awaiting verification"

    # Optimistic version number
    version: int = Field(
        default=0,
        ge=0
    )
