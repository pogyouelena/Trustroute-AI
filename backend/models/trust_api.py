import re
from datetime import datetime
from typing import Annotated, Self

from pydantic import (
    AwareDatetime,
    BaseModel,
    BeforeValidator,
    ConfigDict,
    Field,
    FutureDatetime,
    RootModel,
    StringConstraints,
)

from backend.models.node import ComputeNode
from backend.models.trust_state import DataClassification, TrustStatus


_TrustVersion = Annotated[int, Field(strict=True, ge=0)]
_TrustReason = Annotated[
    str,
    StringConstraints(strict=True, strip_whitespace=True, min_length=1, max_length=200),
]


def _require_datetime_input(value: object) -> object:
    # Pydantic also accepts Unix timestamps, which carry no explicit timezone.
    if isinstance(value, datetime):
        return value
    if isinstance(value, str) and re.match(r"[0-9]{4}-[0-9]{2}-[0-9]{2}[Tt ]", value):
        return value
    raise ValueError("Expected an ISO 8601 datetime with an explicit timezone")


class _TrustChangeRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    expected_version: _TrustVersion
    reason: _TrustReason


class TrustApproveRequest(_TrustChangeRequest):
    allowed_data_classes: list[DataClassification] = Field(min_length=1)
    expires_at: Annotated[
        AwareDatetime, FutureDatetime(), BeforeValidator(_require_datetime_input)
    ]
    reason: _TrustReason = "Node approved"


class TrustRejectRequest(_TrustChangeRequest):
    pass


class TrustReviewRequest(_TrustChangeRequest):
    reason: _TrustReason = "Re-review requested"


class TrustRevokeRequest(_TrustChangeRequest):
    pass


class TrustResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    node_id: str
    trust_status: TrustStatus
    allowed_data_classes: list[DataClassification]
    approved_by: str | None = None
    expires_at: Annotated[
        AwareDatetime, BeforeValidator(_require_datetime_input)
    ] | None = None
    version: _TrustVersion

    @classmethod
    def from_node(cls, node: ComputeNode) -> Self:
        """Project the trust information from a registry node snapshot."""
        return cls(
            node_id=node.identity.node_id,
            trust_status=node.trust.status,
            allowed_data_classes=node.trust.allowed_data_classes,
            approved_by=node.trust.verified_by,
            expires_at=node.trust.expires_at,
            version=node.trust.version,
        )


class TrustListResponse(RootModel[list[TrustResponse]]):
    """Trust views of registry nodes, in registry order."""
