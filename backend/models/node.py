
from pydantic import BaseModel, ConfigDict, Field

from backend.models.identity import NodeIdentity
from backend.models.trust_state import NodeTrust
from backend.models.runtime_state import NodeRuntime


class ComputeNode(BaseModel):
    """
    Unified compute node model.

    A node contains:
    1. Identity
    2. Trust state
    3. Runtime state
    """

    model_config = ConfigDict(
        extra="forbid",
        validate_assignment=True
    )

    identity: NodeIdentity

    # Automatically initialize a new node as PENDING
    trust: NodeTrust = Field(
        default_factory=NodeTrust
    )

    # Automatically initialize a new node as OFFLINE
    runtime: NodeRuntime = Field(
        default_factory=NodeRuntime
    )
