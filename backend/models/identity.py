
from datetime import datetime, timezone
from enum import Enum

from pydantic import BaseModel, ConfigDict, Field, field_validator


class NodeType(str, Enum):
    LOCAL_GPU = "local_gpu"
    CLOUD_LLM = "cloud_llm"
    EDGE_WORKER = "edge_worker"


class NodeIdentity(BaseModel):
    """Static identity and capabilities of a compute node."""

    model_config = ConfigDict(extra="forbid")

    node_id: str = Field(
        min_length=3,
        max_length=64,
        pattern=r"^[A-Za-z0-9][A-Za-z0-9._-]*$"
    )

    name: str = Field(min_length=1, max_length=100)

    node_type: NodeType

    endpoint: str = Field(min_length=1)

    capabilities: list[str] = Field(
        default_factory=list
    )

    created_at: datetime = Field(
        default_factory=lambda: datetime.now(timezone.utc)
    )

    @field_validator("capabilities")
    @classmethod
    def normalize_capabilities(cls, values):
        return sorted({
            value.strip().lower()
            for value in values
            if value.strip()
        })
