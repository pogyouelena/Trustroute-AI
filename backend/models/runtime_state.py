
from datetime import datetime, timezone
from enum import Enum

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    AwareDatetime
)


class RuntimeStatus(str, Enum):

    ONLINE = "online"
    BUSY = "busy"
    DEGRADED = "degraded"
    OFFLINE = "offline"
    MAINTENANCE = "maintenance"


class ResourceMetrics(BaseModel):
    """Common hardware metrics for different nodes."""

    model_config = ConfigDict(
        extra="forbid",
        validate_assignment=True,
        allow_inf_nan=False
    )

    # CPU
    cpu_usage: float | None = Field(
        default=None, ge=0, le=100
    )

    cpu_count: int | None = Field(
        default=None, ge=1
    )

    # System memory
    memory_usage: float | None = Field(
        default=None, ge=0, le=100
    )

    memory_total_gb: float | None = Field(
        default=None, gt=0
    )

    memory_available_gb: float | None = Field(
        default=None, ge=0
    )

    # GPU information
    gpu_metrics_available: bool | None = None

    gpu_index: int | None = Field(
        default=None, ge=0
    )

    gpu_name: str | None = None

    driver_version: str | None = None

    gpu_usage: float | None = Field(
        default=None, ge=0, le=100
    )

    gpu_memory_total_mib: float | None = Field(
        default=None, gt=0
    )

    gpu_memory_used_mib: float | None = Field(
        default=None, ge=0
    )

    gpu_memory_usage: float | None = Field(
        default=None, ge=0, le=100
    )

    gpu_temperature: float | None = None

    gpu_error: str | None = None

    # Collection timestamp
    collected_at: AwareDatetime | None = None

    @property
    def gpu_memory_available_gib(self):

        if (
            self.gpu_memory_total_mib is None
            or self.gpu_memory_used_mib is None
        ):
            return None

        available = max(
            0,
            self.gpu_memory_total_mib
            - self.gpu_memory_used_mib
        )

        return available / 1024


class ResourceSnapshot(ResourceMetrics):
    """Validated hardware report from a worker."""

    gpu_metrics_available: bool

    collected_at: AwareDatetime

    latency_ms: float | None = Field(
        default=None, ge=0
    )


class NodeRuntime(ResourceMetrics):
    """Controller-managed operational state."""

    status: RuntimeStatus = RuntimeStatus.OFFLINE

    latency_ms: float | None = Field(
        default=None, ge=0
    )

    queue_depth: int | None = Field(
        default=None, ge=0
    )

    last_heartbeat: AwareDatetime | None = None

    updated_at: datetime = Field(
        default_factory=lambda: datetime.now(
            timezone.utc
        )
    )

    reason: str = "Not connected"
