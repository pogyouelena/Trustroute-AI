
from datetime import datetime, timezone

from backend.models.identity import NodeType

from backend.models.runtime_state import (
    NodeRuntime,
    ResourceSnapshot,
    RuntimeStatus
)


class RuntimeManager:
    """Controller-side runtime state evaluation."""

    def __init__(
        self,
        busy_threshold: float = 90.0,
        recovery_threshold: float = 75.0,
        memory_warning: float = 85.0
    ):
        self.busy_threshold = busy_threshold
        self.recovery_threshold = recovery_threshold
        self.memory_warning = memory_warning

    def evaluate(
        self,
        metrics: ResourceSnapshot,
        previous: RuntimeStatus,
        node_type: NodeType
    ) -> tuple[RuntimeStatus, str]:

        # Administrator-controlled maintenance
        if previous == RuntimeStatus.MAINTENANCE:
            return previous, "Node under maintenance"

        # CPU and system memory checks
        if (
            metrics.cpu_usage is None
            or metrics.memory_usage is None
        ):
            return (
                RuntimeStatus.DEGRADED,
                "Missing system resource metrics"
            )

        loads = [metrics.cpu_usage]

        # GPU-specific checks
        if node_type == NodeType.LOCAL_GPU:

            if (
                not metrics.gpu_metrics_available
                or metrics.gpu_usage is None
                or metrics.gpu_memory_total_mib is None
                or metrics.gpu_memory_used_mib is None
            ):
                return (
                    RuntimeStatus.DEGRADED,
                    "GPU resource metrics unavailable"
                )

            if (
                metrics.gpu_memory_used_mib
                > metrics.gpu_memory_total_mib
            ):
                return (
                    RuntimeStatus.DEGRADED,
                    "Inconsistent GPU memory metrics"
                )

            vram_usage = (
                metrics.gpu_memory_used_mib
                / metrics.gpu_memory_total_mib
                * 100
            )

            loads.extend([
                metrics.gpu_usage,
                vram_usage
            ])

        # Enter BUSY
        if max(loads) >= self.busy_threshold:
            return (
                RuntimeStatus.BUSY,
                "Compute resource utilization is high"
            )

        # Hysteresis: remain BUSY until recovery
        if (
            previous == RuntimeStatus.BUSY
            and max(loads) > self.recovery_threshold
        ):
            return (
                RuntimeStatus.BUSY,
                "Waiting for resource recovery"
            )

        # System memory pressure
        if metrics.memory_usage >= self.memory_warning:
            return (
                RuntimeStatus.DEGRADED,
                "High system memory usage"
            )

        return (
            RuntimeStatus.ONLINE,
            "Heartbeat received; resources available"
        )

    def update(
        self,
        current: NodeRuntime,
        metrics: ResourceSnapshot,
        node_type: NodeType
    ) -> NodeRuntime:

        status, reason = self.evaluate(
            metrics=metrics,
            previous=current.status,
            node_type=node_type
        )

        now = datetime.now(timezone.utc)

        data = current.model_dump()

        data.update(metrics.model_dump())

        data.update({
            "status": status,
            "reason": reason,
            "last_heartbeat": now,
            "updated_at": now
        })

        return NodeRuntime.model_validate(data)

    def mark_offline(
        self,
        current: NodeRuntime
    ) -> NodeRuntime:

        if current.status in {
            RuntimeStatus.OFFLINE,
            RuntimeStatus.MAINTENANCE
        }:
            return current

        data = current.model_dump()

        data.update({
            "status": RuntimeStatus.OFFLINE,
            "reason": "Heartbeat timeout",
            "updated_at": datetime.now(timezone.utc)
        })

        return NodeRuntime.model_validate(data)
