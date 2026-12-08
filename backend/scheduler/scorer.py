
from dataclasses import dataclass
from math import isfinite
from collections.abc import Callable, Iterable

from backend.models.runtime_state import RuntimeStatus
from backend.models.task import TaskRequest
from backend.scheduler.engine import SchedulerCandidate


@dataclass(frozen=True)
class ScorerConfig:
    """Configurable weights, normalization references, and health factors."""

    latency_reference_ms: float = 100.0

    gpu_memory_weight: float = 0.35
    gpu_utilization_weight: float = 0.30
    gpu_latency_weight: float = 0.20
    gpu_queue_weight: float = 0.15

    cpu_headroom_weight: float = 0.35
    memory_headroom_weight: float = 0.25
    cpu_latency_weight: float = 0.25
    cpu_queue_weight: float = 0.15

    # Apply a bounded urgency boost to latency/queue weights for high-priority
    # tasks. The default priority 5 leaves the base weights unchanged.
    priority_latency_boost: float = 0.05
    max_priority_boost: float = 0.25

    # BUSY Workers remain eligible but rank slightly below ONLINE peers.
    busy_health_factor: float = 0.9

    def __post_init__(self):
        if (
            not isfinite(self.latency_reference_ms)
            or self.latency_reference_ms <= 0
        ):
            raise ValueError(
                "latency_reference_ms must be positive and finite"
            )

        if (
            not isfinite(self.busy_health_factor)
            or not 0 < self.busy_health_factor <= 1
        ):
            raise ValueError(
                "busy_health_factor must be finite, positive, and <= 1"
            )

        if (
            not isfinite(self.priority_latency_boost)
            or self.priority_latency_boost < 0
            or not isfinite(self.max_priority_boost)
            or self.max_priority_boost < 0
        ):
            raise ValueError(
                "priority boost values must be finite and non-negative"
            )

        groups = [
            (
                self.gpu_memory_weight,
                self.gpu_utilization_weight,
                self.gpu_latency_weight,
                self.gpu_queue_weight,
            ),
            (
                self.cpu_headroom_weight,
                self.memory_headroom_weight,
                self.cpu_latency_weight,
                self.cpu_queue_weight,
            ),
        ]

        for weights in groups:
            if any(
                not isfinite(weight) or weight < 0
                for weight in weights
            ):
                raise ValueError(
                    "Scoring weights must be finite and non-negative"
                )

            if sum(weights) <= 0:
                raise ValueError(
                    "Each scoring profile needs a positive total weight"
                )


@dataclass(frozen=True)
class ScoreComponent:
    """One normalized scoring component."""

    name: str
    raw_score: float
    weight: float
    contribution: float


@dataclass(frozen=True)
class ScoredCandidate:
    """Scoring result for a scheduler candidate."""

    candidate: SchedulerCandidate
    score: float | None
    profile: str
    components: tuple[ScoreComponent, ...]
    reason_code: str

    @property
    def node_id(self) -> str:
        return self.candidate.node_id

    @property
    def trust_version(self) -> int:
        return self.candidate.trust_version


class SchedulerScorer:
    """
    Score candidates that have already passed trust
    and runtime eligibility checks.

    The scorer does not modify nodes or registry state.
    """

    def __init__(
        self,
        config: ScorerConfig | None = None,
    ):
        self.config = config or ScorerConfig()

    def score(
        self,
        candidate: SchedulerCandidate,
        task: TaskRequest,
        *,
        reserved_gpu_memory_gb: float = 0.0,
    ) -> ScoredCandidate:

        runtime = candidate.node.runtime

        if (
            not isinstance(reserved_gpu_memory_gb, (int, float))
            or isinstance(reserved_gpu_memory_gb, bool)
            or not isfinite(reserved_gpu_memory_gb)
            or reserved_gpu_memory_gb < 0
        ):
            # Invalid reservation input must not create an invalid score.
            reserved_gpu_memory_gb = 0.0

        priority_boost = 0.0
        if type(task.priority) is int and task.priority > 5:
            priority_boost = min(
                self.config.max_priority_boost,
                self.config.priority_latency_boost * (task.priority - 5),
            )

        gpu_required = (
            task.requires_gpu
            or task.min_gpu_memory_gb is not None
        )

        if gpu_required:
            profile = "gpu"

            weights = {
                "gpu_memory": self.config.gpu_memory_weight,
                "gpu_utilization": self.config.gpu_utilization_weight,
                "latency": self.config.gpu_latency_weight * (1.0 + priority_boost),
                "queue_depth": self.config.gpu_queue_weight * (1.0 + priority_boost),
            }

            metrics = {}

            # 1. GPU memory headroom.
            total = runtime.gpu_memory_total_mib
            used = runtime.gpu_memory_used_mib

            if (
                runtime.gpu_metrics_available is True
                and total is not None
                and used is not None
                and isfinite(total)
                and isfinite(used)
                and total > 0
                and 0 <= used <= total
            ):
                available_gib = max(
                    0.0,
                    (total - used) / 1024.0 - reserved_gpu_memory_gb,
                )

                required_gib = task.min_gpu_memory_gb or 0.0

                if required_gib > 0:
                    # Full score when free memory is at least
                    # twice the task's minimum requirement.
                    memory_score = min(
                        available_gib / (2.0 * required_gib),
                        1.0,
                    ) * 100.0
                else:
                    memory_score = (
                        available_gib / (total / 1024.0)
                    ) * 100.0

                metrics["gpu_memory"] = max(0.0, min(100.0, memory_score))

            # 2. GPU utilization.
            gpu_usage = runtime.gpu_usage

            if (
                gpu_usage is not None
                and isfinite(gpu_usage)
                and 0 <= gpu_usage <= 100
            ):
                metrics["gpu_utilization"] = 100.0 - gpu_usage

        else:
            profile = "cpu"

            weights = {
                "cpu_headroom": self.config.cpu_headroom_weight,
                "memory_headroom": self.config.memory_headroom_weight,
                "latency": self.config.cpu_latency_weight * (1.0 + priority_boost),
                "queue_depth": self.config.cpu_queue_weight * (1.0 + priority_boost),
            }

            metrics = {}

            # 1. CPU headroom.
            cpu_usage = runtime.cpu_usage

            if (
                cpu_usage is not None
                and isfinite(cpu_usage)
                and 0 <= cpu_usage <= 100
            ):
                metrics["cpu_headroom"] = 100.0 - cpu_usage

            # 2. System memory headroom.
            memory_usage = runtime.memory_usage

            if (
                memory_usage is not None
                and isfinite(memory_usage)
                and 0 <= memory_usage <= 100
            ):
                metrics["memory_headroom"] = (
                    100.0 - memory_usage
                )

        # 3. Network latency.
        latency = runtime.latency_ms

        if latency is not None and isfinite(latency) and latency >= 0:

            reference = (
                task.max_latency_ms
                if (
                    task.max_latency_ms is not None
                    and isfinite(task.max_latency_ms)
                    and task.max_latency_ms > 0
                )
                else self.config.latency_reference_ms
            )

            metrics["latency"] = (
                100.0 / (1.0 + latency / reference)
            )

        # 4. Queue depth.
        queue_depth = runtime.queue_depth

        if queue_depth is not None and queue_depth >= 0:
            metrics["queue_depth"] = (
                100.0 / (1.0 + queue_depth)
            )

        # 5. Remove unavailable metrics and renormalize weights.
        effective_weights = {
            name: weights[name]
            for name in metrics
            if weights[name] > 0
        }

        total_weight = sum(effective_weights.values())

        if total_weight <= 0:
            return ScoredCandidate(
                candidate=candidate,
                score=None,
                profile=profile,
                components=(),
                reason_code="insufficient_metrics",
            )

        components = []

        for name, raw_score in metrics.items():

            weight = effective_weights.get(name, 0.0)

            if weight <= 0:
                continue

            normalized_weight = weight / total_weight

            components.append(
                ScoreComponent(
                    name=name,
                    raw_score=raw_score,
                    weight=normalized_weight,
                    contribution=raw_score * normalized_weight,
                )
            )

        final_score = sum(
            component.contribution
            for component in components
        )

        reason_code = "scored"

        if candidate.runtime_status is RuntimeStatus.BUSY:
            final_score *= self.config.busy_health_factor
            reason_code = "scored_busy"

        return ScoredCandidate(
            candidate=candidate,
            score=round(final_score, 4),
            profile=profile,
            components=tuple(components),
            reason_code=reason_code,
        )

    def score_all(
        self,
        candidates: Iterable[SchedulerCandidate],
        task: TaskRequest,
        *,
        reserved_gpu_memory_gb: Callable[[str], float] | None = None,
    ) -> tuple[ScoredCandidate, ...]:

        results = []

        for candidate in candidates:
            reserved = 0.0
            if reserved_gpu_memory_gb is not None:
                try:
                    value = reserved_gpu_memory_gb(candidate.node_id)
                    if (
                        isinstance(value, (int, float))
                        and not isinstance(value, bool)
                        and isfinite(value)
                        and value >= 0
                    ):
                        reserved = float(value)
                except Exception:
                    reserved = 0.0

            results.append(self.score(
                candidate, task, reserved_gpu_memory_gb=reserved,
            ))

        return tuple(results)
