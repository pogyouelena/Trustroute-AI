"""Deterministic Scheduler candidate filtering via PolicyEngine and resources."""

from collections.abc import Callable, Iterable
from dataclasses import dataclass
from datetime import datetime, timezone
from math import isfinite

from backend.models.node import ComputeNode
from backend.models.runtime_state import RuntimeStatus
from backend.models.task import TaskRequest

from backend.scheduler.resource_filter import (
    REASON_INVALID_RESOURCE_RESERVATION,
    evaluate_gpu_capacity,
    gpu_resources_required,
)
from backend.security.policy_engine import (
    PolicyContext,
    PolicyEngine,
)


@dataclass(frozen=True)
class SchedulerCandidate:
    """A node that passed the unified policy (trust, data, runtime, capability)."""

    node: ComputeNode
    trust_version: int
    runtime_status: RuntimeStatus

    @property
    def node_id(self) -> str:
        return self.node.identity.node_id


@dataclass(frozen=True)
class NodeSchedulingDecision:
    """Complete filtering decision for one compute node."""

    node_id: str
    eligible: bool
    reason_code: str
    trust_version: int
    runtime_status: RuntimeStatus
    trust_reason_code: str
    runtime_reason_code: str | None = None


@dataclass(frozen=True)
class SchedulerResult:
    """Result of evaluating all available compute nodes."""

    task_id: str
    candidates: tuple[SchedulerCandidate, ...]
    decisions: tuple[NodeSchedulingDecision, ...]

    @property
    def eligible_node_ids(self) -> tuple[str, ...]:
        return tuple(
            candidate.node_id
            for candidate in self.candidates
        )

    @property
    def rejected_node_ids(self) -> tuple[str, ...]:
        return tuple(
            decision.node_id
            for decision in self.decisions
            if not decision.eligible
        )


class SchedulerEngine:
    """Filter compute nodes through the unified Policy Engine.

    One evaluation timestamp is used for the whole scheduling pass. The
    engine preserves the existing ``NodeSchedulingDecision`` fields and
    reason-code semantics so the scheduler and its consumers remain
    compatible.
    """

    def __init__(self, policy_engine: PolicyEngine | None = None):
        self._policy_engine = (
            policy_engine
            if policy_engine is not None
            else PolicyEngine()
        )

    def _decision(
        self,
        node: ComputeNode,
        evaluation,
    ) -> NodeSchedulingDecision:
        """Map a PolicyEvaluation to the existing decision shape."""

        if evaluation.allowed:
            runtime_check = evaluation.check("runtime")
            runtime_reason = (
                runtime_check.reason_code
                if runtime_check is not None
                else "eligible"
            )
            return NodeSchedulingDecision(
                node_id=node.identity.node_id,
                eligible=True,
                reason_code=runtime_reason,
                trust_version=node.trust.version,
                runtime_status=node.runtime.status,
                trust_reason_code="eligible",
                runtime_reason_code=runtime_reason,
            )

        trust_check = evaluation.check("trust")
        data_check = evaluation.check("data")
        context_check = evaluation.check("context")

        if (
            (trust_check is not None and not trust_check.allowed)
            or (data_check is not None and not data_check.allowed)
            or (context_check is not None and not context_check.allowed)
        ):
            return NodeSchedulingDecision(
                node_id=node.identity.node_id,
                eligible=False,
                reason_code=evaluation.reason_code,
                trust_version=node.trust.version,
                runtime_status=node.runtime.status,
                trust_reason_code=evaluation.reason_code,
                runtime_reason_code=None,
            )

        return NodeSchedulingDecision(
            node_id=node.identity.node_id,
            eligible=False,
            reason_code=evaluation.reason_code,
            trust_version=node.trust.version,
            runtime_status=node.runtime.status,
            trust_reason_code="eligible",
            runtime_reason_code=evaluation.reason_code,
        )

    def _resource_decision(
        self,
        node: ComputeNode,
        task: TaskRequest,
        *,
        reserved_gpu_memory_gb: Callable[[str], float] | None,
    ) -> NodeSchedulingDecision | None:
        """Return a capacity denial, or None when the node is resource-eligible."""

        if reserved_gpu_memory_gb is None or not gpu_resources_required(task):
            return None

        try:
            reserved = reserved_gpu_memory_gb(node.identity.node_id)
            if (
                not isinstance(reserved, (int, float))
                or isinstance(reserved, bool)
                or not isfinite(reserved)
                or reserved < 0
            ):
                raise ValueError("Invalid reservation total")
        except Exception:
            return NodeSchedulingDecision(
                node_id=node.identity.node_id,
                eligible=False,
                reason_code=REASON_INVALID_RESOURCE_RESERVATION,
                trust_version=node.trust.version,
                runtime_status=node.runtime.status,
                trust_reason_code="eligible",
                runtime_reason_code=REASON_INVALID_RESOURCE_RESERVATION,
            )

        resource = evaluate_gpu_capacity(
            node, task, reserved_gpu_memory_gb=reserved,
        )

        if resource.eligible:
            return None

        return NodeSchedulingDecision(
            node_id=node.identity.node_id,
            eligible=False,
            reason_code=resource.reason_code,
            trust_version=node.trust.version,
            runtime_status=node.runtime.status,
            trust_reason_code="eligible",
            runtime_reason_code=resource.reason_code,
        )

    def evaluate(
        self,
        nodes: Iterable[ComputeNode],
        task: TaskRequest,
        *,
        now: datetime | None = None,
        reserved_gpu_memory_gb: Callable[[str], float] | None = None,
    ) -> SchedulerResult:

        # Use one consistent time for all policy decisions.
        current_time = (
            now if now is not None
            else datetime.now(timezone.utc)
        )

        if (
            current_time.tzinfo is None
            or current_time.utcoffset() is None
        ):
            raise ValueError(
                "now must be timezone-aware"
            )

        candidates = []
        decisions = []
        seen_node_ids = set()

        for node in nodes:

            node_id = node.identity.node_id

            # Node IDs must be unique in one scheduling request.
            if node_id in seen_node_ids:
                raise ValueError(
                    f"Duplicate node ID: {node_id}"
                )

            seen_node_ids.add(node_id)

            context = PolicyContext.from_task_and_node(
                task, node, evaluated_at=current_time,
            )
            evaluation = self._policy_engine.evaluate(context)
            decision = self._decision(node, evaluation)

            if decision.eligible:
                resource_denial = self._resource_decision(
                    node, task,
                    reserved_gpu_memory_gb=reserved_gpu_memory_gb,
                )
                if resource_denial is not None:
                    decision = resource_denial

            decisions.append(decision)

            if decision.eligible:
                candidates.append(
                    SchedulerCandidate(
                        node=node.model_copy(deep=True),
                        trust_version=node.trust.version,
                        runtime_status=node.runtime.status,
                    )
                )

        return SchedulerResult(
            task_id=task.task_id,
            candidates=tuple(candidates),
            decisions=tuple(decisions),
        )
