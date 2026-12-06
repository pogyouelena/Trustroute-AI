
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import datetime, timezone

from backend.models.node import ComputeNode
from backend.models.runtime_state import RuntimeStatus
from backend.models.task import TaskRequest

from backend.scheduler.trust_filter import (
    evaluate_trust_eligibility,
)
from backend.scheduler.runtime_filter import (
    evaluate_runtime_eligibility,
)


@dataclass(frozen=True)
class SchedulerCandidate:
    """A node that passed both trust and runtime checks."""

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
    """
    Combine trust and runtime eligibility checks.

    This engine:
    1. Checks trust eligibility first.
    2. Checks runtime eligibility only for trusted nodes.
    3. Preserves trust versions.
    4. Records rejection reasons.
    5. Does not execute tasks or modify the registry.
    """

    def evaluate(
        self,
        nodes: Iterable[ComputeNode],
        task: TaskRequest,
        *,
        now: datetime | None = None,
    ) -> SchedulerResult:

        # Use one consistent time for all trust decisions.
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

            # Stage 1: Trust eligibility.
            trust_decision = evaluate_trust_eligibility(
                node,
                task,
                now=current_time,
            )

            if not trust_decision.eligible:

                decisions.append(
                    NodeSchedulingDecision(
                        node_id=node_id,
                        eligible=False,
                        reason_code=trust_decision.reason_code,
                        trust_version=trust_decision.trust_version,
                        runtime_status=node.runtime.status,
                        trust_reason_code=trust_decision.reason_code,
                        runtime_reason_code=None,
                    )
                )

                # Do not evaluate runtime for an unauthorized node.
                continue

            # Stage 2: Runtime eligibility.
            runtime_decision = evaluate_runtime_eligibility(
                node,
                task,
            )

            decisions.append(
                NodeSchedulingDecision(
                    node_id=node_id,
                    eligible=runtime_decision.eligible,
                    reason_code=runtime_decision.reason_code,
                    trust_version=trust_decision.trust_version,
                    runtime_status=runtime_decision.runtime_status,
                    trust_reason_code=trust_decision.reason_code,
                    runtime_reason_code=runtime_decision.reason_code,
                )
            )

            # Only nodes passing both checks become candidates.
            if runtime_decision.eligible:

                candidates.append(
                    SchedulerCandidate(
                        node=node.model_copy(deep=True),
                        trust_version=trust_decision.trust_version,
                        runtime_status=runtime_decision.runtime_status,
                    )
                )

        return SchedulerResult(
            task_id=task.task_id,
            candidates=tuple(candidates),
            decisions=tuple(decisions),
        )
