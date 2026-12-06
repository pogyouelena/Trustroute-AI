
from collections.abc import Iterable
from dataclasses import dataclass
from math import inf, isfinite

from backend.models.task import TaskRequest
from backend.scheduler.scorer import ScoredCandidate


@dataclass(frozen=True)
class RouteDecision:
    """Final node selection result."""

    task_id: str
    selected: ScoredCandidate | None
    ranked_candidates: tuple[ScoredCandidate, ...]
    unscored_candidates: tuple[ScoredCandidate, ...]
    reason_code: str

    @property
    def selected_node_id(self) -> str | None:
        if self.selected is None:
            return None

        return self.selected.node_id

    @property
    def selected_trust_version(self) -> int | None:
        if self.selected is None:
            return None

        return self.selected.trust_version


class SchedulerRouter:
    """
    Select the highest-scoring eligible compute node.

    The router:
    1. Accepts already-scored candidates.
    2. Excludes candidates without usable scores.
    3. Sorts candidates deterministically.
    4. Selects one node.
    5. Preserves the selected trust version.

    It does not reserve resources or execute tasks.
    """

    def route(
        self,
        task: TaskRequest,
        candidates: Iterable[ScoredCandidate],
    ) -> RouteDecision:

        candidates = tuple(candidates)

        seen_node_ids = set()

        for candidate in candidates:

            if candidate.node_id in seen_node_ids:
                raise ValueError(
                    f"Duplicate node ID: {candidate.node_id}"
                )

            seen_node_ids.add(candidate.node_id)

            if candidate.score is not None and (
                not isfinite(candidate.score)
                or not 0 <= candidate.score <= 100
            ):
                raise ValueError(
                    f"Invalid score for node: {candidate.node_id}"
                )

        # Separate scoreable and unscored candidates.
        scoreable = tuple(
            candidate
            for candidate in candidates
            if candidate.score is not None
        )

        unscored = tuple(
            candidate
            for candidate in candidates
            if candidate.score is None
        )

        def ranking_key(candidate: ScoredCandidate):

            runtime = candidate.candidate.node.runtime

            latency = (
                runtime.latency_ms
                if runtime.latency_ms is not None
                else inf
            )

            queue_depth = (
                runtime.queue_depth
                if runtime.queue_depth is not None
                else inf
            )

            return (
                -candidate.score,
                latency,
                queue_depth,
                candidate.node_id,
            )

        ranked = tuple(
            sorted(scoreable, key=ranking_key)
        )

        if not candidates:
            return RouteDecision(
                task_id=task.task_id,
                selected=None,
                ranked_candidates=(),
                unscored_candidates=(),
                reason_code="no_candidates",
            )

        if not ranked:
            return RouteDecision(
                task_id=task.task_id,
                selected=None,
                ranked_candidates=(),
                unscored_candidates=unscored,
                reason_code="no_scoreable_candidates",
            )

        return RouteDecision(
            task_id=task.task_id,
            selected=ranked[0],
            ranked_candidates=ranked,
            unscored_candidates=unscored,
            reason_code="selected",
        )
